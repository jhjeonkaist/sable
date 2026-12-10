"""Run agent code in a separate IPython kernel process.

Compared with A1's original in-process exec():
- State lives in a kernel owned by one executor (one per agent), so two agents
  in the same server process never share variables or output.
- A timeout interrupts the kernel; if it does not stop, the kernel is restarted.
  Either way the agent process is never left with a runaway thread.
- The kernel starts with a scrubbed environment: variables whose names look like
  credentials (KEY, TOKEN, SECRET, PASSWORD, ...) are removed unless allowed
  with env_passthrough. Code the model writes can't read the agent's API keys.
- R and bash run as children of the kernel, with the same environment and cwd.

This is process isolation, not a security sandbox: the kernel still runs as the
same OS user with the same filesystem and network access. For untrusted code,
run the whole agent (or a kernel launcher) inside a container or microVM.
"""

from __future__ import annotations

import atexit
import fnmatch
import hashlib
import inspect
import json
import os
import queue
import re
import sys
import tempfile
import textwrap
import time
from pathlib import Path

from biomni.exec.base import ExecResult, Executor

DEFAULT_SECRET_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL", "PRIVATE", "COOKIE", "AUTH")
DEFAULT_SECRET_NAMES = ("GOOGLE_APPLICATION_CREDENTIALS", "AWS_SESSION_TOKEN", "DATABASE_URL")
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def scrub_env(env: dict, passthrough=(), markers=DEFAULT_SECRET_MARKERS, names=DEFAULT_SECRET_NAMES) -> tuple[dict, list]:
    """Return (clean env, removed names). passthrough holds fnmatch patterns to keep."""
    clean, removed = {}, []
    for k, v in env.items():
        keep = any(fnmatch.fnmatchcase(k, p) for p in passthrough)
        upper = k.upper()
        secret = upper in names or any(m in upper for m in markers)
        if secret and not keep:
            removed.append(k)
        else:
            clean[k] = v
    return clean, sorted(removed)


def _function_binding(name: str, func) -> str:
    """Python source that defines `name` in the kernel: an import if possible, else the source."""
    mod = getattr(func, "__module__", None)
    qual = getattr(func, "__qualname__", "")
    if mod and mod != "__main__" and "<locals>" not in qual and "." not in qual:
        try:
            module = sys.modules.get(mod) or __import__(mod, fromlist=[qual])
            if getattr(module, qual, None) is func:
                return f"from {mod} import {qual} as {name}"
        except Exception:
            pass
    try:
        src = textwrap.dedent(inspect.getsource(func))
        if src.lstrip().startswith("def ") or src.lstrip().startswith("@"):
            fname = getattr(func, "__name__", name)
            return src + (f"\n{name} = {fname}" if fname != name else "")
    except (OSError, TypeError):
        pass
    return f"from biomni.exec.kernel_helpers import _unavailable\n{name} = _unavailable({name!r}, 'its source could not be found')"


class KernelExecutor(Executor):
    def __init__(
        self,
        cwd: str | None = None,
        timeout: float = 600,
        env_passthrough: list[str] | tuple = (),
        extra_env: dict | None = None,
        startup_code: str | None = None,
        kernel_name: str = "python3",
        interrupt_grace: float = 5.0,
    ):
        """
        Args:
            cwd: Working directory of the kernel. None follows the agent process's
                current directory at each run.
            timeout: Default seconds per run.
            env_passthrough: fnmatch patterns of credential-like variables the kernel
                still needs (e.g. ["DB_*", "ANTHROPIC_API_KEY"] for tools that call an LLM).
            extra_env: Variables to set in the kernel only.
            startup_code: Python run once after each kernel start.
            kernel_name: Jupyter kernel spec name.
            interrupt_grace: Seconds to wait after an interrupt before restarting.
        """
        self.cwd = cwd
        self.timeout = timeout
        self.env_passthrough = tuple(env_passthrough or ())
        self.extra_env = dict(extra_env or {})
        self.startup_code = startup_code
        self.kernel_name = kernel_name
        self.interrupt_grace = interrupt_grace
        self.removed_env: list[str] = []
        self._km = None
        self._kc = None
        self._functions: dict = {}
        self._functions_sig = None
        self._bound_sig = None
        self._skills_path = Path(tempfile.mkdtemp(prefix="biomni_kernel_")) / "skills.json"
        self._skills_sig = None
        self._loaded_skills_sig = None
        self._kernel_cwd = None
        atexit.register(self.close)

    # ---- lifecycle ------------------------------------------------------------------

    def _start(self):
        from jupyter_client.manager import KernelManager

        env, self.removed_env = scrub_env(dict(os.environ), self.env_passthrough)
        env.update(self.extra_env)
        env.setdefault("MPLBACKEND", "module://matplotlib_inline.backend_inline")
        # Make everything importable in the agent importable in the kernel too.
        env["PYTHONPATH"] = os.pathsep.join([p for p in sys.path if p] + [env.get("PYTHONPATH", "")]).strip(os.pathsep)
        cwd = self.cwd or os.getcwd()
        # IPC socket paths are relative to the process's cwd unless absolute; the kernel and this
        # process can have different cwds, so pin them inside this executor's private temp dir.
        self._skills_path.parent.mkdir(parents=True, exist_ok=True)
        ipc_base = str(self._skills_path.parent / "kernel-ipc")
        self._km = KernelManager(kernel_name=self.kernel_name, transport="ipc", ip=ipc_base)
        self._km.start_kernel(env=env, cwd=cwd)
        self._kc = self._km.client()
        self._kc.start_channels()
        self._kc.wait_for_ready(timeout=60)
        self._kernel_cwd = cwd
        self._bound_sig = None
        self._loaded_skills_sig = None
        self._silent(
            "import os as _biomni_os\n"
            "from biomni.exec.kernel_helpers import load_skill, list_skills, read_note, list_notes, "
            "run_shell as _biomni_run_shell"
        )
        if self.startup_code:
            self._silent(self.startup_code)

    def _ensure(self):
        if self._km is None or not self._km.is_alive():
            if self._km is not None:
                self._shutdown()
            self._start()
        self._sync()

    def _shutdown(self):
        try:
            if self._kc is not None:
                self._kc.stop_channels()
            if self._km is not None and self._km.is_alive():
                self._km.shutdown_kernel(now=True)
        except Exception:
            pass
        self._km = self._kc = None

    def reset(self) -> None:
        self._shutdown()

    def close(self) -> None:
        self._shutdown()
        import shutil

        shutil.rmtree(self._skills_path.parent, ignore_errors=True)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # ---- state the agent pushes in --------------------------------------------------

    def bind_functions(self, functions: dict) -> None:
        self._functions = dict(functions or {})
        self._functions_sig = hashlib.sha1(
            repr(sorted((k, id(v)) for k, v in self._functions.items())).encode()
        ).hexdigest()

    def set_skills(self, registry, notes=None) -> None:
        """Make load_skill/list_skills (and read_note/list_notes) inside the kernel match the agent."""
        if registry is None and notes is None:
            self._skills_sig = None
            return

        def entry(s, kind):
            return {"name": s.name, "description": s.description, "body": s.body, "sections": s.sections,
                    "path": str(s.path) if s.path else None, "source": s.source, "kind": kind}

        data = [entry(s, "skill") for s in (registry or [])] + [entry(s, "note") for s in (notes or [])]
        text = json.dumps(data)
        sig = hashlib.sha1(text.encode()).hexdigest()
        if sig != self._skills_sig or not self._skills_path.exists():
            self._skills_path.parent.mkdir(parents=True, exist_ok=True)
            self._skills_path.write_text(text)
            self._skills_sig = sig

    def _sync(self):
        if self._functions_sig != self._bound_sig:
            code = "\n\n".join(_function_binding(n, f) for n, f in self._functions.items())
            if code:
                out = self._execute(code, timeout=60)
                if out.output.strip():
                    print(f"KernelExecutor: binding tools reported: {out.output.strip()[:500]}")
            self._bound_sig = self._functions_sig
        if self._skills_sig and self._skills_sig != self._loaded_skills_sig:
            self._silent(f"from biomni.exec.kernel_helpers import install_skills as _i; _i({str(self._skills_path)!r})")
            self._loaded_skills_sig = self._skills_sig
        if self.cwd is None and os.getcwd() != self._kernel_cwd:
            self._silent(f"_biomni_os.chdir({os.getcwd()!r})")
            self._kernel_cwd = os.getcwd()

    # ---- running code ---------------------------------------------------------------

    def _silent(self, code: str):
        res = self._execute(code, timeout=60)
        if "Error" in res.output:
            print(f"KernelExecutor setup error: {res.output[:500]}")

    def _execute(self, code: str, timeout: float) -> ExecResult:
        msg_id = self._kc.execute(code, store_history=False, allow_stdin=False)
        deadline = time.monotonic() + timeout
        chunks, images, done = [], [], False
        while not done:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return self._on_timeout(msg_id, chunks, images, timeout)
            try:
                msg = self._kc.get_iopub_msg(timeout=min(remaining, 1.0))
            except queue.Empty:
                if not self._km.is_alive():
                    chunks.append("\nError: the execution kernel died (out of memory or a crash). Variables were lost.")
                    return ExecResult("".join(chunks), images, restarted=True)
                continue
            if msg.get("parent_header", {}).get("msg_id") != msg_id:
                continue
            t, c = msg["msg_type"], msg["content"]
            if t == "stream":
                chunks.append(c.get("text", ""))
            elif t in ("execute_result", "display_data"):
                data = c.get("data", {})
                if "image/png" in data:
                    images.append("data:image/png;base64," + data["image/png"].strip())
                elif "text/plain" in data:
                    chunks.append(data["text/plain"] + "\n")
            elif t == "error":
                tb = _ANSI.sub("", "\n".join(c.get("traceback", [])[-6:]))
                chunks.append(f"Error: {c.get('ename')}: {c.get('evalue')}\n{tb}\n")
            elif t == "status" and c.get("execution_state") == "idle":
                done = True
        return ExecResult("".join(chunks), images)

    def _on_timeout(self, msg_id, chunks, images, timeout) -> ExecResult:
        self._km.interrupt_kernel()
        end = time.monotonic() + self.interrupt_grace
        while time.monotonic() < end:
            try:
                msg = self._kc.get_iopub_msg(timeout=0.5)
            except queue.Empty:
                continue
            if (msg.get("parent_header", {}).get("msg_id") == msg_id and msg["msg_type"] == "status"
                    and msg["content"].get("execution_state") == "idle"):
                note = f"\nERROR: Code execution timed out after {timeout} seconds and was interrupted. Variables defined before this run are kept."
                return ExecResult("".join(chunks) + note, images, timed_out=True)
        self._shutdown()
        note = (f"\nERROR: Code execution timed out after {timeout} seconds and did not respond to an interrupt. "
                "The execution environment was restarted; all variables were lost.")
        return ExecResult("".join(chunks) + note, images, timed_out=True, restarted=True)

    def run(self, code: str, lang: str = "python", timeout: float | None = None) -> ExecResult:
        timeout = timeout or self.timeout
        self._ensure()
        if lang in ("r", "bash"):
            code = f"_biomni_run_shell({lang!r}, {code!r})"
        else:
            code = code.strip().strip("`").strip()
        return self._execute(code, timeout)
