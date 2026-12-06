"""Pluggable code execution for A1 (sable Step 2).

    A1(executor="inprocess")  # default: original exec() in the agent process
    A1(executor="kernel", executor_options={"env_passthrough": ["DB_*"]})
    A1(executor=my_executor)  # any biomni.exec.Executor instance

or set BIOMNI_EXECUTOR=kernel.
"""

from __future__ import annotations

from biomni.exec.base import ExecResult, Executor, classify
from biomni.exec.inprocess import InProcessExecutor

__all__ = ["ExecResult", "Executor", "InProcessExecutor", "KernelExecutor", "classify", "make_executor"]


def __getattr__(name):
    if name == "KernelExecutor":  # imported lazily: needs jupyter_client
        from biomni.exec.kernel import KernelExecutor

        return KernelExecutor
    raise AttributeError(name)


def make_executor(kind, options: dict | None = None, timeout: float = 600):
    """Build an executor from a name or pass an Executor instance through.

    Returns None for "inprocess", which tells A1 to use its original code path.
    """
    options = dict(options or {})
    if kind is None or kind == "inprocess":
        return None
    if isinstance(kind, Executor):
        return kind
    if kind == "kernel":
        from biomni.exec.kernel import KernelExecutor

        options.setdefault("timeout", timeout)
        return KernelExecutor(**options)
    raise ValueError(f"executor must be 'inprocess', 'kernel' or an Executor instance, not {kind!r}")
