"""
Biomni Configuration Management

Simple configuration class for centralizing common settings.
Maintains full backward compatibility with existing code.
"""

import os
from dataclasses import dataclass


@dataclass
class BiomniConfig:
    """Central configuration for Biomni agent.

    All settings are optional and have sensible defaults.
    API keys are still read from environment variables to maintain
    compatibility with existing .env file structure.

    Usage:
        # Create config with defaults
        config = BiomniConfig()

        # Override specific settings
        config = BiomniConfig(llm="gpt-4", timeout_seconds=1200)

        # Modify after creation
        config.path = "./custom_data"
    """

    # Data and execution settings
    path: str = "./data"
    timeout_seconds: int = 600

    # LLM settings (API keys still from environment)
    llm: str = "claude-sonnet-4-5"
    temperature: float = 0.7

    # Tool settings
    use_tool_retriever: bool = True
    # "legacy": list every tool and know-how document in the system prompt (or retrieve a subset).
    # "skills": list only skill names and descriptions; the agent loads a skill with load_skill().
    tool_selection: str = "legacy"
    # Extra skill folders, separated by os.pathsep (each holds <skill>/SKILL.md).
    skills_dirs: str | None = None
    # Where <execute> code runs: "inprocess" (original exec() in the agent process) or
    # "kernel" (a separate IPython kernel per agent: real timeouts, scrubbed credentials).
    executor: str = "inprocess"
    # Strict chat-API compatibility (e.g. llama.cpp llama-server, some vLLM templates):
    # send observations as user messages, merge consecutive same-role messages, and
    # apply the </execute> / </solution> stops on the client instead of the server.
    chat_compat: bool = False
    # Loop guards (sable Step 3a). max_output_tokens overrides the per-call output cap
    # (None keeps the provider default, 8,192 for most sources). loop_guard shortens
    # rejected replies in the history, records them, and ends the run after
    # max_consecutive_runaway consecutive runaway replies (cut at the output cap, or
    # very long) without a valid tag. Short or empty replies are corrected, not counted.
    max_output_tokens: int | None = None
    loop_guard: bool = False
    max_consecutive_runaway: int = 2
    # Loop modernization (sable Step 3). action_protocol "xml" keeps the <execute>/<solution>
    # tags; "tools" has the model call functions (execute_code, load_skill, finish, delegate)
    # through the provider's native tool calling. tool_choice "required" forces a call each turn.
    # Skills mode: how know-how reaches the model ("prompt", "reference", "skills").
    knowhow_mode: str = "prompt"
    action_protocol: str = "xml"
    tool_choice: str = "auto"
    # Outputs longer than observation_max_chars are saved to a file under observation_dir
    # (default: <path>/observations) and the agent sees a preview plus the file path.
    observation_max_chars: int | None = None
    observation_dir: str | None = None
    # Past compact_after_chars of history, older turns are summarized into one message;
    # the last compact_keep_turns turns stay verbatim.
    compact_after_chars: int | None = None
    compact_keep_turns: int = 6
    # tools protocol only: a delegate(task) function that runs a sub-task in a fresh context.
    delegate: bool = False
    delegate_max_turns: int = 16
    # Step 4: one JSONL trace per run under trace_dir.
    trace_dir: str | None = None
    # OpenAI-compatible servers: send reasoning text back with earlier function-call turns.
    echo_reasoning: bool = False

    # Data licensing settings
    commercial_mode: bool = False  # If True, excludes non-commercial datasets

    # Custom model settings (for custom LLM serving)
    base_url: str | None = None
    api_key: str | None = None  # Only for custom models, not provider API keys

    # LLM source (auto-detected if None)
    source: str | None = None

    # Third-party integrations
    protocols_io_access_token: str | None = None

    def __post_init__(self):
        """Load any environment variable overrides if they exist."""
        # Check for environment variable overrides (optional)
        # Support both old and new names for backwards compatibility
        if os.getenv("BIOMNI_PATH") or os.getenv("BIOMNI_DATA_PATH"):
            self.path = os.getenv("BIOMNI_PATH") or os.getenv("BIOMNI_DATA_PATH")
        if os.getenv("BIOMNI_TIMEOUT_SECONDS"):
            self.timeout_seconds = int(os.getenv("BIOMNI_TIMEOUT_SECONDS"))
        if os.getenv("BIOMNI_LLM") or os.getenv("BIOMNI_LLM_MODEL"):
            self.llm = os.getenv("BIOMNI_LLM") or os.getenv("BIOMNI_LLM_MODEL")
        if os.getenv("BIOMNI_USE_TOOL_RETRIEVER"):
            self.use_tool_retriever = os.getenv("BIOMNI_USE_TOOL_RETRIEVER").lower() == "true"
        if os.getenv("BIOMNI_TOOL_SELECTION"):
            self.tool_selection = os.getenv("BIOMNI_TOOL_SELECTION").strip().lower()
        if os.getenv("BIOMNI_CHAT_COMPAT"):
            self.chat_compat = os.getenv("BIOMNI_CHAT_COMPAT").strip().lower() in ("1", "true", "yes", "on")
        if os.getenv("BIOMNI_MAX_OUTPUT_TOKENS"):
            self.max_output_tokens = int(os.getenv("BIOMNI_MAX_OUTPUT_TOKENS"))
        if os.getenv("BIOMNI_LOOP_GUARD"):
            self.loop_guard = os.getenv("BIOMNI_LOOP_GUARD").strip().lower() in ("1", "true", "yes", "on")
        if os.getenv("BIOMNI_MAX_CONSECUTIVE_RUNAWAY"):
            self.max_consecutive_runaway = int(os.getenv("BIOMNI_MAX_CONSECUTIVE_RUNAWAY"))
        if os.getenv("BIOMNI_KNOWHOW_MODE"):
            self.knowhow_mode = os.getenv("BIOMNI_KNOWHOW_MODE").strip().lower()
        if os.getenv("BIOMNI_ACTION_PROTOCOL"):
            self.action_protocol = os.getenv("BIOMNI_ACTION_PROTOCOL").strip().lower()
        if os.getenv("BIOMNI_TOOL_CHOICE"):
            self.tool_choice = os.getenv("BIOMNI_TOOL_CHOICE").strip().lower()
        if os.getenv("BIOMNI_OBSERVATION_MAX_CHARS"):
            self.observation_max_chars = int(os.getenv("BIOMNI_OBSERVATION_MAX_CHARS"))
        if os.getenv("BIOMNI_OBSERVATION_DIR"):
            self.observation_dir = os.getenv("BIOMNI_OBSERVATION_DIR")
        if os.getenv("BIOMNI_COMPACT_AFTER_CHARS"):
            self.compact_after_chars = int(os.getenv("BIOMNI_COMPACT_AFTER_CHARS"))
        if os.getenv("BIOMNI_COMPACT_KEEP_TURNS"):
            self.compact_keep_turns = int(os.getenv("BIOMNI_COMPACT_KEEP_TURNS"))
        if os.getenv("BIOMNI_DELEGATE"):
            self.delegate = os.getenv("BIOMNI_DELEGATE").strip().lower() in ("1", "true", "yes", "on")
        if os.getenv("BIOMNI_DELEGATE_MAX_TURNS"):
            self.delegate_max_turns = int(os.getenv("BIOMNI_DELEGATE_MAX_TURNS"))
        if os.getenv("BIOMNI_ECHO_REASONING"):
            self.echo_reasoning = os.getenv("BIOMNI_ECHO_REASONING").strip().lower() in ("1", "true", "yes", "on")
        if os.getenv("BIOMNI_TRACE_DIR"):
            self.trace_dir = os.getenv("BIOMNI_TRACE_DIR")
        if os.getenv("BIOMNI_EXECUTOR"):
            self.executor = os.getenv("BIOMNI_EXECUTOR").strip().lower()
        if os.getenv("BIOMNI_SKILLS_DIRS"):
            self.skills_dirs = os.getenv("BIOMNI_SKILLS_DIRS")
        if os.getenv("BIOMNI_COMMERCIAL_MODE"):
            self.commercial_mode = os.getenv("BIOMNI_COMMERCIAL_MODE").lower() == "true"
        if os.getenv("BIOMNI_TEMPERATURE"):
            self.temperature = float(os.getenv("BIOMNI_TEMPERATURE"))
        if os.getenv("BIOMNI_CUSTOM_BASE_URL"):
            self.base_url = os.getenv("BIOMNI_CUSTOM_BASE_URL")
        if os.getenv("BIOMNI_CUSTOM_API_KEY"):
            self.api_key = os.getenv("BIOMNI_CUSTOM_API_KEY")
        if os.getenv("BIOMNI_SOURCE"):
            self.source = os.getenv("BIOMNI_SOURCE")

        # Protocols.io access token (prefer specific env vars)
        env_token = os.getenv("PROTOCOLS_IO_ACCESS_TOKEN") or os.getenv("BIOMNI_PROTOCOLS_IO_ACCESS_TOKEN")
        if env_token:
            self.protocols_io_access_token = env_token

    def to_dict(self) -> dict:
        """Convert config to dictionary for easy access."""
        return {
            "path": self.path,
            "timeout_seconds": self.timeout_seconds,
            "llm": self.llm,
            "temperature": self.temperature,
            "use_tool_retriever": self.use_tool_retriever,
            "commercial_mode": self.commercial_mode,
            "base_url": self.base_url,
            "api_key": self.api_key,
            "source": self.source,
        }


# Global default config instance (optional, for convenience)
default_config = BiomniConfig()
