"""Configuration loading and management for NatShell."""

from __future__ import annotations

import logging
import os
import re
import tempfile
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from natshell.platform import config_dir as _platform_config_dir

logger = logging.getLogger(__name__)


def _toml_escape(s: str) -> str:
    """Escape a Python string as a safe TOML basic-string literal.

    Handles backslash, double-quote, and all control characters per the
    TOML spec so no value can corrupt config syntax (or inject section
    headers that bypass VALID_CONFIG_KEYS).
    """
    out = (
        s.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\b", "\\b")
        .replace("\f", "\\f")
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )
    escaped = []
    for ch in out:
        cp = ord(ch)
        if cp < 0x20 or cp == 0x7F:
            escaped.append(f"\\u{cp:04x}")
        else:
            escaped.append(ch)
    return "\"{}\"".format("".join(escaped))


def _write_config_atomically(path: Path, text: str) -> None:
    """Write *text* to *path* via temp-file + os.replace after validating TOML.

    If the rendered content is invalid TOML, the old file stays untouched and
    a RuntimeError propagates instead of corrupting on-disk state.
    """
    try:
        tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise RuntimeError(f"Config would become invalid TOML: {e}") from e

    dir_ = path.parent
    fd, tmp = tempfile.mkstemp(dir=str(dir_), suffix=".toml")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.replace(tmp, str(path))
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _get_config_dir() -> Path:
    """Return the config directory, delegating to the platform helper."""
    return _platform_config_dir()


# ─── Install-time configuration reference ─────────────────────────────────
# Appended to the config created by the first-run wizard and by install.sh so
# users can discover and uncomment options without leaving their editor. It is
# written fully commented, so appending it never changes current behaviour.
# Keep it valid *when uncommented*; avoid bare top-level section headers the
# wizard already emits (e.g. [model]) to prevent duplicate-table errors when a
# user uncomments a block.
CONFIG_REFERENCE: str = """
# ═══════════════════════════════════════════════════════════════════════════
#  NatShell — optional settings (everything below is commented out so it does
#  not change your current setup. Remove a leading "# " to enable any option.)
# ═══════════════════════════════════════════════════════════════════════════

# Local model tuning — add any of these to the [model] section at the top:
#   n_ctx       = 32768     # context-window tokens (0 = auto from model size)
#   n_threads   = 8         # CPU threads (0 = auto-detect)
#   n_gpu_layers= -1        # GPU layers: -1 all / 0 CPU-only / N
#   main_gpu    = -1        # GPU device index (-1 = auto-detect)
#   prompt_cache_mb = 256   # cache repeated prompt prefixes in RAM

# [agent]
#   temperature  = 0.3      # lower = more deterministic (0.3 is a good default)
#   max_steps    = 15       # max tool calls per request (auto-scales w/ context)
#   max_tokens   = 4096     # max tokens per generation (auto-scales w/ context)

# [safety]
#   mode        = "confirm"  # "confirm" | "warn" | "danger"
#   danger_fast = false      # skip ALL confirmations (sandboxed machines only)
#   # always_confirm = ["^sudo"]   # extra commands that must always confirm
#   # blocked        = ["^mkfs"]   # extra commands to block entirely

# [ui]
#   theme  = "dark"          # "dark" | "light"
#   copy_on_select = true    # copy mouse selection on release

# Use a remote API instead of the local model — uncomment the whole block:
# [remote]
#   url     = "http://localhost:11434/v1"
#   model   = "qwen3.5:4b"
#   api_key = ""
# [engine]
#   preferred = "remote"     # "auto" | "local" | "remote"

# Ollama server for /model commands
# [ollama]
#   url        = "http://localhost:11434"
#   default_model = "qwen3.5:9b"

# Switch presets at runtime with /profile <name>. Uncomment one to enable:
# [profiles.lite]
#   ollama_model = "qwen3.5:4b"
#   n_ctx = 8192
#   temperature = 0.3
#
# [profiles.balanced]
#   ollama_model = "qwen3.5:9b"
#   n_ctx = 32768
#   temperature = 0.3
#
# [profiles.coder]
#   ollama_model = "qwen3.5:35b-a3b"   # MoE, 3B-active (needs 24+ GB RAM)
#   n_ctx = 131072
#   temperature = 0.3
#
# [profiles.remote-api]
#   remote_url   = "https://api.example.com/v1"
#   remote_model = "gpt-4o"
#   api_key      = ""
#   n_ctx        = 128000
"""


@dataclass
class ModelConfig:
    path: str = "auto"
    hf_repo: str = "unsloth/Qwen3.5-4B-GGUF"
    hf_file: str = "Qwen3.5-4B-Q4_K_M.gguf"
    n_ctx: int = 0  # 0 = auto (inferred from model size)
    n_threads: int = 0
    n_gpu_layers: int = -1
    main_gpu: int = -1  # -1 = auto-detect best GPU
    prompt_cache: bool = True  # Enable llama-cpp-python RAM prompt cache
    prompt_cache_mb: int = 256  # Cache capacity in megabytes
    backend: str = "auto"  # "auto" | "llama-cpp-python" | "llama-server"
    llama_server_bin: str = ""  # Optional explicit path to llama-server
    llama_server_args: list[str] = field(default_factory=list)


@dataclass
class RemoteConfig:
    url: str | None = None
    model: str = ""
    api_key: str = ""
    n_ctx: int = 0  # 0 = auto (query server), >0 = override


@dataclass
class OllamaConfig:
    url: str = ""
    default_model: str = ""
    n_ctx: int = 0  # 0 = auto (query server), >0 = override


@dataclass
class AgentConfig:
    max_steps: int = 15
    plan_max_steps: int = 35  # Higher limit for plan execution steps
    temperature: float = 0.3
    max_tokens: int = 8192
    context_reserve: int = 0  # Extra tokens to reserve (0 = auto ~800 tokens)


@dataclass
class SafetyConfig:
    mode: str = "confirm"
    always_confirm: list[str] = field(default_factory=list)
    blocked: list[str] = field(default_factory=list)
    danger_fast: bool = False
    sandbox: str = "off"  # "off" | "auto" | "bwrap" | "seatbelt"
    sandbox_writable_paths: list[str] = field(default_factory=list)
    sandbox_allow_network: bool = False
    sandbox_strict: bool = False

    def sandbox_config(self):
        """Return a :class:`natshell.safety.sandbox.SandboxConfig` view."""
        from natshell.safety.sandbox import SandboxConfig

        return SandboxConfig(
            backend=self.sandbox,
            writable_paths=list(self.sandbox_writable_paths),
            allow_network=self.sandbox_allow_network,
            strict=self.sandbox_strict,
        )


@dataclass
class CompactionConfig:
    """Controls the LLM compaction tier (R2-5).

    When ``llm`` is enabled, dropping/compacting a window of conversation
    history first asks the local model for a one-shot summary; on timeout
    or engine failure it transparently falls back to the extractive
    summary that has always been produced (and after enough consecutive
    failures skips the LLM tier until the next run).
    """

    llm: bool = False                 # Enable the LLM summarizer tier
    max_messages: int = 30            # Max history messages summarized per call
    timeout: float = 30.0             # Seconds allowed before falling back


@dataclass
class AutotuneConfig:
    """Controls the run-history feedback half of R2-6.

    When ``max_tokens`` is enabled and the last recorded runs for this
    engine's model hit the output budget (``finish_reason == "length"``),
    the next run requests a larger ``max_tokens`` so the model is more
    likely to complete long answers.  Never applied when it would exceed
    :attr:`max_multiplier` times the current value, grow below
    :attr:`min_increase`, or push ``max_tokens`` above
    :attr:`max_value`.  Off by default — zero behaviour change.
    """

    max_tokens: bool = False          # Grow max_tokens from run history (opt-in)
    window: int = 8                   # Look back over at most this many runs
    min_truncated: int = 1            # ...at least this many of which truncated
    max_multiplier: float = 1.4       # ...but never more than ×1.4 in one step
    min_increase: int = 1000          # ...nor a growth smaller than 1000 tokens
    max_value: int = 65536            # ...nor above the hard 64K ceiling


@dataclass
class UIConfig:
    theme: str = "dark"
    copy_on_select: bool = True


@dataclass
class BackupConfig:
    enabled: bool = True
    max_per_file: int = 10


@dataclass
class EngineConfig:
    preferred: str = "auto"  # "auto", "local", or "remote"


@dataclass
class McpConfig:
    safety_mode: str = "strict"  # "strict" (confirm->error) or "permissive" (confirm->auto-approve)
    servers: list = field(default_factory=list)  # list[McpServerConfig]


@dataclass
class KiwixConfig:
    url: str = "http://localhost:8080"


@dataclass
class MemoryConfig:
    enabled: bool = True
    max_chars: int = 4000    # ~1000 tokens
    min_ctx: int = 16384     # Skip memory injection below this n_ctx


@dataclass
class PromptConfig:
    extra_instructions: str = ""
    persona: str = ""


@dataclass
class SkillsConfig:
    enabled: bool = True
    disabled: list[str] = field(default_factory=list)
    inject_in_compact: bool = False


@dataclass
class ProfileConfig:
    """A named configuration profile that can override settings across sections."""
    # Ollama/remote
    ollama_model: str = ""      # → ollama.default_model
    ollama_url: str = ""        # → ollama.url
    remote_url: str = ""        # → remote.url
    remote_model: str = ""      # → remote.model
    api_key: str = ""           # → remote.api_key
    # Context and inference
    n_ctx: int = 0              # → ollama.n_ctx or remote.n_ctx
    temperature: float = 0.0    # → agent.temperature (0.0 = don't override)
    # Engine
    engine: str = ""            # → engine.preferred ("local"/"remote")
    # Local model
    n_gpu_layers: int = -2      # → model.n_gpu_layers (-2 = don't override)


@dataclass
class NatShellConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    remote: RemoteConfig = field(default_factory=RemoteConfig)
    ollama: OllamaConfig = field(default_factory=OllamaConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    backup: BackupConfig = field(default_factory=BackupConfig)
    engine: EngineConfig = field(default_factory=EngineConfig)
    mcp: McpConfig = field(default_factory=McpConfig)
    kiwix: KiwixConfig = field(default_factory=KiwixConfig)
    prompt: PromptConfig = field(default_factory=PromptConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    skills: SkillsConfig = field(default_factory=SkillsConfig)
    profiles: dict[str, ProfileConfig] = field(default_factory=dict)
    compaction: CompactionConfig = field(default_factory=CompactionConfig)
    autotune: AutotuneConfig = field(default_factory=AutotuneConfig)
    hooks: object = field(default_factory=lambda: _default_hooks_config())


def _default_hooks_config():
    from natshell.agent.hooks import HooksConfig

    return HooksConfig()


# ── Valid config keys (section → {key: type_string}) ─────────────────────

VALID_CONFIG_KEYS: dict[str, dict[str, str]] = {
    "model": {
        "path": "str",
        "hf_repo": "str",
        "hf_file": "str",
        "n_ctx": "int",
        "n_threads": "int",
        "n_gpu_layers": "int",
        "main_gpu": "int",
        "prompt_cache": "bool",
        "prompt_cache_mb": "int",
        "backend": "str",
        "llama_server_bin": "str",
    },
    "remote": {
        "url": "str",
        "model": "str",
        "api_key": "str",
        "n_ctx": "int",
    },
    "ollama": {
        "url": "str",
        "default_model": "str",
        "n_ctx": "int",
    },
    "agent": {
        "max_steps": "int",
        "plan_max_steps": "int",
        "temperature": "float",
        "max_tokens": "int",
        "context_reserve": "int",
    },
    "safety": {
        "mode": "str",
        "danger_fast": "bool",
        "sandbox": "str",
        "sandbox_allow_network": "bool",
        "sandbox_strict": "bool",
    },
    "ui": {
        "theme": "str",
        "copy_on_select": "bool",
    },
    "backup": {
        "enabled": "bool",
        "max_per_file": "int",
    },
    "engine": {
        "preferred": "str",
    },
    "mcp": {
        "safety_mode": "str",
    },
    "kiwix": {
        "url": "str",
    },
    "prompt": {
        "extra_instructions": "str",
        "persona": "str",
    },
    "memory": {
        "enabled": "bool",
        "max_chars": "int",
        "min_ctx": "int",
    },
    "skills": {
        "enabled": "bool",
        "disabled": "list",
        "inject_in_compact": "bool",
    },
    "compaction": {
        "llm": "bool",
        "max_messages": "int",
        "timeout": "float",
    },
    "autotune": {
        "max_tokens": "bool",
        "window": "int",
        "min_truncated": "int",
        "max_multiplier": "float",
        "min_increase": "int",
        "max_value": "int",
    },
}

CONFIG_ENUMS: dict[str, dict[str, list[str]]] = {
    "model": {
        "backend": ["auto", "llama-cpp-python", "llama-server"],
    },
    "safety": {
        "mode": ["confirm", "warn", "danger"],
        "sandbox": ["off", "auto", "bwrap", "seatbelt"],
    },
    "engine": {
        "preferred": ["auto", "local", "remote"],
    },
    "mcp": {
        "safety_mode": ["strict", "permissive"],
    },
    "ui": {
        "theme": ["dark", "light"],
    },
}


def save_config_value(section: str, key: str, value: str | int | float | bool) -> Path:
    """Persist a single config value to the user config file.

    Uses simple line-based TOML editing (same pattern as save_engine_preference).
    Returns the path to the config file.
    """
    cfg_dir = _get_config_dir()
    cfg_dir.mkdir(parents=True, exist_ok=True)
    config_path = cfg_dir / "config.toml"

    if config_path.exists():
        lines = config_path.read_text().splitlines(keepends=True)
    else:
        lines = []

    # Format value as TOML (strings are escaped to prevent injection)
    if isinstance(value, bool):
        val_str = "true" if value else "false"
    elif isinstance(value, str):
        val_str = _toml_escape(value)
    else:
        val_str = str(value)

    section_header = f"[{section}]"
    section_idx = None
    next_section_idx = None
    key_idx = None

    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped == section_header:
            section_idx = i
        elif section_idx is not None and next_section_idx is None:
            if re.match(r"^\[.+\]", stripped):
                next_section_idx = i
            elif stripped.startswith(key) or stripped.startswith(f"# {key}"):
                # Verify this is the actual key, not a prefix match
                if re.match(rf"^#?\s*{re.escape(key)}\s*=", stripped):
                    key_idx = i

    new_line = f"{key} = {val_str}\n"

    if section_idx is not None:
        insert_at = next_section_idx if next_section_idx is not None else len(lines)
        if key_idx is not None:
            lines[key_idx] = new_line
        else:
            lines.insert(insert_at, new_line)
    else:
        if lines and not lines[-1].endswith("\n"):
            lines.append("\n")
        lines.append(f"\n{section_header}\n")
        lines.append(new_line)

    _write_config_atomically(config_path, "".join(lines))
    return config_path


def load_config(config_path: str | Path | None = None) -> NatShellConfig:
    """Load configuration from TOML file, falling back to defaults.

    Search order:
    1. Explicit config_path argument
    2. ~/.config/natshell/config.toml
    3. Built-in defaults
    """
    config = NatShellConfig()

    # Load defaults from bundled config
    default_path = Path(__file__).parent / "config.default.toml"
    if default_path.exists():
        _merge_toml(config, default_path)

    # Load user config
    if config_path:
        user_path = Path(config_path)
    else:
        user_path = _get_config_dir() / "config.toml"

    if user_path.exists():
        _merge_toml(config, user_path)

    # Support NATSHELL_API_KEY environment variable as alternative to config file
    env_api_key = os.environ.get("NATSHELL_API_KEY")
    if env_api_key:
        config.remote.api_key = env_api_key

    # Warn if config file contains an API key and has permissive permissions
    # (Unix permission bits are meaningless on Windows — skip the check)
    if config.remote.api_key and user_path.exists():
        from natshell.platform import is_windows

        if not is_windows():
            try:
                perms = user_path.stat().st_mode & 0o777
                if perms & 0o077:
                    logger.warning(
                        "Config file %s has permissive permissions (%04o) "
                        "and contains an API key. Run: chmod 600 %s",
                        user_path,
                        perms,
                        user_path,
                    )
            except OSError:
                pass

    return config


_SECTIONS = (
    "model", "remote", "ollama", "agent", "safety",
    "ui", "backup", "engine", "mcp", "kiwix", "prompt", "memory", "skills",
    "compaction", "autotune",
)


def _merge_toml(config: NatShellConfig, path: Path) -> None:
    """Merge a TOML file into the config, overwriting only specified fields.

    If *path* is unreadable or contains invalid TOML, log a warning and skip —
    so a corrupted config file never prevents NatShell from starting.
    """
    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
    except (tomllib.TOMLDecodeError, OSError) as e:
        logger.error("Failed to load %s: %s — skipping.", path.name, e)
        return

    for section_name in _SECTIONS:
        if section_name in data:
            section_obj = getattr(config, section_name, None)
            if section_obj is None:
                continue
            for key, value in data[section_name].items():
                # Skip nested tables handled explicitly below
                if section_name == "mcp" and key == "servers":
                    continue
                if section_name == "safety" and key == "sandbox" and isinstance(value, dict):
                    if "backend" in value:
                        config.safety.sandbox = str(value["backend"])
                    if "writable_paths" in value and isinstance(value["writable_paths"], list):
                        config.safety.sandbox_writable_paths = [
                            str(p) for p in value["writable_paths"]
                        ]
                    if "allow_network" in value:
                        config.safety.sandbox_allow_network = bool(value["allow_network"])
                    if "strict" in value:
                        config.safety.sandbox_strict = bool(value["strict"])
                    continue
                if hasattr(section_obj, key):
                    setattr(section_obj, key, value)

    # Parse [mcp.servers.<name>] client definitions
    mcp_data = data.get("mcp")
    if isinstance(mcp_data, dict) and isinstance(mcp_data.get("servers"), dict):
        from natshell.mcp_client import McpServerConfig

        servers_by_name = {s.name: s for s in config.mcp.servers}
        for srv_name, srv_cfg in mcp_data["servers"].items():
            if not isinstance(srv_cfg, dict) or not srv_cfg.get("command"):
                continue
            servers_by_name[srv_name] = McpServerConfig(
                name=str(srv_name),
                command=str(srv_cfg["command"]),
                args=[str(a) for a in srv_cfg.get("args", [])],
                env={str(k): str(v) for k, v in (srv_cfg.get("env") or {}).items()},
                enabled=bool(srv_cfg.get("enabled", True)),
                lazy=bool(srv_cfg.get("lazy", False)),
                requires_confirmation=bool(srv_cfg.get("requires_confirmation", True)),
                timeout=int(srv_cfg.get("timeout", 30)),
            )
        config.mcp.servers = list(servers_by_name.values())

    # Parse [[hooks.<event>]] lifecycle hook definitions
    hooks_data = data.get("hooks")
    if isinstance(hooks_data, dict):
        from natshell.agent.hooks import HookRule, HooksConfig

        if not isinstance(config.hooks, HooksConfig):
            config.hooks = HooksConfig()
        for event_name in ("pre_tool_use", "post_tool_use", "stop", "session_start"):
            raw_list = hooks_data.get(event_name)
            if not isinstance(raw_list, list):
                continue
            rules: list[HookRule] = []
            for entry in raw_list:
                if isinstance(entry, dict) and entry.get("command"):
                    rules.append(
                        HookRule(
                            command=str(entry["command"]),
                            matcher=str(entry.get("matcher", "")),
                            timeout=int(entry.get("timeout", 15)),
                        )
                    )
            setattr(config.hooks, event_name, rules)

    if "profiles" in data:
        for name, profile_data in data["profiles"].items():
            if isinstance(profile_data, dict):
                profile = ProfileConfig()
                for key, value in profile_data.items():
                    if hasattr(profile, key):
                        setattr(profile, key, value)
                config.profiles[name] = profile


def save_skills_disabled(disabled: list[str]) -> Path:
    """Persist the skills.disabled list to the user config file."""
    cfg_dir = _get_config_dir()
    cfg_dir.mkdir(parents=True, exist_ok=True)
    config_path = cfg_dir / "config.toml"

    if config_path.exists():
        lines = config_path.read_text().splitlines(keepends=True)
    else:
        lines = []

    items = ", ".join(_toml_escape(n) for n in disabled)
    val_str = f"[{items}]"
    key = "disabled"
    section_header = "[skills]"

    section_idx = None
    next_section_idx = None
    key_idx = None

    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped == section_header:
            section_idx = i
        elif section_idx is not None and next_section_idx is None:
            if re.match(r"^\[.+\]", stripped):
                next_section_idx = i
            elif re.match(rf"^#?\s*{re.escape(key)}\s*=", stripped):
                key_idx = i

    new_line = f"{key} = {val_str}\n"

    if section_idx is not None:
        insert_at = next_section_idx if next_section_idx is not None else len(lines)
        if key_idx is not None:
            lines[key_idx] = new_line
        else:
            lines.insert(insert_at, new_line)
    else:
        if lines and not lines[-1].endswith("\n"):
            lines.append("\n")
        lines.append(f"\n{section_header}\n")
        lines.append(new_line)

    _write_config_atomically(config_path, "".join(lines))
    return config_path


def save_config_values(
    section: str, values: dict[str, str | int | float | bool]
) -> Path:
    """Persist multiple config values in one section. Returns the config path."""
    path = None
    for key, value in values.items():
        path = save_config_value(section, key, value)
    return path  # type: ignore[return-value]


def save_ollama_default(model_name: str, url: str | None = None) -> Path:
    """Persist the default Ollama model (and optionally URL) to user config."""
    values: dict[str, str | int | float | bool] = {"default_model": model_name}
    if url:
        values["url"] = url
    return save_config_values("ollama", values)


def save_model_config(hf_repo: str, hf_file: str) -> Path:
    """Persist the default local model (hf_repo / hf_file) to user config."""
    return save_config_values("model", {"hf_repo": hf_repo, "hf_file": hf_file})


def save_engine_preference(preferred: str) -> Path:
    """Persist the engine preference ("local", "remote", or "auto") to user config."""
    return save_config_value("engine", "preferred", preferred)


def list_profiles(config: NatShellConfig) -> list[str]:
    """Return available profile names."""
    return sorted(config.profiles.keys())


def apply_profile(config: NatShellConfig, name: str) -> None:
    """Apply a named profile to the config, overriding only non-default values.

    Raises KeyError if the profile name is not found.
    """
    if name not in config.profiles:
        raise KeyError(f"Unknown profile: {name}")

    profile = config.profiles[name]

    if profile.ollama_model:
        config.ollama.default_model = profile.ollama_model
    if profile.ollama_url:
        config.ollama.url = profile.ollama_url
    if profile.remote_url:
        config.remote.url = profile.remote_url
    if profile.remote_model:
        config.remote.model = profile.remote_model
    if profile.api_key:
        config.remote.api_key = profile.api_key
    if profile.n_ctx:
        config.ollama.n_ctx = profile.n_ctx
        config.remote.n_ctx = profile.n_ctx
    if profile.temperature:
        config.agent.temperature = profile.temperature
    if profile.engine:
        config.engine.preferred = profile.engine
    if profile.n_gpu_layers != -2:
        config.model.n_gpu_layers = profile.n_gpu_layers
