"""The adapter's own Codex home, so the host's Codex settings, MCP servers, plugins and AGENTS.md never load.

It holds only our `config.toml` (every optional ability off) and the sign-in, **linked** to the host's `auth.json` and
never copied: Codex refresh tokens are single use, so a stale copy stops working.
"""

import os
import secrets
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from ..transport import _positive_count, _positive_number

DEFAULT_MODEL = "gpt-6.1-sol"
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh")
AUTH_FILE = "auth.json"
CONFIG_FILE = "config.toml"
# Host settings that could move Codex to an API key or another endpoint: always blanked.
BLANKED_ENV = ("CODEX_API_KEY", "OPENAI_BASE_URL", "OPENAI_API_KEY")
FEATURES_OFF = (
    "shell_tool",
    "unified_exec",
    "unified_exec_tty",
    "shell_snapshot",
    "apps",
    "plugins",
    "remote_plugin",
    "hooks",
    "memories",
    "multi_agent",
    "multi_agent_v2",
    "image_generation",
    "view_image",
    "browser_use",
    "browser_use_external",
    "in_app_browser",
    "computer_use",
    "goals",
    "sleep_tool",
    "tool_suggest",
    "skill_search",
    "skill_mcp_dependency_install",
    "workspace_dependencies",
    "in_app_local_automation",
)


@dataclass(frozen=True, slots=True)
class CodexSettings:
    program: str
    auth_file: Path
    root: Path
    reasoning_effort: str = "medium"
    timeout_seconds: float = 600.0
    tool_wait_seconds: float = 600.0
    max_concurrency: int = 4
    max_queue_length: int = 20
    session_inactivity_window_seconds: float = 14400.0

    @property
    def home(self) -> Path:
        return self.root / "home"

    @property
    def work(self) -> Path:
        return self.root / "work"


def _program(configured: str) -> str:
    """The configured program, else the one installed with the adapter, else `codex` on the path."""
    if configured:
        return configured
    try:
        from codex_cli_bin import bundled_codex_path

        return str(bundled_codex_path())
    except (ImportError, FileNotFoundError):
        return "codex"


def read_codex_settings(environment: Mapping[str, str]) -> CodexSettings:
    def text(key: str) -> str:
        return environment.get(key, "").strip()

    effort = text("CODEX_REASONING_EFFORT")
    return CodexSettings(
        program=_program(text("CODEX_PATH")),
        auth_file=Path(text("CODEX_AUTH_FILE") or f"{text('CODEX_HOME') or '~/.codex'}/{AUTH_FILE}").expanduser(),
        root=(Path(tempfile.gettempdir()) / "claude-subscription-adapter-codex").resolve(),
        reasoning_effort=effort if effort in EFFORTS else "medium",
        timeout_seconds=_positive_number(environment, "CODEX_TIMEOUT_SECONDS", 600.0),
        tool_wait_seconds=_positive_number(environment, "CODEX_TOOL_WAIT_SECONDS", 600.0),
        max_concurrency=_positive_count(environment, "CODEX_MAX_CONCURRENCY", 4),
        max_queue_length=_positive_count(environment, "CODEX_MAX_QUEUE_LENGTH", 20),
        session_inactivity_window_seconds=_positive_number(
            environment, "CODEX_SESSION_INACTIVITY_WINDOW_SECONDS", 14400.0
        ),
    )


def config_toml() -> str:
    return "\n".join(
        [
            'web_search = "disabled"',
            "project_doc_max_bytes = 0",
            "check_for_update_on_startup = false",
            "experimental_use_unified_exec_tool = false",
            "",
            "[history]",
            'persistence = "none"',
            "",
            "[memories]",
            "generate_memories = false",
            "use_memories = false",
            "",
            "[skills]",
            "include_instructions = false",
            "",
            "[skills.bundled]",
            "enabled = false",
            "",
            "[features]",
            *(f"{name} = false" for name in FEATURES_OFF),
            "",
        ]
    )


def app_server_args() -> list[str]:
    return ["app-server", "-c", 'web_search="live"']


def _temp(home: Path, name: str) -> Path:
    return home / f".{name}.{os.getpid()}.{secrets.token_hex(4)}"


def prepare_home(settings: CodexSettings) -> bool:
    """Create the private folders, write our config and link the sign-in. False when the host has no sign-in."""
    for folder in (settings.root, settings.home, settings.work):
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        folder.chmod(0o700)
    config, text = settings.home / CONFIG_FILE, config_toml()
    if not config.is_file() or config.read_text("utf-8") != text:
        temp = _temp(settings.home, CONFIG_FILE)
        temp.write_text(text, "utf-8")
        temp.replace(config)
    if not settings.auth_file.is_file():
        return False
    target = settings.home / AUTH_FILE
    if not (target.is_symlink() and target.readlink() == settings.auth_file):
        temp = _temp(settings.home, AUTH_FILE)
        temp.symlink_to(settings.auth_file)
        temp.replace(target)
    return True


def child_environment(environment: Mapping[str, str], settings: CodexSettings) -> dict[str, str]:
    kept = {key: value for key, value in environment.items() if not key.startswith("CSA_")}
    return {**kept, "CODEX_HOME": str(settings.home), **dict.fromkeys(BLANKED_ENV, "")}


def rollouts(settings: CodexSettings) -> list[Path]:
    """The threads Codex saved for continued conversations."""
    folder = settings.home / "sessions"
    return sorted(folder.rglob("rollout-*.jsonl")) if folder.is_dir() else []
