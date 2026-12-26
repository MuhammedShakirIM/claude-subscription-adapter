import json
import os
from dataclasses import dataclass, field
from ipaddress import ip_address
from pathlib import Path

from dotenv import load_dotenv

from .codex.home import DEFAULT_MODEL as DEFAULT_CODEX_MODEL

DEFAULT_MODELS = {"sonnet": "claude-sonnet-5-5", "opus": "claude-opus-5-5"}


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 9001
    api_key: str | None = None
    models: dict[str, str] = field(default_factory=lambda: DEFAULT_MODELS.copy())

    codex_model: str = DEFAULT_CODEX_MODEL

    def route(self, name: str) -> tuple[str, str]:
        """The CLI that answers a requested model ("claude" or "codex") and the model name it is given."""
        model = self.models.get(name, name).strip()
        if model == "codex":
            return "codex", self.codex_model
        if model.startswith("codex/") and model != "codex/":
            return "codex", model.removeprefix("codex/")
        return ("codex" if model.startswith("gpt-") else "claude"), model

    def validate(self):
        try:
            local = ip_address(self.host).is_loopback
        except ValueError:
            local = self.host == "localhost"
        if not local and not self.api_key:
            raise ValueError("CLI_ADAPTERS_API_KEY is required for non-loopback binding")
        if not 1 <= self.port <= 65535:
            raise ValueError("port must be between 1 and 65535")
        if not isinstance(self.models, dict):
            # This is operator-supplied configuration; cli.main presents every invalid setting uniformly.
            raise ValueError("CLI_ADAPTERS_MODELS must be a JSON object mapping non-empty string aliases to model names")  # noqa: TRY004
        for alias, model in self.models.items():
            if not isinstance(alias, str) or not alias.strip() or not isinstance(model, str) or not model.strip():
                raise ValueError("CLI_ADAPTERS_MODELS must map non-empty string aliases to non-empty string model names")

    @classmethod
    def from_env(cls):
        # Local configuration is convenient for development, while real environment variables remain authoritative.
        load_dotenv(dotenv_path=Path.cwd() / ".env", override=False)
        raw_models = os.getenv("CLI_ADAPTERS_MODELS", json.dumps(DEFAULT_MODELS))
        try:
            models = json.loads(raw_models)
        except json.JSONDecodeError as exc:
            raise ValueError("CLI_ADAPTERS_MODELS must be valid JSON object mapping aliases to model names") from exc
        try:
            port = int(os.getenv("CLI_ADAPTERS_PORT", "9001"))
        except ValueError as exc:
            raise ValueError("CLI_ADAPTERS_PORT must be an integer") from exc

        config = cls(
            host=os.getenv("CLI_ADAPTERS_HOST", "127.0.0.1"),
            port=port,
            api_key=os.getenv("CLI_ADAPTERS_API_KEY"),
            models=models,
            codex_model=os.getenv("CODEX_MODEL", "").strip() or DEFAULT_CODEX_MODEL,
        )
        config.validate()
        return config
