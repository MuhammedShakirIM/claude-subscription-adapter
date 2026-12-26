"""Codex CLI failures, each mapped to one caller-facing error."""

import json
import re
from typing import Any

from ..errors import _duration, _trim
from ..schemas import AdapterError

_USAGE_LIMIT = re.compile(r"usagelimitexceeded|usage[_ ]limit|hit your (?:usage )?limit", re.IGNORECASE)
_TOO_LONG = re.compile(r"contextwindowexceeded|context[_ ]window|context length", re.IGNORECASE)
_NOT_SIGNED_IN = re.compile(
    r"\bunauthorized\b|\b401\b|invalid_grant|refresh_token_reused|not (?:logged|signed) in|log ?in again"
    r"|sign ?in again|token (?:is )?expired",
    re.IGNORECASE,
)
_TOO_MANY = re.compile(r"ratelimitexceeded|rate[_ ]limit|\b429\b|too many requests", re.IGNORECASE)


def classify(error: Any) -> AdapterError:
    """The failure a turn's error, or an error answer to one of our requests, represents."""
    text = error if isinstance(error, str) else json.dumps(error, ensure_ascii=False, default=str)
    if _USAGE_LIMIT.search(text):
        return AdapterError(
            status_code=429, code="usage_limit", message="Codex's usage limit is reached. Try again later."
        )
    if _TOO_LONG.search(text):
        return AdapterError(status_code=400, code="prompt_too_long", message="Prompt is too long for the model.")
    if _NOT_SIGNED_IN.search(text):  # stays broken until someone fixes it: never reported as a rate limit
        return not_signed_in()
    if _TOO_MANY.search(text):
        return AdapterError(status_code=429, code="rate_limited", message="Codex CLI was rate limited.")
    message = error.get("message") if isinstance(error, dict) else error
    return other(message if isinstance(message, str) else "")


def not_installed(program: str) -> AdapterError:
    return AdapterError(
        status_code=503,
        code="cli_not_installed",
        message=f"Codex CLI is not installed on the adapter server: `{program}` was not found. Set CODEX_PATH.",
    )


def not_signed_in() -> AdapterError:
    return AdapterError(
        status_code=503,
        code="cli_not_authenticated",
        message="Codex CLI is not signed in on the adapter server. Run `codex login` there with the ChatGPT account.",
    )


def busy(waiting: int, seconds: int) -> AdapterError:
    return AdapterError(
        status_code=429,
        code="queue_full",
        message=f"Codex CLI is busy: {waiting} requests are already waiting. Try again in about {seconds}s.",
        retry_after=seconds,
    )


def timed_out(seconds: float) -> AdapterError:
    return AdapterError(status_code=504, code="timed_out", message=f"Codex CLI timed out after {_duration(seconds)}s.")


def forbidden(kind: str) -> AdapterError:
    return AdapterError(
        status_code=502,
        code="forbidden_ability",
        message=f"Codex CLI tried to use an ability it is not allowed ({_trim(kind)}), so the answer was stopped.",
    )


def other(detail: str = "") -> AdapterError:
    said = _trim(detail)
    return AdapterError(
        status_code=502, code="cli_error", message="Codex CLI stopped with an error." + (f" {said}" if said else "")
    )
