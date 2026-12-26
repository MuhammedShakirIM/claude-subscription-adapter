"""Chat completions answered by `codex app-server`, one process per answer.

The caller's tools are handed to Codex as dynamic tools. When Codex asks for one, the calls are returned to the caller
and **the turn stays open**; the caller's next request, carrying the results, answers Codex and goes on reading the
same turn. When that open turn is gone (waited too long, server restarted, instructions or tools changed) a fresh
thread is given the whole conversation instead, so the caller never notices.

Codex's only own ability is web search. Any other request from it is refused, and an item of another kind stops the
answer.
"""

import asyncio
import contextlib
import json
import logging
import time
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass, field
from hashlib import sha256
from math import ceil
from os import environ
from typing import Any

from ..schemas import AdapterError, Choices, GenericStreamingChunk, Message, ModelResponse, Usage
from ..service import _fingerprint, _identity, _request_options, _session_key
from ..streaming import ToolCall, closing_chunk, text_chunk, tool_call_chunk, web_search_chunk
from ..tools import ClientTool, read_client_tools, with_caller_machine_note
from ..transformation import ConversationTurn, prepare_cli_input
from . import failures
from .home import (
    EFFORTS,
    CodexSettings,
    app_server_args,
    child_environment,
    prepare_home,
    read_codex_settings,
    rollouts,
)
from .process import start_app_server
from .rpc import Closed, Rpc, RpcError, Starter, open_rpc

logger = logging.getLogger(__name__)

INTERRUPT_WAIT_SECONDS = 5.0
HISTORY_CHARS = 700_000
HISTORY_FRAME = "Earlier in this conversation:"
HISTORY_LEFT_OUT = "(The oldest messages are left out here: the conversation is too long to give whole.)"
DEFAULT_INSTRUCTIONS = "You are a helpful assistant."
ALLOWED_ITEMS = frozenset(
    {"userMessage", "agentMessage", "reasoning", "plan", "contextCompaction", "dynamicToolCall", "webSearch"}
)
TOKEN_KEYS = {
    "input": "inputTokens",
    "cached": "cachedInputTokens",
    "written": "cacheWriteInputTokens",
    "output": "outputTokens",
}


def _no_tokens() -> dict[str, int]:
    return dict.fromkeys(TOKEN_KEYS, 0)


def _object(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _tokens(breakdown: Any) -> dict[str, int]:
    found = _object(breakdown)
    return {
        key: max(0, int(value)) if isinstance(value := found.get(name), (int, float)) else 0
        for key, name in TOKEN_KEYS.items()
    }


@dataclass
class _Turn:
    """One open Codex turn, kept between the requests of one tool loop."""

    rpc: Rpc
    mark: str
    thread_id: str = ""
    turn_id: str = ""
    turn_open: bool = False
    pending: dict[str, Any] = field(default_factory=dict)
    """The caller's tool calls Codex waits on: call id -> its JSON-RPC request id."""
    text_item: str = ""
    wrote: bool = False
    baseline: dict[str, int] | None = None
    reported: dict[str, int] = field(default_factory=_no_tokens)
    current: dict[str, int] = field(default_factory=_no_tokens)
    expiry: asyncio.TimerHandle | None = None
    closed: bool = False

    async def close(self) -> None:
        """Interrupt an open turn and end the program. Runs once."""
        if self.closed:
            return
        self.closed = True
        if self.expiry is not None:
            self.expiry.cancel()
        try:
            if self.turn_open and not self.rpc.closed:
                with contextlib.suppress(Exception):
                    async with asyncio.timeout(INTERRUPT_WAIT_SECONDS):
                        await self.rpc.call("turn/interrupt", {"threadId": self.thread_id, "turnId": self.turn_id})
        finally:
            await self.rpc.close()

    def usage(self) -> Usage:
        """The use since the last round: a tool loop's rounds add up to the turn's total."""
        used = {key: max(0, self.current[key] - self.reported[key]) for key in self.current}
        self.reported = dict(self.current)
        return Usage(
            prompt_tokens=used["input"],
            completion_tokens=used["output"],
            total_tokens=used["input"] + used["output"],
            prompt_tokens_details={"text_tokens": max(0, used["input"] - used["cached"] - used["written"])},
            cache_read_input_tokens=used["cached"],
            cache_creation_input_tokens=used["written"],
        )


@dataclass(frozen=True)
class _Session:
    """A finished thread a later request with the same key may go on with."""

    thread_id: str
    mark: str
    turns: int
    digest: str
    touched: float


@dataclass(frozen=True)
class _Call:
    settings: CodexSettings
    model: str
    effort: str
    instructions: str
    turns: tuple[ConversationTurn, ...]
    tools: tuple[ClientTool, ...]
    results: Mapping[str, str]
    mark: str
    session_key: str | None


class _Line:
    """At most `max_concurrency` answers written at once; `max_queue_length` more may wait."""

    def __init__(self) -> None:
        self._guards: dict[int, asyncio.Semaphore] = {}
        self._waiting = 0
        self._last_run_seconds = 30.0

    @asynccontextmanager
    async def slot(self, settings: CodexSettings) -> AsyncIterator[None]:
        guard = self._guards.setdefault(settings.max_concurrency, asyncio.Semaphore(settings.max_concurrency))
        if guard.locked() and self._waiting >= settings.max_queue_length:
            raise failures.busy(self._waiting, ceil(self._last_run_seconds))
        self._waiting += 1
        try:
            await guard.acquire()
        finally:
            self._waiting -= 1
        started = time.monotonic()
        try:
            yield
        finally:
            self._last_run_seconds = max(1.0, time.monotonic() - started)
            guard.release()


def dynamic_tools(tools: Sequence[ClientTool]) -> list[dict[str, Any]]:
    return [
        {"type": "function", "name": t.name, "description": t.description, "inputSchema": dict(t.parameters)}
        for t in tools
    ]


def _digest(turns: Sequence[ConversationTurn]) -> str:
    return sha256(json.dumps([[t.role, t.content, [p.url for p in t.pictures]] for t in turns]).encode()).hexdigest()


def within_room(turns: Sequence[ConversationTurn]) -> tuple[ConversationTurn, ...]:
    """The newest turns that fit in `HISTORY_CHARS`; the last one always. A turn is given whole or not at all."""
    room, first = HISTORY_CHARS, len(turns) - 1
    for index in range(len(turns) - 1, -1, -1):
        room -= len(turns[index].content) + 2
        if room < 0:
            break
        first = index
    return tuple(turns[first:])


def fresh_text(turns: Sequence[ConversationTurn], *, left_out: bool = False) -> str:
    """What a new thread is sent: the earlier conversation as one block of text, then the new message."""
    last_answer = max((i for i, turn in enumerate(turns) if turn.role == "assistant"), default=-1)
    earlier, new = turns[: last_answer + 1], "\n\n".join(turn.content for turn in turns[last_answer + 1 :])
    if not earlier and not left_out:
        return new
    history = [*([HISTORY_LEFT_OUT] if left_out else []), *(f"[{turn.role}]\n{turn.content}" for turn in earlier)]
    return "\n\n".join([HISTORY_FRAME, *history, new]).strip()


def _input(text: str, turns: Sequence[ConversationTurn]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = [{"type": "text", "text": text, "text_elements": []}]
    for picture in (picture for turn in turns for picture in turn.pictures):
        items.append({"type": "text", "text": f"Picture {picture.number}:", "text_elements": []})
        items.append({"type": "image", "url": picture.url})
    return items


def _trailing_results(messages: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """The tool results the request ends with; none when the caller added something after them."""
    results: dict[str, str] = {}
    for message in reversed(messages):
        if message.get("role") != "tool":
            return results if message.get("role") == "assistant" else {}
        content = message.get("content")
        if isinstance(content, list):
            content = "\n".join(str(part.get("text") or "") for part in content if isinstance(part, Mapping))
        results[str(message.get("tool_call_id"))] = str(content or "").strip() or "(empty result)"
    return {}


def _query(item: Mapping[str, Any]) -> str:
    if isinstance(query := item.get("query"), str) and query:
        return query
    queries = _object(item.get("action")).get("queries")
    return "; ".join(q for q in queries if isinstance(q, str)) if isinstance(queries, list) else ""


def _search_summary(item: Mapping[str, Any]) -> str:
    if isinstance(results := item.get("results"), list) and results:
        return f"{len(results)} result{'s' if len(results) != 1 else ''}"
    url = _object(item.get("action")).get("url")
    return url[:200] if isinstance(url, str) else ""


class CodexService:
    def __init__(
        self,
        starter: Starter = start_app_server,
        environment: Mapping[str, str] | None = None,
        settings: CodexSettings | None = None,
    ) -> None:
        self._starter = starter
        self._environment = environ if environment is None else environment
        self._fixed_settings = settings
        self._line = _Line()
        self._open_turns: dict[str, _Turn] = {}
        """Turns waiting for the caller's tool results, under each call id they wait on."""
        self._sessions: dict[str, _Session] = {}
        self._closing: set[asyncio.Task[None]] = set()

    def settings(self) -> CodexSettings:
        return self._fixed_settings or read_codex_settings(self._environment)

    def _prepare(self, model: str, messages: list[Any], optional_params: object, request_metadata: object) -> _Call:
        params = _request_options(optional_params)
        settings = self.settings()
        prepared = prepare_cli_input(messages)
        if not prepared.conversation:
            raise AdapterError(status_code=400, message="At least one user or assistant message is needed to answer.")
        tools = read_client_tools(params.get("tools"), params.get("tool_choice"))
        asked = params.get("reasoning_effort")
        effort = asked if isinstance(asked, str) and asked in EFFORTS else settings.reasoning_effort
        system = prepared.system_prompt or DEFAULT_INSTRUCTIONS
        key = _session_key(params, request_metadata)
        return _Call(
            settings=settings,
            model=model,
            effort=effort,
            instructions=with_caller_machine_note(system) if tools else system,
            turns=prepared.conversation,
            tools=tools,
            results=_trailing_results(messages),
            mark=sha256(json.dumps([model, system, dynamic_tools(tools)], sort_keys=True).encode()).hexdigest(),
            session_key=None if key is None else f"{key}:{_fingerprint(_identity(system))}",
        )

    async def _start(self, settings: CodexSettings) -> Rpc:
        if not prepare_home(settings):
            raise failures.not_signed_in()
        try:
            return await open_rpc(
                self._starter,
                program=settings.program,
                args=app_server_args(),
                env=child_environment(self._environment, settings),
                cwd=str(settings.work),
            )
        except FileNotFoundError:
            raise failures.not_installed(settings.program) from None
        except OSError as exc:
            raise failures.other(str(exc)) from None

    def _claim(self, call: _Call) -> _Turn | None:
        """Take the open turn these results belong to. One that no longer fits the request is closed."""
        turn = next((self._open_turns[i] for i in call.results if i in self._open_turns), None)
        if turn is None:
            return None
        self._forget(turn)
        if turn.closed or turn.mark != call.mark or not turn.pending.keys() <= call.results.keys():
            self._close_later(turn)
            return None
        return turn

    def _forget(self, turn: _Turn) -> None:
        if turn.expiry is not None:
            turn.expiry.cancel()
        for call_id in turn.pending:
            self._open_turns.pop(call_id, None)

    def _close_later(self, turn: _Turn) -> None:
        task = asyncio.create_task(turn.close())
        self._closing.add(task)
        task.add_done_callback(self._closing.discard)

    def _park(self, turn: _Turn, wait_seconds: float) -> None:
        """Keep the turn open for the caller's results; it is closed when they do not come in time."""

        def expire() -> None:
            self._forget(turn)
            self._close_later(turn)

        self._open_turns.update(dict.fromkeys(turn.pending, turn))
        turn.expiry = asyncio.get_running_loop().call_later(wait_seconds, expire)

    async def _go_on(self, call: _Call) -> _Turn | None:
        """The open turn, with Codex given the results it waits on; None when there is none or its program ended."""
        if (turn := self._claim(call)) is None:
            return None
        try:
            pending, turn.pending = turn.pending, {}
            for call_id, request_id in pending.items():
                content = [{"type": "inputText", "text": call.results[call_id]}]
                await turn.rpc.respond(request_id, {"success": True, "contentItems": content})
        except Closed:
            await turn.close()
            return None
        except BaseException:
            await turn.close()
            raise
        return turn

    def _resumable(self, call: _Call) -> _Session | None:
        """Taken out while in use, so two requests never write to one thread."""
        saved = self._sessions.pop(call.session_key, None) if call.session_key is not None else None
        if (
            saved is None
            or saved.mark != call.mark
            or len(call.turns) <= saved.turns + 1
            or call.turns[saved.turns].role != "assistant"
            or _digest(call.turns[: saved.turns]) != saved.digest
        ):
            return None
        return saved

    async def _open(self, call: _Call) -> _Turn:
        saved = self._resumable(call)
        turn = _Turn(rpc=await self._start(call.settings), mark=call.mark)
        try:
            common = {
                "approvalPolicy": "never",
                "sandbox": "read-only",
                "cwd": str(call.settings.work),
                "baseInstructions": call.instructions,
                "personality": "none",
                "model": call.model,
            }
            if saved is not None:
                try:
                    await turn.rpc.call("thread/resume", {"threadId": saved.thread_id, **common})
                    turn.thread_id = saved.thread_id
                except RpcError:
                    saved = None  # its saved copy is gone: a fresh thread with the whole conversation
            if saved is None:
                started = await turn.rpc.call(
                    "thread/start",
                    {**common, "dynamicTools": dynamic_tools(call.tools), "ephemeral": call.session_key is None},
                )
                turn.thread_id = str(_object(_object(started).get("thread")).get("id") or "")
                if not turn.thread_id:
                    raise failures.other()
                given = within_room(call.turns)
                text = fresh_text(given, left_out=len(given) < len(call.turns))
            else:
                given = call.turns[saved.turns + 1 :]
                text = "\n\n".join(t.content for t in given)
            begun = await turn.rpc.call(
                "turn/start", {"threadId": turn.thread_id, "input": _input(text, given), "effort": call.effort}
            )
            turn.turn_id = str(_object(_object(begun).get("turn")).get("id") or "")
            turn.turn_open = True
        except BaseException:
            await turn.close()
            raise
        return turn

    async def _read(
        self, turn: _Turn, call: _Call, deadline: float
    ) -> AsyncIterator[GenericStreamingChunk | tuple[ToolCall, ...]]:
        """Read the open turn: text and web searches as they come. Ends with the caller's tool calls, () for none."""
        calls: list[ToolCall] = []
        while True:
            if calls:
                if (message := turn.rpc.next_queued()) is None:
                    yield tuple(calls)  # every call already received is handed over together
                    return
            else:
                async with asyncio.timeout_at(deadline):
                    message = await turn.rpc.next()
                if message is None:
                    raise failures.other("The program ended before it finished its answer.")
            method, params = str(message.get("method") or ""), _object(message.get("params"))
            if "id" in message:  # a request from Codex
                call_id = params.get("callId")
                if (
                    method == "item/tool/call"
                    and params.get("threadId") == turn.thread_id
                    and isinstance(call_id, str)
                    and any(tool.name == params.get("tool") for tool in call.tools)
                ):
                    turn.pending[call_id] = message["id"]
                    arguments = json.dumps(params.get("arguments") or {}, ensure_ascii=False)
                    calls.append(ToolCall(id=call_id, name=str(params["tool"]), arguments=arguments))
                else:
                    await turn.rpc.refuse(message["id"])
                continue
            if params.get("turnId") not in (None, turn.turn_id) or params.get("threadId") not in (None, turn.thread_id):
                continue
            if method == "item/agentMessage/delta":
                if not (piece := str(params.get("delta") or "")):
                    continue
                item_id = str(params.get("itemId") or "")
                if item_id != turn.text_item and turn.wrote:
                    piece = "\n\n" + piece.lstrip()  # a new message of the same turn starts a new paragraph
                turn.text_item, turn.wrote = item_id, True
                yield text_chunk(piece)
            elif method in ("item/started", "item/completed"):
                item = _object(params.get("item"))
                kind = str(item.get("type") or "")
                if kind not in ALLOWED_ITEMS:
                    raise failures.forbidden(kind)
                if kind == "webSearch":
                    done = method == "item/completed"
                    yield web_search_chunk(
                        id=str(item.get("id") or "web"),
                        status="results" if done else "started",
                        query=_query(item),
                        summary=_search_summary(item) if done else "",
                    )
            elif method == "thread/tokenUsage/updated":
                usage = _object(params.get("tokenUsage"))
                total, last = _tokens(usage.get("total")), _tokens(usage.get("last"))
                if turn.baseline is None:
                    turn.baseline = {key: max(0, total[key] - last[key]) for key in total}
                turn.current = {key: max(0, total[key] - turn.baseline[key]) for key in total}
            elif method == "turn/completed":
                ended = _object(params.get("turn"))
                if ended.get("id") != turn.turn_id:
                    continue
                turn.turn_open = False
                if ended.get("status") == "failed":
                    raise failures.classify(ended.get("error"))
                if ended.get("status") != "completed":
                    raise failures.other()
                yield ()
                return

    async def astreaming(
        self,
        model: str,
        messages: list[Any],
        *,
        optional_params: object = None,
        request_metadata: object = None,
        on_started: Callable[[float], None] | None = None,
    ) -> AsyncIterator[GenericStreamingChunk]:
        call = self._prepare(model, messages, optional_params, request_metadata)
        queued_at = time.monotonic()
        async with self._line.slot(call.settings):
            if on_started is not None:
                on_started(time.monotonic() - queued_at)
            deadline = asyncio.get_running_loop().time() + call.settings.timeout_seconds
            turn: _Turn | None = None
            parked = False
            try:
                async with asyncio.timeout_at(deadline):
                    turn = await self._go_on(call) or await self._open(call)
                calls: tuple[ToolCall, ...] = ()
                async with aclosing(self._read(turn, call, deadline)) as pieces:
                    async for piece in pieces:
                        if isinstance(piece, tuple):
                            calls = piece
                        else:
                            yield piece
                usage = turn.usage()
                if calls:
                    self._park(turn, call.settings.tool_wait_seconds)
                    parked = True
                    for index, tool_call in enumerate(calls):
                        yield tool_call_chunk(tool_call, index)
                else:
                    await turn.close()
                    if call.session_key is not None:
                        self._sessions[call.session_key] = _Session(
                            thread_id=turn.thread_id,
                            mark=call.mark,
                            turns=len(call.turns),
                            digest=_digest(call.turns),
                            touched=time.time(),
                        )
                yield closing_chunk(finish_reason="tool_calls" if calls else "stop", usage=usage)
            except TimeoutError:
                raise failures.timed_out(call.settings.timeout_seconds) from None
            except RpcError as exc:
                raise failures.classify({"message": exc.message, "data": exc.data}) from None
            except Closed:
                raise failures.other("The program ended before it answered.") from None
            finally:
                if turn is not None and not parked:
                    await turn.close()

    async def acompletion(self, model: str, messages: list[Any], **options: Any) -> ModelResponse:
        text: list[str] = []
        calls: list[dict[str, Any]] = []
        last: GenericStreamingChunk = {}
        async with aclosing(self.astreaming(model, messages, **options)) as chunks:
            async for last in chunks:
                text.append(last["text"])
                if call := last.get("tool_use"):
                    calls.append({key: call[key] for key in ("id", "type", "function")})
        content = "".join(text)
        message = Message(content=content or (None if calls else ""), tool_calls=calls or None)
        return ModelResponse(
            model=model,
            choices=[Choices(message=message, finish_reason=last["finish_reason"])],
            usage=Usage(**last["usage"]),
        )

    async def check_ready(self) -> None:
        """Raise AdapterError unless the program starts and is signed in."""
        try:
            async with asyncio.timeout(15):
                rpc = await self._start(self.settings())
                try:
                    account = _object(await rpc.call("account/read", {"refreshToken": False})).get("account")
                finally:
                    await rpc.close()
        except (TimeoutError, RpcError, Closed):
            raise failures.other("It did not answer the readiness check.") from None
        if not account:
            raise failures.not_signed_in()

    def sweep(self) -> None:
        """Delete saved threads, and forget continued conversations, not used within the window."""
        settings = self.settings()
        oldest = time.time() - settings.session_inactivity_window_seconds
        self._sessions = {key: saved for key, saved in self._sessions.items() if saved.touched >= oldest}
        for path in rollouts(settings):
            with contextlib.suppress(FileNotFoundError):
                if path.stat().st_mtime < oldest:
                    path.unlink()

    async def sweep_forever(self, interval_seconds: float = 300.0) -> None:
        while True:
            await asyncio.sleep(interval_seconds)
            try:
                self.sweep()
            except OSError:
                logger.exception("codex session sweep failed; will retry next interval")

    async def aclose(self) -> None:
        """Close every turn still waiting for tool results (server shutdown)."""
        turns = {id(turn): turn for turn in self._open_turns.values()}.values()
        self._open_turns.clear()
        await asyncio.gather(*(turn.close() for turn in turns), *self._closing, return_exceptions=True)
