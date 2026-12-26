"""A small JSON-RPC client for `codex app-server`: one JSON object per line on the program's stdin and stdout.

Requests are matched to their responses by id. Notifications and the requests Codex sends to us go into one queue,
read in order (`next`); a request is answered with `respond` or refused with `refuse`. `close()` ends the program's
whole process group.
"""

import asyncio
import json
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

NOT_ALLOWED = -32601
CLIENT_INFO = {"name": "claude_subscription_adapter", "title": "Claude Subscription Adapter", "version": "1"}


class Pipe(Protocol):
    """What the client needs from the started program."""

    async def write(self, data: bytes) -> None: ...

    async def read_line(self) -> bytes:
        """The next line of its stdout; b"" when it ended."""
        ...

    def kill(self) -> None:
        """End its whole process group."""
        ...

    async def wait(self) -> int: ...


class Starter(Protocol):
    async def __call__(self, *, executable: str, args: Sequence[str], env: Mapping[str, str], cwd: str) -> Pipe: ...


class RpcError(Exception):
    """Codex answered one of our requests with an error."""

    def __init__(self, method: str, error: Mapping[str, Any]) -> None:
        self.method = method
        self.code = error.get("code")
        self.message = str(error.get("message") or "")
        self.data = error.get("data")
        super().__init__(f"{method}: {self.code} {self.message}")


class Closed(Exception):
    """The program ended (or was closed) before it answered."""


class Rpc:
    def __init__(self, pipe: Pipe) -> None:
        self._pipe = pipe
        self._ids = 0
        self._waiting: dict[int, tuple[str, asyncio.Future[Any]]] = {}
        self._queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self._lock = asyncio.Lock()
        self.closed = False
        self._reader = asyncio.create_task(self._read())

    async def _read(self) -> None:
        try:
            while line := await self._pipe.read_line():
                try:
                    message = json.loads(line)
                except ValueError:
                    continue  # a line that is not JSON (a log line) is skipped
                if not isinstance(message, dict):
                    continue
                if "method" not in message and "id" in message:
                    waiting = self._waiting.pop(message["id"], None) if isinstance(message["id"], int) else None
                    if waiting is not None and not waiting[1].done():
                        method, future = waiting
                        if isinstance(message.get("error"), dict):
                            future.set_exception(RpcError(method, message["error"]))
                        else:
                            future.set_result(message.get("result"))
                else:
                    self._queue.put_nowait(message)
        finally:
            for method, future in self._waiting.values():
                if not future.done():
                    future.set_exception(Closed(method))
            self._waiting.clear()
            self._queue.put_nowait(None)

    async def _send(self, payload: Mapping[str, Any]) -> None:
        if self.closed:
            raise Closed("closed")
        async with self._lock:
            try:
                await self._pipe.write(json.dumps(payload, ensure_ascii=False).encode("utf-8") + b"\n")
            except (OSError, RuntimeError) as exc:  # a broken pipe: the program ended
                raise Closed(type(exc).__name__) from None

    async def call(self, method: str, params: Mapping[str, Any]) -> Any:
        """Send a request and wait for its result. Raises RpcError or Closed."""
        self._ids += 1
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self._waiting[self._ids] = (method, future)
        if self._reader.done():
            self._waiting.pop(self._ids, None)
            raise Closed(method)
        await self._send({"id": self._ids, "method": method, "params": dict(params)})
        return await future

    async def notify(self, method: str, params: Mapping[str, Any] | None = None) -> None:
        await self._send({"method": method, **({"params": dict(params)} if params is not None else {})})

    async def respond(self, request_id: Any, result: Mapping[str, Any]) -> None:
        await self._send({"id": request_id, "result": dict(result)})

    async def refuse(self, request_id: Any, message: str = "not allowed") -> None:
        await self._send({"id": request_id, "error": {"code": NOT_ALLOWED, "message": message}})

    async def next(self) -> dict[str, Any] | None:
        """The next notification or request from Codex, in order; None once the program ended."""
        message = await self._queue.get()
        if message is None:
            self._queue.put_nowait(None)  # every later read sees the end too
        return message

    def next_queued(self) -> dict[str, Any] | None:
        """The next one already received, without waiting; None when none is queued (or the program ended)."""
        try:
            message = self._queue.get_nowait()
        except asyncio.QueueEmpty:
            return None
        if message is None:
            self._queue.put_nowait(None)
        return message

    async def initialize(self) -> Any:
        result = await self.call("initialize", {"clientInfo": CLIENT_INFO, "capabilities": {"experimentalApi": True}})
        await self.notify("initialized")
        return result

    async def close(self) -> None:
        """End the program's whole process group. Safe to call more than once."""
        if self.closed:
            return
        self.closed = True
        try:
            self._pipe.kill()
        finally:
            self._reader.cancel()
            await asyncio.gather(self._reader, return_exceptions=True)
            await self._pipe.wait()


async def open_rpc(starter: Starter, *, program: str, args: Sequence[str], env: Mapping[str, str], cwd: str) -> Rpc:
    """Start the program and shake hands. Raises OSError when it cannot be started, RpcError or Closed when it does not
    answer the handshake (the program is closed then)."""
    pipe = await starter(executable=program, args=args, env=env, cwd=cwd)
    rpc = Rpc(pipe)
    try:
        await rpc.initialize()
    except BaseException:
        await rpc.close()
        raise
    return rpc
