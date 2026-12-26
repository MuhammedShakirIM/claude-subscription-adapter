"""The real starter of `codex app-server`: a child in a session of its own, so closing it ends its process group."""

import asyncio
import os
import signal
from collections.abc import Mapping, Sequence

STDOUT_LINE_LIMIT = 64 * 1024 * 1024


class AppServer:
    def __init__(self, process: asyncio.subprocess.Process) -> None:
        self._process = process

    async def write(self, data: bytes) -> None:
        stdin = self._process.stdin
        if stdin is None:
            raise OSError("no stdin")
        stdin.write(data)
        await stdin.drain()

    async def read_line(self) -> bytes:
        stdout = self._process.stdout
        return b"" if stdout is None else await stdout.readline()

    def kill(self) -> None:
        if os.name != "posix":
            if self._process.returncode is None:
                self._process.kill()
            return
        try:
            os.killpg(self._process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass

    async def wait(self) -> int:
        return await self._process.wait()


async def start_app_server(*, executable: str, args: Sequence[str], env: Mapping[str, str], cwd: str) -> AppServer:
    process = await asyncio.create_subprocess_exec(
        executable,
        *args,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        cwd=cwd,
        env=dict(env),
        limit=STDOUT_LINE_LIMIT,
        start_new_session=os.name == "posix",
    )
    return AppServer(process)
