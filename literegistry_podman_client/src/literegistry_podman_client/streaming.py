"""Session-scoped command IDs and buffered execution over native Podman commands."""

import asyncio
import time
from contextlib import AbstractAsyncContextManager
from typing import cast
from dataclasses import dataclass, field

from .client import PodmanClient, PodmanCommand, PodmanGatewayError, PodmanSession


@dataclass
class _Handle:
    command: PodmanCommand
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    final: dict | None = None


class StreamingPodmanSession(PodmanSession):
    """A regular session with tracked commands, shared output cursors and a drain barrier."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._handles: dict[str, _Handle] = {}
        self._pending: set[asyncio.Task] = set()
        self._closing = False
        self.events: list[dict] = []
        self._created_at = time.monotonic()

    async def _track(self, operation, *args):
        if self._closing or self.closed:
            raise PodmanGatewayError("cannot execute on a closing Podman session")
        task = asyncio.create_task(operation(*args))
        self._pending.add(task)
        try:
            return await asyncio.shield(task)
        finally:
            if task.done():
                self._pending.discard(task)

    async def start_tracked(self, command: str, *, owner: str | None = None, **options) -> str:
        """Start a command and return an ID readable by any caller in this session."""
        return await self._track(self._start_tracked, command, owner, options)

    async def _start_tracked(self, command, owner, options):
        job = await self.start_command(command, **options)
        self._handles.setdefault(job.command_id, _Handle(job))
        self.events.append(dict(event="command_started", agent=owner, command_id=job.command_id,
                                elapsed_seconds=time.monotonic() - self._created_at))
        return job.command_id

    async def read_command(self, command_id: str, *, wait_ms: int = 0, owner: str | None = None) -> dict:
        """Consume the next stdout/stderr batch. Completed reads retain the exit status."""
        if type(wait_ms) is not int or not 0 <= wait_ms <= 30000:
            raise ValueError("wait_ms must be an integer between 0 and 30000")
        if command_id not in self._handles:
            raise KeyError(command_id)
        return await self._track(self._read, command_id, wait_ms, owner)

    async def _read(self, command_id, wait_ms, owner):
        handle = self._handles[command_id]
        async with handle.lock:
            if handle.final is None:
                out = await handle.command.read(wait_ms=wait_ms)
                if out["done"] and not out["has_more"]:
                    handle.final = dict(out, stdout="", stderr="")
            else:
                out = handle.final
        self.events.append(dict(event="output_read", agent=owner, command_id=command_id,
                                running=out["running"], done=out["done"], stdout_chars=len(out["stdout"]),
                                stderr_chars=len(out["stderr"]), elapsed_seconds=time.monotonic()-self._created_at))
        return dict(out, command_id=command_id)

    async def run_command(self, command: str, *, owner: str | None = None,
                          max_output_chars: int = 1048576, **options) -> dict:
        """Wait for a native command and collect bounded stdout and stderr."""
        if type(max_output_chars) is not int or max_output_chars < 0:
            raise ValueError("max_output_chars must be a nonnegative integer")
        return await self._track(self._run, command, owner, max_output_chars, options)

    async def _run(self, command, owner, limit, options):
        accepted = time.time()
        job = await self.start_command(command, **options)
        event = dict(agent=owner, command_id=job.command_id, accepted_at=accepted, launched_at=time.time())
        self.events.append(event)
        output = {"stdout": [], "stderr": []}
        dropped = 0
        async for batch in job.output():
            for chunk in batch["chunks"]:
                data = chunk["data"]
                keep = min(limit, len(data))
                output[chunk["stream"]].append(data[:keep])
                limit -= keep
                dropped += len(data) - keep
        status = await job.wait()
        event.update(finished_at=time.time(), exit_code=status.get("exit_code"))
        return dict(status, stdout="".join(output["stdout"]), stderr="".join(output["stderr"]),
                    output_truncated=bool(dropped), dropped_output_chars=dropped)

    async def drain(self):
        """Finish accepted operations and discard any unread output."""
        pending = tuple(self._pending)
        results = await asyncio.gather(*pending, return_exceptions=True)
        self._pending.difference_update(pending)
        for result in results:
            if isinstance(result, BaseException):
                raise result
        for handle in list(self._handles.values()):
            async with handle.lock:
                status = await handle.command.wait()
                handle.final = dict(status, stdout="", stderr="", done=True, running=False, has_more=False)

    async def close(self):
        self._closing = True
        try:
            if not self.closed:
                await self.drain()
        finally:
            result = await super().close()
        return result


class StreamingPodmanClient(PodmanClient):
    """PodmanClient whose handshake() and session() produce streaming sessions."""

    @staticmethod
    def _session_type() -> type[StreamingPodmanSession]:
        return StreamingPodmanSession


    async def handshake(self, *, image: str | None = None,
                        client_id: str | None = None) -> StreamingPodmanSession:
        return cast(StreamingPodmanSession, await super().handshake(image=image, client_id=client_id))

    def session(self, *, image: str | None = None,
                client_id: str | None = None) -> AbstractAsyncContextManager[StreamingPodmanSession]:
        return cast(AbstractAsyncContextManager[StreamingPodmanSession],
                    super().session(image=image, client_id=client_id))
