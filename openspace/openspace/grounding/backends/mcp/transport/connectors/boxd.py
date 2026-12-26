"""MCP stdio over the authenticated boxd exec stream."""

from __future__ import annotations

import asyncio
from datetime import timedelta
from typing import Any

import anyio
from mcp import ClientSession
from mcp.shared.message import SessionMessage
from mcp.types import JSONRPCMessage

from openspace.grounding.core.security.boxd_sandbox import BoxdSandbox
from openspace.utils.logging import Logger
from .base import MCPBaseConnector

logger = Logger.get_logger(__name__)


async def _read_messages(stream, incoming) -> None:
    # An exec chunk can contain multiple lines or split a UTF-8 sequence.
    buffer = bytearray()
    async with incoming:
        async for chunk in stream.iter_chunks():
            if chunk.is_stderr:
                continue
            buffer.extend(chunk.data)
            while (end := buffer.find(b"\n")) >= 0:
                line = bytes(buffer[:end])
                del buffer[:end + 1]
                if not line.strip():
                    continue
                try:
                    message = JSONRPCMessage.model_validate_json(line)
                except ValueError:
                    await incoming.send(ValueError("Invalid JSON-RPC message from boxd MCP server"))
                    continue
                await incoming.send(SessionMessage(message))


async def _write_messages(stream, outgoing) -> None:
    async with outgoing:
        async for item in outgoing:
            line = item.message.model_dump_json(by_alias=True, exclude_none=True)
            await stream.write(line + "\n")


class BoxdStdioConnector(MCPBaseConnector):
    """Run one MCP session for the lifetime of the authenticated exec stream."""

    def __init__(
        self, sandbox: BoxdSandbox, command: str, args: list[str], env: dict[str, str] | None,
        timeout: float, read_timeout: float, **kwargs: Any,
    ):
        self.sandbox = sandbox
        self._argv = [command, *(args or [])]
        self._env = env
        self._timeout = timeout
        self._read_timeout = timedelta(seconds=read_timeout)
        self._worker: asyncio.Task | None = None
        self._stop: asyncio.Future | None = None
        self._connect_lock = asyncio.Lock()
        super().__init__(None, **kwargs)

    @property
    def public_identifier(self) -> dict[str, str]:
        return {"type": "sandbox", "provider": "boxd", "command": self._argv[0]}

    async def _serve(self, ready: asyncio.Future, stop: asyncio.Future) -> None:
        # The same task must enter and exit the ClientSession's AnyIO scope,
        # even when tool discovery and shutdown happen on different tasks.
        try:
            await self.sandbox.start()
            async with self.sandbox.stream_stdio(self._argv, self._env) as stream:
                incoming, reader = anyio.create_memory_object_stream[SessionMessage | Exception](0)
                writer, outgoing = anyio.create_memory_object_stream[SessionMessage](0)
                async with asyncio.TaskGroup() as tasks:
                    rx = tasks.create_task(_read_messages(stream, incoming))
                    tx = tasks.create_task(_write_messages(stream, outgoing))
                    try:
                        async with ClientSession(reader, writer, read_timeout_seconds=self._read_timeout) as session:
                            if not ready.done():
                                ready.set_result(session)
                            # A server may exit without a disconnect request.
                            await asyncio.wait((rx, tx, stop), return_when=asyncio.FIRST_COMPLETED)
                    finally:
                        rx.cancel()
                        tx.cancel()
        except Exception as exc:
            if not ready.done():
                ready.set_exception(exc)
            else:
                logger.warning("boxd MCP stream stopped (%s)", type(exc).__name__)
        finally:
            await self.sandbox.stop()
            self._connected = False
            if not ready.done():
                ready.cancel()

    async def connect(self) -> None:
        async with self._connect_lock:
            if not self.is_connected:
                await self._connect()

    async def _connect(self) -> None:
        loop = asyncio.get_running_loop()
        ready = loop.create_future()
        self._stop = loop.create_future()
        self._worker = asyncio.create_task(self._serve(ready, self._stop))
        try:
            async with asyncio.timeout(self._timeout):
                session = await ready
                # Automatic reconnection creates a new server process. It
                # needs its own MCP handshake before the next tool call.
                if self.client_session is not None:
                    await session.initialize()
            if self._worker.done():
                raise ConnectionError("boxd MCP server exited during startup")
            self.client_session = session
            self._connected = True
        except BaseException:
            if ready.cancelled():
                self._worker.cancel()
            elif not self._stop.done():
                self._stop.set_result(None)
            await asyncio.gather(self._worker, return_exceptions=True)
            raise

    async def disconnect(self) -> None:
        if self._stop is not None and not self._stop.done():
            self._stop.set_result(None)
        if self._worker is not None:
            await asyncio.shield(self._worker)
        self.client_session = None
        await super()._before_disconnect()

    async def initialize(self) -> dict[str, Any]:
        async with asyncio.timeout(self._timeout):
            return await super().initialize()
