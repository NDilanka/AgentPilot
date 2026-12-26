"""Isolated boxd machines for MCP stdio servers."""

from __future__ import annotations

import asyncio
import os
import re
import uuid
from collections.abc import Mapping, Sequence
from typing import Any

from openspace.utils.logging import Logger
from ..types import SandboxOptions
from .sandbox import BaseSandbox

logger = Logger.get_logger(__name__)
DEFAULT_DELETE_AFTER = 3600
_ENV_NAME = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*")


def _checked_env(env: Mapping[str, str] | None) -> dict[str, str]:
    # The SDK quotes values but interpolates names into shell assignments.
    result = dict(env or {})
    if any(not isinstance(k, str) or not _ENV_NAME.fullmatch(k) for k in result):
        raise ValueError("Invalid boxd environment variable name")
    if any(not isinstance(v, str) or "\0" in v for v in result.values()):
        raise ValueError("Invalid boxd environment variable value")
    return result


class BoxdSandbox(BaseSandbox):
    """One isolated machine per MCP server, deleted on disconnect or expiry."""

    def __init__(self, options: SandboxOptions | dict[str, Any]):
        super().__init__(options)
        try:
            from boxd import AsyncBoxd, NotFoundError
        except ImportError as exc:
            raise ImportError('Install boxd support with pip install "openspace[boxd]"') from exc

        config = options.model_dump(exclude_none=True) if isinstance(options, SandboxOptions) else options
        self._client_cls = AsyncBoxd
        self._not_found = NotFoundError
        self._key = config.get("api_key") or os.getenv("BOXD_API_KEY")
        if not self._key or not self._key.strip():
            raise ValueError("Set BOXD_API_KEY before enabling the boxd sandbox")
        self.region = config.get("region") or os.getenv("BOXD_REGION") or None
        self.name_prefix = config.get("name_prefix", "openspace-")
        self.timeout = config.get("timeout", 30)
        lifetime = config.get("delete_after", DEFAULT_DELETE_AFTER)
        if type(lifetime) is not int or lifetime <= 0:
            raise ValueError("boxd delete_after must be a positive number of seconds")
        self._create_options = {
            "org": config.get("org") or os.getenv("BOXD_ORG") or None,
            "region": self.region,
            "vcpu": config.get("vcpu"),
            "memory": config.get("memory"),
            "from_snapshot": config.get("from_snapshot"),
            "labels": config.get("labels") or None,
            "auto_suspend_timeout": config.get("auto_suspend_timeout"),
            "delete_after": lifetime,
            "isolated": True,
            "ssh": False,
        }
        self._client = None
        self._machine = None
        self._lock = asyncio.Lock()

    @property
    def machine(self) -> Any:
        return self._machine

    def get_connector(self) -> Any:
        return self._client if self._active else None

    async def start(self) -> bool:
        """Provision once. A cancelled create may still finish at the service."""
        async with self._lock:
            if self._active:
                return True
            name = f"{self.name_prefix}{uuid.uuid4().hex[:16]}"
            self._client = self._client_cls(api_key=self._key, region=self.region)
            try:
                self._machine = await self._client.machines.create(name, **self._create_options)
                await self._client.machines.wait_until_ready(self._machine.id, timeout=self.timeout)
                self._active = True
                return True
            except BaseException:
                # If the create reply was lost, look up only this unique name.
                await self._cleanup(name)
                raise

    async def _release(self, name: str | None) -> None:
        client, machine = self._client, self._machine
        self._active = False
        self._client = self._machine = None
        if client is None:
            return
        try:
            async with asyncio.timeout(12):
                if machine is None and name:
                    found = await client.machines.get(name)
                    if found.name == name:
                        machine = found
                if machine is not None:
                    await client.machines.delete(machine.id)
        except self._not_found:
            pass  # Already deleted, possibly by the expiry timer.
        except Exception as exc:
            logger.warning(
                "Could not confirm deletion of boxd machine %s (%s). Auto-deletion remains enabled.",
                machine.id if machine is not None else name,
                type(exc).__name__,
            )
        finally:
            try:
                await client.close()
            except Exception as exc:
                logger.warning("Could not close boxd client (%s)", type(exc).__name__)

    async def _cleanup(self, name: str | None = None) -> None:
        # Keep shutdown and the RPC for deletion alive if the caller times out.
        cleanup = asyncio.create_task(self._release(name))
        try:
            await asyncio.shield(cleanup)
        except asyncio.CancelledError:
            await cleanup
            raise

    async def stop(self) -> None:
        async with self._lock:
            if self._client is not None:
                await self._cleanup()

    def stream_stdio(self, argv: Sequence[str], env: Mapping[str, str] | None = None) -> Any:
        """Open an authenticated, bidirectional SDK exec stream without an HTTP gateway."""
        if not self._active:
            raise RuntimeError("boxd sandbox is not active")
        return self._client.machines.stream_exec(
            self._machine.id, command=list(argv), env=_checked_env(env), tty=False,
        )

    async def execute_safe(self, command: str, **kwargs: Any) -> Any:
        """Run a foreground command. As for E2B, the timeout is in milliseconds."""
        if not self._active:
            raise RuntimeError("boxd sandbox is not active")
        if kwargs.get("background"):
            raise ValueError("Use stream_stdio for a long-running boxd command")
        timeout = kwargs.get("timeout", self.timeout * 1000)
        result = await self._client.machines.exec(
            self._machine.id, command, env=_checked_env(kwargs.get("envs")),
            timeout=timeout / 1000 if timeout else None,
        )
        for key, text in (("on_stdout", result.stdout), ("on_stderr", result.stderr)):
            callback = kwargs.get(key)
            if callback and text:
                callback(text)
        return result
