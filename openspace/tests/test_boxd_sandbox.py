"""Offline checks for the optional boxd MCP sandbox and provider lifecycle."""

import asyncio
import json
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from mcp.shared.exceptions import McpError

from openspace.config.grounding import MCPConfig
from openspace.grounding.backends.mcp import config
from openspace.grounding.backends.mcp.client import MCPClient
from openspace.grounding.backends.mcp.provider import MCPProvider
from openspace.grounding.backends.mcp.transport.connectors.boxd import BoxdStdioConnector
from openspace.grounding.core.grounding_client import GroundingClient
from openspace.grounding.core.provider import ProviderRegistry
from openspace.grounding.core.security import BoxdSandbox
from openspace.grounding.core.types import SandboxOptions

SERVER = {"command": "demo", "args": ["item with spaces", "quotes ' and ;"], "env": {"HELLO": "a b"}}
OPTIONS = {"provider": "boxd", "timeout": 2}


class MissingMachine(Exception):
    pass


class EchoStream:
    """Small JSON-RPC peer that splits UTF-8 messages across arbitrary chunks."""

    def __init__(self):
        self.chunks = asyncio.Queue()
        self.closed = False
        self.requested = asyncio.Event()
        self.methods = []
        self.hang = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        self.closed = True

    async def write(self, line):
        msg = json.loads(line)
        self.methods.append(msg["method"])
        self.requested.set()
        if self.hang or "id" not in msg:
            return
        method = msg["method"]
        if method == "initialize":
            result = {
                "protocolVersion": msg["params"]["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "example", "version": "1"},
            }
        elif method == "tools/list":
            result = {"tools": [{"name": "echo", "description": "Echo", "inputSchema": {"type": "object"}}]}
        else:
            assert method == "tools/call"
            result = {"content": [{"type": "text", "text": msg["params"]["arguments"]["text"]}]}
        payload = json.dumps(
            {"id": msg["id"], "jsonrpc": "2.0", "result": result}, ensure_ascii=False,
        ).encode()
        split = payload.find("好".encode()) + 1
        await self.chunks.put(payload[:split])
        await self.chunks.put(payload[split:] + b"\n\n")

    async def iter_chunks(self):
        yield SimpleNamespace(data=b"server diagnostics", is_stderr=True)
        while (data := await self.chunks.get()) is not None:
            yield SimpleNamespace(data=data, is_stderr=False)


@pytest.fixture
def sdk(monkeypatch):
    api = Mock()
    api.close = AsyncMock()
    machines = api.machines
    machines.create = AsyncMock(return_value=SimpleNamespace(id="m1"))
    machines.get = AsyncMock(side_effect=MissingMachine)
    machines.wait_until_ready = AsyncMock()
    machines.delete = AsyncMock()
    machines.exec = AsyncMock(return_value=SimpleNamespace(stdout="done", stderr="", exit_code=0))
    machines.stream_exec.return_value = EchoStream()
    module = SimpleNamespace(AsyncBoxd=Mock(return_value=api), NotFoundError=MissingMachine)
    monkeypatch.setitem(sys.modules, "boxd", module)
    monkeypatch.setenv("BOXD_API_KEY", "fake-credential")
    return api


def build_client(**kwargs):
    return MCPClient(
        config={"servers": {"demo": SERVER}}, sandbox=True, sandbox_options=OPTIONS,
        retry_interval=0, **kwargs,
    )


@pytest.mark.asyncio
async def test_discovery_and_cleanup_from_different_tasks(sdk):
    installer = Mock(ensure_dependencies=AsyncMock())
    provider = MCPProvider(MCPConfig(
        sandbox=True, sandbox_provider="boxd", servers={"demo": SERVER},
        sandbox_options={"region": "fra", "delete_after": 120},
    ), installer=installer)
    with patch("openspace.grounding.backends.mcp.provider.get_tool_cache"):
        tools = await asyncio.create_task(provider.list_tools(use_cache=False))
    assert [t.name for t in tools] == ["echo"]
    connector = provider.get_session("mcp-demo").connector
    assert isinstance(connector, BoxdStdioConnector)
    reply = await connector.call_tool("echo", {"text": "你好"})
    assert reply.content[0].text == "你好"
    installer.ensure_dependencies.assert_not_awaited()
    opts = sdk.machines.create.await_args.kwargs
    assert opts["isolated"] and not opts["ssh"]
    assert opts["delete_after"] == 120 and opts["region"] == "fra"
    assert not sdk.machines.proxies.mock_calls and not sdk.machines.set_bot_protection.called
    sdk.machines.stream_exec.assert_called_once_with(
        "m1", command=["demo", *SERVER["args"]], env=SERVER["env"], tty=False,
    )
    grounding = GroundingClient.__new__(GroundingClient)
    grounding._registry = ProviderRegistry()
    grounding._registry.register(provider)
    grounding._sessions = {}
    await grounding.close_all_sessions()
    await grounding.close_all_sessions()
    assert not provider.list_sessions() and not provider._client.sessions
    assert sdk.machines.stream_exec.return_value.closed
    sdk.machines.delete.assert_awaited_once_with("m1")
    sdk.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_single_machine_on_concurrent_creation(sdk):
    client = build_client()
    a, b = await asyncio.gather(client.create_session("demo"), client.create_session("demo"))
    try:
        assert a is b
        assert sdk.machines.create.await_count == 1
        assert sdk.machines.create.await_args.kwargs["delete_after"] == 3600
    finally:
        await client.close_all_sessions()
    sdk.close.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["create", "ready", "handshake"])
async def test_cancelled_startup(sdk, stage):
    started = asyncio.Event()

    async def hang(*args, **kwargs):
        started.set()
        await asyncio.Event().wait()

    if stage == "create":
        sdk.machines.create.side_effect = hang
        sdk.machines.get.side_effect = lambda name: SimpleNamespace(id="m1", name=name)
    elif stage == "ready":
        sdk.machines.wait_until_ready.side_effect = hang
    else:
        stream = sdk.machines.stream_exec.return_value
        stream.hang = True
        started = stream.requested
    client = build_client()
    task = asyncio.create_task(client.create_session("demo"))
    await asyncio.wait_for(started.wait(), 3)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 4)
    assert not client.sessions
    sdk.machines.delete.assert_awaited_once_with("m1")
    sdk.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_handshake_timeout(sdk):
    client = build_client(max_retries=1)
    client.sandbox_options = {**OPTIONS, "timeout": 0.15}
    stream = sdk.machines.stream_exec.return_value
    stream.hang = True
    with pytest.raises(TimeoutError):
        await client.create_session("demo")
    assert stream.requested.is_set() and stream.closed
    assert not client.sessions
    sdk.machines.delete.assert_awaited_once_with("m1")
    sdk.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_eof_during_handshake(sdk):
    client = build_client(max_retries=1)
    stream = sdk.machines.stream_exec.return_value
    stream.hang = True
    task = asyncio.create_task(client.create_session("demo"))
    await asyncio.wait_for(stream.requested.wait(), 3)
    await stream.chunks.put(None)
    with pytest.raises(McpError, match="Connection closed"):
        await asyncio.wait_for(task, 4)
    assert not client.sessions and stream.closed
    sdk.machines.delete.assert_awaited_once_with("m1")
    sdk.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_unexpected_eof_releases_machine(sdk):
    ended = asyncio.Event()
    sdk.close.side_effect = ended.set
    client = build_client()
    session = await client.create_session("demo")
    stream = sdk.machines.stream_exec.return_value
    await stream.chunks.put(None)
    await asyncio.wait_for(ended.wait(), 2)
    await client.close_all_sessions()
    assert stream.closed and not session.connector.is_connected
    sdk.machines.delete.assert_awaited_once_with("m1")
    sdk.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_new_process_gets_handshake_after_eof(sdk):
    first, second = EchoStream(), EchoStream()
    sdk.machines.stream_exec.side_effect = [first, second]
    client = build_client()
    session = await client.create_session("demo")
    try:
        await first.chunks.put(None)
        await asyncio.wait_for(session.connector._worker, 2)
        assert not session.connector.is_connected
        replies = await asyncio.gather(*(
            session.connector.call_tool("echo", {"text": s}) for s in ("one", "two")
        ))
        assert [r.content[0].text for r in replies] == ["one", "two"]
        assert second.methods[:2] == ["initialize", "notifications/initialized"]
        assert sdk.machines.create.await_count == 2
    finally:
        await client.close_all_sessions()
    assert sdk.machines.delete.await_count == sdk.close.await_count == 2


@pytest.mark.asyncio
async def test_failed_handshake_before_retry(sdk):
    client = build_client(max_retries=2)
    with patch.object(BoxdStdioConnector, "initialize", side_effect=RuntimeError("handshake failed")):
        with pytest.raises(RuntimeError, match="handshake failed"):
            await client.create_session("demo")
    assert sdk.machines.create.await_count == sdk.machines.delete.await_count == sdk.close.await_count == 2
    assert not client.sessions


@pytest.mark.asyncio
async def test_ready_failure_and_expired_machine(sdk):
    sdk.machines.wait_until_ready.side_effect = TimeoutError()
    sdk.machines.delete.side_effect = MissingMachine()
    box = BoxdSandbox(SandboxOptions(provider="boxd"))
    with pytest.raises(TimeoutError):
        await box.start()
    assert not box.is_active
    await box.stop()
    sdk.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_foreground_env_and_timeout(sdk):
    box = BoxdSandbox(OPTIONS)
    await box.start()
    try:
        result = await box.execute_safe("echo hello", envs={"MSG": "a b"}, timeout=1500)
        assert result.stdout == "done"
        sdk.machines.exec.assert_awaited_once_with("m1", "echo hello", env={"MSG": "a b"}, timeout=1.5)
        with pytest.raises(ValueError):
            box.stream_stdio(["echo"], {"BAD=NAME": "value"})
    finally:
        await box.stop()


@pytest.mark.asyncio
async def test_missing_sdk(monkeypatch):
    monkeypatch.setitem(sys.modules, "boxd", None)
    with pytest.raises(ImportError, match="openspace"):
        await config.create_connector_from_config(SERVER, sandbox=True, sandbox_options=OPTIONS)


def test_missing_key(sdk, monkeypatch):
    monkeypatch.delenv("BOXD_API_KEY")
    with pytest.raises(ValueError, match="BOXD_API_KEY"):
        BoxdSandbox(OPTIONS)


@pytest.mark.parametrize("invalid", [0, -1, None, False, "0"])
def test_expiry_required(sdk, invalid):
    with pytest.raises(ValueError, match="delete_after"):
        BoxdSandbox({"delete_after": invalid})


@pytest.mark.asyncio
async def test_e2b_default_and_local_dependencies():
    installer = Mock(ensure_dependencies=AsyncMock())
    with patch.object(config, "E2BSandbox") as e2b:
        remote = await config.create_connector_from_config(SERVER, sandbox=True, installer=installer)
        assert isinstance(remote, config.SandboxConnector)
        assert remote.sandbox is e2b.return_value
        installer.ensure_dependencies.assert_not_awaited()
    with pytest.raises(ValueError, match="Unknown sandbox provider"):
        await config.create_connector_from_config(SERVER, sandbox=True, sandbox_options={"provider": "bad"})
    local = await config.create_connector_from_config(SERVER, sandbox=False, installer=installer)
    assert isinstance(local, config.StdioConnector)
    installer.ensure_dependencies.assert_awaited_once()
