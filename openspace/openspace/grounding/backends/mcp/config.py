"""
Configuration loader for MCP session.

This module provides functionality to load MCP configuration from JSON files.
"""

from typing import Any, Optional

from openspace.grounding.core.types import SandboxOptions
from openspace.grounding.core.security import BoxdSandbox, E2BSandbox
from openspace.config.utils import get_config_value
from .transport.connectors import (
    MCPBaseConnector,
    HttpConnector,
    SandboxConnector,
    StdioConnector,
    WebSocketConnector,
)
from .transport.connectors.utils import is_stdio_server
from .installer import MCPInstallerManager

SANDBOX_PROVIDERS = ("e2b", "boxd")


async def create_connector_from_config(
    server_config: dict[str, Any],
    server_name: str = "unknown",
    sandbox: bool = False,
    sandbox_options: SandboxOptions | dict[str, Any] | None = None,
    timeout: float = 30.0,
    sse_read_timeout: float = 300.0,
    installer: Optional[MCPInstallerManager] = None,
    check_dependencies: bool = True,
    tool_call_max_retries: int = 3,
    tool_call_retry_delay: float = 1.0,
) -> MCPBaseConnector:
    """Create a connector based on server configuration.
    
    Args:
        server_config: The server configuration section
        server_name: Name of the MCP server (for display purposes)
        sandbox: Whether to use sandboxed execution mode for running MCP servers.
        sandbox_options: Optional sandbox configuration options.
        timeout: Timeout for operations in seconds (default: 30.0)
        sse_read_timeout: SSE read timeout in seconds (default: 300.0)
        installer: Optional installer manager for dependency installation
        check_dependencies: Whether to check and install dependencies (default: True)
        tool_call_max_retries: Maximum number of retries for tool calls (default: 3)
        tool_call_retry_delay: Initial delay between retries in seconds (default: 1.0)

    Returns:
        A configured connector instance
        
    Raises:
        RuntimeError: If dependencies are not installed and user declines installation
    """
    
    # Get original command and args from config
    original_command = get_config_value(server_config, "command")
    original_args = get_config_value(server_config, "args", [])

    # Check and install dependencies if needed (only for local stdio servers;
    # a sandboxed server fetches its packages inside the sandbox)
    if is_stdio_server(server_config) and check_dependencies and not sandbox:
        # Use provided installer or get global instance
        if installer is None:
            from .installer import get_global_installer
            installer = get_global_installer()

        # Ensure dependencies are installed (using original command/args)
        await installer.ensure_dependencies(server_name, original_command, original_args)

    # Stdio connector (command-based)
    if is_stdio_server(server_config) and not sandbox:
        return StdioConnector(
            command=get_config_value(server_config, "command"),
            args=get_config_value(server_config, "args"),
            env=get_config_value(server_config, "env", None),
        )

    # Sandboxed connector
    elif is_stdio_server(server_config) and sandbox:
        _sandbox_options = (
            sandbox_options.model_dump(exclude_none=True)
            if isinstance(sandbox_options, SandboxOptions)
            else dict(sandbox_options or {})
        )
        provider = _sandbox_options.get("provider") or "e2b"
        if provider not in SANDBOX_PROVIDERS:
            raise ValueError(
                f"Unknown sandbox provider '{provider}'. "
                f"Supported providers: {', '.join(SANDBOX_PROVIDERS)}"
            )

        if provider == "boxd":
            from .transport.connectors.boxd import BoxdStdioConnector

            _sandbox_options.setdefault("timeout", timeout)
            return BoxdStdioConnector(
                sandbox=BoxdSandbox(_sandbox_options),
                command=original_command,
                args=original_args,
                env=get_config_value(server_config, "env", None),
                timeout=_sandbox_options["timeout"],
                read_timeout=_sandbox_options.get("sse_read_timeout", sse_read_timeout),
                tool_call_max_retries=tool_call_max_retries,
                tool_call_retry_delay=tool_call_retry_delay,
            )

        # E2B keeps its existing supergateway transport.
        sandbox_instance = E2BSandbox(_sandbox_options)

        # Extract timeout values from sandbox_options or use defaults
        connector_timeout = _sandbox_options.get("timeout", timeout)
        connector_sse_timeout = _sandbox_options.get("sse_read_timeout", sse_read_timeout)
        
        # Create and return sandbox connector
        return SandboxConnector(
            sandbox=sandbox_instance,
            command=get_config_value(server_config, "command"),
            args=get_config_value(server_config, "args"),
            env=get_config_value(server_config, "env", None),
            supergateway_command=_sandbox_options.get("supergateway_command", "npx -y supergateway"),
            port=_sandbox_options.get("port", 3000),
            timeout=connector_timeout,
            sse_read_timeout=connector_sse_timeout,
        )

    # HTTP connector
    elif "url" in server_config:
        return HttpConnector(
            base_url=get_config_value(server_config, "url"),
            headers=get_config_value(server_config, "headers", None),
            auth_token=get_config_value(server_config, "auth_token", None),
            timeout=timeout,
            sse_read_timeout=sse_read_timeout,
            tool_call_max_retries=tool_call_max_retries,
            tool_call_retry_delay=tool_call_retry_delay,
        )

    # WebSocket connector
    elif "ws_url" in server_config:
        return WebSocketConnector(
            url=get_config_value(server_config, "ws_url"),
            headers=get_config_value(server_config, "headers", None),
            auth_token=get_config_value(server_config, "auth_token", None),
        )

    raise ValueError("Cannot determine connector type from config")