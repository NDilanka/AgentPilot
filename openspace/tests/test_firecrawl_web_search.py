"""Unit tests for the opt-in Firecrawl web search provider."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Any

import pytest

from openspace.config.grounding import WebSearchConfig
from openspace.grounding.backends.web.session import (
    _build_search_provider,
    _build_search_providers,
)
from openspace.tools import web_search_tool
from openspace.tools.web_search_tool import (
    DEFAULT_FIRECRAWL_SEARCH_URL,
    FIRECRAWL_SNIPPET_MAX_CHARS,
    FirecrawlSearchProvider,
    SearchResult,
    WebSearchProviderError,
    WebSearchTool,
    _provider_from_name,
    get_default_provider_names,
    run_web_search,
)


def test_default_provider_order_unchanged_with_only_firecrawl_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in (
        "OPENSPACE_WEB_SEARCH_PROVIDER",
        "ANTHROPIC_API_KEY",
        "TAVILY_API_KEY",
        "BRAVE_SEARCH_API_KEY",
        "SERPAPI_API_KEY",
        "FIRECRAWL_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-test-key")
    assert get_default_provider_names() == ("duckduckgo",)


def test_explicit_provider_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENSPACE_WEB_SEARCH_PROVIDER", "firecrawl,duckduckgo")
    assert get_default_provider_names() == ("firecrawl", "duckduckgo")

    provider = _provider_from_name("firecrawl", max_results=5)
    assert isinstance(provider, FirecrawlSearchProvider)
    assert provider.max_results == 5


def test_web_session_builds_firecrawl_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-session-key")
    cfg = WebSearchConfig(provider_order=["firecrawl"], max_searches_per_call=6)

    providers = _build_search_providers(cfg)
    assert len(providers) == 1
    assert isinstance(providers[0], FirecrawlSearchProvider)
    assert providers[0].max_results == 6
    assert providers[0].api_key == "fc-session-key"

    direct = _build_search_provider("firecrawl", cfg, max_results=4)
    assert isinstance(direct, FirecrawlSearchProvider)
    assert direct.max_results == 4


def test_missing_api_key_raises_provider_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    provider = FirecrawlSearchProvider()

    with pytest.raises(WebSearchProviderError, match="FIRECRAWL_API_KEY is not set"):
        asyncio.run(provider.search(query="agentpilot"))


def test_firecrawl_search_sends_v2_payload_and_parses_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    async def fake_post_json(
        url: str,
        payload: Mapping[str, Any],
        *,
        headers: Mapping[str, str] | None = None,
        abort_event: asyncio.Event | None = None,
        allow_redirects: bool = True,
        redact: str | None = None,
    ) -> dict[str, Any]:
        assert not allow_redirects
        assert headers and headers["Authorization"] == f"Bearer {redact}"
        captured["url"] = url
        captured["payload"] = dict(payload)
        captured["headers"] = dict(headers or {})
        return {
            "success": True,
            "data": {
                "web": [
                    {
                        "title": "Firecrawl Docs",
                        "url": "https://docs.firecrawl.dev/features/search",
                        "description": "Search the web and return structured results.",
                    },
                    {
                        "title": "Blocked Result",
                        "url": "https://blocked.example.com/page",
                        "description": "Should be filtered out locally.",
                    },
                    {
                        "title": "",
                        "url": "https://docs.firecrawl.dev/fallback-snippet",
                        "markdown": "A" * (FIRECRAWL_SNIPPET_MAX_CHARS + 50),
                    },
                    {
                        "title": "Missing URL",
                        "url": "",
                        "description": "Skipped because url is empty.",
                    },
                ]
            },
        }

    monkeypatch.setattr(web_search_tool, "_post_json", fake_post_json)
    provider = FirecrawlSearchProvider(api_key="fc-test-123", max_results=5)

    response = asyncio.run(
        provider.search(
            query="firecrawl search api",
            allowed_domains=["*.firecrawl.dev"],
        )
    )

    assert captured["url"] == DEFAULT_FIRECRAWL_SEARCH_URL
    assert captured["headers"] == {
        "Authorization": "Bearer fc-test-123",
        "Content-Type": "application/json",
    }
    assert captured["payload"] == {
        "query": "firecrawl search api",
        "limit": 5,
        "sources": ["web"],
        "includeDomains": ["firecrawl.dev"],
    }

    assert response.provider == "firecrawl"
    assert len(response.results) == 1
    result_block = response.results[0]
    assert isinstance(result_block, SearchResult)
    assert result_block.tool_use_id == "web_search_firecrawl"
    assert len(result_block.content) == 2

    first, second = result_block.content
    assert first.title == "Firecrawl Docs"
    assert first.url == "https://docs.firecrawl.dev/features/search"
    assert first.snippet == "Search the web and return structured results."

    assert second.title == "https://docs.firecrawl.dev/fallback-snippet"
    assert second.snippet is not None
    assert len(second.snippet) == FIRECRAWL_SNIPPET_MAX_CHARS
    assert second.snippet.endswith("…")


def test_firecrawl_search_forwards_blocked_domains_and_custom_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    async def fake_post_json(
        url: str,
        payload: Mapping[str, Any],
        *,
        headers: Mapping[str, str] | None = None,
        abort_event: asyncio.Event | None = None,
        allow_redirects: bool = True,
        redact: str | None = None,
    ) -> dict[str, Any]:
        assert not allow_redirects
        assert headers and headers["Authorization"] == f"Bearer {redact}"
        captured["url"] = url
        captured["payload"] = dict(payload)
        return {
            "success": True,
            "data": {
                "web": [
                    {
                        "title": "Keep Me",
                        "url": "https://example.org/ok",
                        "description": "Kept result",
                    },
                    {
                        "title": "Drop Me",
                        "url": "https://sub.spam.example/bad",
                        "description": "Dropped result",
                    },
                ]
            },
        }

    monkeypatch.setenv("OPENSPACE_FIRECRAWL_SEARCH_URL", "https://selfhosted.local/v2/search")
    monkeypatch.setattr(web_search_tool, "_post_json", fake_post_json)

    provider = FirecrawlSearchProvider(api_key="fc-selfhosted", max_results=3)
    response = asyncio.run(
        provider.search(query="python", blocked_domains=["spam.example"])
    )

    assert captured["url"] == "https://selfhosted.local/v2/search"
    assert captured["payload"]["excludeDomains"] == ["spam.example"]
    result_block = response.results[0]
    assert isinstance(result_block, SearchResult)
    assert [hit.url for hit in result_block.content] == ["https://example.org/ok"]


def test_firecrawl_search_handles_api_error_and_malformed_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def error_post_json(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {"success": False, "error": "Invalid API key"}

    monkeypatch.setattr(web_search_tool, "_post_json", error_post_json)
    provider = FirecrawlSearchProvider(api_key="fc-bad")
    with pytest.raises(
        WebSearchProviderError, match="Firecrawl search failed: Invalid API key"
    ):
        asyncio.run(provider.search(query="test"))

    async def invalid_post_json(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {"success": True, "data": {"news": []}}

    monkeypatch.setattr(web_search_tool, "_post_json", invalid_post_json)
    with pytest.raises(
        WebSearchProviderError, match="Invalid Firecrawl search response"
    ):
        asyncio.run(provider.search(query="test"))


def test_run_web_search_and_tool_end_to_end(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_post_json(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {
            "success": True,
            "data": {
                "web": [
                    {
                        "title": "Result One",
                        "url": "https://example.com/one",
                        "description": "First hit",
                    }
                ]
            },
        }

    monkeypatch.setattr(web_search_tool, "_post_json", fake_post_json)
    provider = FirecrawlSearchProvider(api_key="fc-e2e", max_results=3)

    output = asyncio.run(run_web_search("example query", providers=[provider]))
    assert output.provider == "firecrawl"

    tool = WebSearchTool(providers=[provider])
    tool_result = asyncio.run(tool._arun(query="example query"))
    assert tool_result.status.value == "success"
    assert "https://example.com/one" in tool_result.content
    assert tool_result.metadata["provider"] == "firecrawl"
