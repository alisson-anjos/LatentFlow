"""The assistant's web search engines, with every HTTP call answered by a mock transport."""

import asyncio
import json

import httpx
import pytest

from latentflow.assistant import settings as assistant_settings
from latentflow.assistant.tools.research import _web_search


def _mock(monkeypatch, payload: dict, status: int = 200) -> list[httpx.Request]:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(status, json=payload)

    real = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", factory)
    return seen


def test_keenable_is_an_opt_in_engine_that_reads_snippets(monkeypatch) -> None:
    seen = _mock(monkeypatch, {"results": [{"title": "T", "url": "https://example.org", "snippet": "S"}]})
    search = _web_search({"search_engine": "keenable", "search_key": "kn-test"})
    assert asyncio.run(search("latent diffusion")) == [{"title": "T", "url": "https://example.org", "text": "S"}]
    request = seen[0]
    assert str(request.url) == "https://api.keenable.ai/v1/search"
    assert request.headers["X-API-Key"] == "kn-test"
    assert json.loads(request.content) == {"query": "latent diffusion", "max_results": 8}


def test_keenable_http_error_is_reported(monkeypatch) -> None:
    _mock(monkeypatch, {"error": "nope"}, status=401)
    search = _web_search({"search_engine": "keenable", "search_key": "bad"})
    with pytest.raises(RuntimeError, match="Keenable answered HTTP 401"):
        asyncio.run(search("q"))


def test_tavily_stays_the_engine_for_its_own_setting(monkeypatch) -> None:
    seen = _mock(monkeypatch, {"results": [{"title": "T", "url": "https://example.org", "content": "C"}]})
    search = _web_search({"search_engine": "tavily", "search_key": "tv-test"})
    assert asyncio.run(search("q")) == [{"title": "T", "url": "https://example.org", "text": "C"}]
    assert seen[0].url.host == "api.tavily.com"


def test_settings_accept_keenable_and_default_stays_none(monkeypatch, tmp_path) -> None:
    assert "keenable" in assistant_settings.SEARCH_ENGINES
    assert assistant_settings._DEFAULTS["search_engine"] == "none"
