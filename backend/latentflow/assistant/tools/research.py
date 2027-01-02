"""Looking things up outside: papers, models, code, web pages and the web. Off unless the person enables it, since
the queries leave this machine."""

from __future__ import annotations

import asyncio
import html
import ipaddress
import re
import socket
import xml.etree.ElementTree as ET
from typing import Any
from urllib.parse import urlparse

import httpx

from latentflow.assistant.tools.base import Tool, text

_AGENT = {"User-Agent": "LatentFlow-assistant"}
_ATOM = {"a": "http://www.w3.org/2005/Atom"}


async def _get(url: str, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None) -> httpx.Response:
    async with httpx.AsyncClient(timeout=20, follow_redirects=True, headers={**_AGENT, **(headers or {})}) as client:
        response = await client.get(url, params=params)
    if response.status_code >= 400:
        raise RuntimeError(f"{urlparse(url).netloc} answered HTTP {response.status_code}.")
    return response


def parse_arxiv(feed: str) -> list[dict[str, str]]:
    papers = []
    for entry in ET.fromstring(feed).findall("a:entry", _ATOM):
        field = lambda name: " ".join((entry.findtext(f"a:{name}", "", _ATOM) or "").split())  # noqa: E731
        papers.append({"title": field("title"), "url": field("id"), "date": field("published")[:10], "abstract": field("summary")[:900]})
    return papers


async def arxiv(query: str) -> Any:
    response = await _get("https://export.arxiv.org/api/query", {"search_query": f"all:{query}", "max_results": 6, "sortBy": "relevance"})
    return parse_arxiv(response.text)


async def hf_papers(query: str) -> Any:
    found = (await _get("https://huggingface.co/api/papers/search", {"q": query})).json()
    papers = [item.get("paper", item) for item in found[:8]]
    return [{"title": p.get("title"), "url": f"https://huggingface.co/papers/{p.get('id')}", "abstract": str(p.get("summary", ""))[:700]}
            for p in papers]


async def hf_models(query: str, kind: str = "models") -> Any:
    if kind not in ("models", "datasets"):
        raise RuntimeError("kind must be models or datasets.")
    found = (await _get(f"https://huggingface.co/api/{kind}", {"search": query, "limit": 8, "sort": "downloads", "full": "true"})).json()
    prefix = "datasets/" if kind == "datasets" else ""
    return [{"id": m.get("id"), "url": f"https://huggingface.co/{prefix}{m.get('id')}", "downloads": m.get("downloads"),
             "gated": m.get("gated"), "license": next((t.split(":", 1)[1] for t in m.get("tags", []) if t.startswith("license:")), "not stated")}
            for m in found]


async def github(query: str) -> Any:
    found = (await _get("https://api.github.com/search/repositories", {"q": query, "per_page": 6})).json()
    return [{"name": r["full_name"], "url": r["html_url"], "stars": r["stargazers_count"], "about": r.get("description"),
             "license": (r.get("license") or {}).get("spdx_id"), "updated": r.get("pushed_at", "")[:10]} for r in found.get("items", [])]


def check_public(url: str) -> None:
    """Pages only from the public internet: the assistant must not be a way into this machine's network."""
    parts = urlparse(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise RuntimeError("Only http and https addresses can be read.")
    try:
        addresses = {info[4][0] for info in socket.getaddrinfo(parts.hostname, None)}
    except socket.gaierror as exc:
        raise RuntimeError(f"Unknown host: {parts.hostname}") from exc
    if any(not ipaddress.ip_address(a.split("%")[0]).is_global for a in addresses):
        raise RuntimeError("Addresses on this machine or a private network cannot be read.")


def readable(page: str) -> str:
    page = re.sub(r"(?is)<(script|style|noscript|svg)\b.*?</\1>", " ", page)
    page = re.sub(r"(?s)<[^>]+>", " ", page)
    return re.sub(r"\s+", " ", html.unescape(page)).strip()


async def read_page(url: str) -> Any:
    async with httpx.AsyncClient(timeout=25, headers=_AGENT, follow_redirects=False) as client:
        for _ in range(5):  # every redirect is checked too
            await asyncio.to_thread(check_public, url)
            response = await client.get(url)
            if not response.is_redirect:
                break
            url = str(response.next_request.url)
    if response.status_code >= 400:
        raise RuntimeError(f"The page answered HTTP {response.status_code}.")
    kind = response.headers.get("content-type", "")
    if not any(k in kind for k in ("text", "json", "xml")):
        raise RuntimeError(f"Not a text page ({kind}).")
    return readable(response.text)[:12000]


def _web_search(settings: dict[str, Any]):
    engine, key = settings["search_engine"], str(settings.get("search_key", ""))

    async def search(query: str) -> Any:
        if engine == "searxng":
            data = (await _get(f"{str(settings['search_url']).rstrip('/')}/search", {"q": query, "format": "json"})).json()
            return [{"title": r.get("title"), "url": r.get("url"), "text": r.get("content")} for r in data.get("results", [])[:8]]
        if engine == "brave":
            data = (await _get("https://api.search.brave.com/res/v1/web/search", {"q": query, "count": 8},
                               {"X-Subscription-Token": key})).json()
            return [{"title": r.get("title"), "url": r.get("url"), "text": r.get("description")} for r in data.get("web", {}).get("results", [])]
        if engine == "google":
            data = (await _get("https://www.googleapis.com/customsearch/v1", {"q": query, "key": key, "cx": settings["search_cx"]})).json()
            return [{"title": r.get("title"), "url": r.get("link"), "text": r.get("snippet")} for r in data.get("items", [])[:8]]
        if engine == "keenable":
            async with httpx.AsyncClient(timeout=25) as client:
                response = await client.post("https://api.keenable.ai/v1/search", json={"query": query, "max_results": 8},
                                             headers={"X-API-Key": key})
            if response.status_code >= 400:
                raise RuntimeError(f"Keenable answered HTTP {response.status_code}.")
            return [{"title": r.get("title"), "url": r.get("url"), "text": r.get("snippet")} for r in response.json().get("results", [])]
        async with httpx.AsyncClient(timeout=25) as client:
            response = await client.post("https://api.tavily.com/search", json={"query": query, "max_results": 8},
                                         headers={"Authorization": f"Bearer {key}"})
        if response.status_code >= 400:
            raise RuntimeError(f"Tavily answered HTTP {response.status_code}.")
        return [{"title": r.get("title"), "url": r.get("url"), "text": r.get("content")} for r in response.json().get("results", [])]

    return search


_QUERY = {"query": text("Search words. Never include file paths, captions or anything private.")}


def research_tools(settings: dict[str, Any]) -> list[Tool]:
    if not settings.get("research"):
        return []
    tools = [
        Tool("search_arxiv", "Search arXiv papers (title, date, abstract, link).", _QUERY, arxiv, ("query",)),
        Tool("search_hf_papers", "Search Hugging Face Papers.", _QUERY, hf_papers, ("query",)),
        Tool("search_hf_hub", "Search Hugging Face models or datasets, with license and gating.",
             {**_QUERY, "kind": text("models or datasets")}, hf_models, ("query",)),
        Tool("search_github", "Search GitHub repositories.", _QUERY, github, ("query",)),
        Tool("read_page", "Read the text of a public web page.", {"url": text("http(s) address")}, read_page, ("url",)),
    ]
    if settings.get("search_engine", "none") != "none":
        tools.append(Tool("search_web", f"Search the web ({settings['search_engine']}).", _QUERY, _web_search(settings), ("query",)))
    return tools
