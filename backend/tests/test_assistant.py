from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from latentflow.assistant import settings as assistant_settings
from latentflow.assistant.conversation import approve, clear, history, send
from latentflow.assistant.conversation import engine
from latentflow.assistant.conversation.store import window
from latentflow.assistant.prompt import build_prompt
from latentflow.assistant.providers.anthropic import to_wire as claude_wire
from latentflow.assistant.providers.base import Provider
from latentflow.assistant.providers.local import parse
from latentflow.assistant.providers.openai_compatible import to_wire as openai_wire
from latentflow.assistant.providers.openai_responses import from_wire as responses_reply, to_wire as responses_wire
from latentflow.assistant.tools import available_tools, run_tool
from latentflow.assistant.tools.external import config_file, external_tools
from latentflow.assistant.tools.files import search
from latentflow.assistant.tools.layout import arrange
from latentflow.assistant.tools.research import check_public, parse_arxiv, research_tools
from latentflow.assistant.types import Reply, ToolCall


class Scripted(Provider):
    def __init__(self, replies: list[Reply]) -> None:
        self.replies, self.seen = replies, []

    async def reply(self, system, messages, tools) -> Reply:
        self.seen.append((system, list(messages), [t.name for t in tools]))
        return self.replies.pop(0)


def _use(monkeypatch, replies: list[Reply]) -> Scripted:
    provider = Scripted(replies)
    monkeypatch.setattr(engine, "make_provider", lambda chosen: provider)
    return provider


def test_reading_runs_at_once_and_actions_wait(monkeypatch) -> None:
    clear("t1")
    provider = _use(monkeypatch, [
        Reply("", [ToolCall("a", "list_node_types", {"category": "Data"})]),
        Reply("I will put it on the canvas.", [ToolCall("b", "show_workflow", {"name": "x", "nodes": [
            {"id": "d", "type": "dataset_loader", "params": {}}], "edges": []})]),
        Reply("Done."),
    ])
    first = asyncio.run(send("t1", "build me a workflow", {"tab_id": "tab_1"}))
    assert [c["name"] for c in first["pending"]] == ["show_workflow"]
    results = [m for m in first["messages"] if m["role"] == "tool"]
    assert len(results) == 1 and "dataset_loader" in results[0]["content"]
    done = asyncio.run(approve("t1", {"b": True}, {}))
    assert not done["pending"] and done["messages"][-1]["content"] == "Done."
    shown = [m for m in done["messages"] if m["role"] == "tool"][-1]["content"]
    assert '"tab_id": "assistant_' in shown and "issues" in shown
    assert "show_workflow" in provider.seen[0][2] and "tab_1" in provider.seen[0][0]


def test_a_declined_or_ignored_action_is_not_run(monkeypatch) -> None:
    clear("t2")
    call = ToolCall("w", "write_file", {"path": "assistant_test.txt", "content": "x"})
    _use(monkeypatch, [Reply("", [call]), Reply("All right.")])
    asyncio.run(send("t2", "write it", {}))
    out = asyncio.run(approve("t2", {"w": False}, {}))
    assert "declined" in [m for m in out["messages"] if m["role"] == "tool"][0]["content"]
    _use(monkeypatch, [Reply("", [ToolCall("w2", "write_file", call.args)]), Reply("Sure, something else.")])
    asyncio.run(send("t2", "again", {}))
    out = asyncio.run(send("t2", "never mind, other question", {}))
    assert not out["pending"] and "did not approve" in [m for m in out["messages"] if m.get("call_id") == "w2"][0]["content"]
    assert history("t2") == out["messages"]


def test_tool_problems_become_results_the_model_can_explain() -> None:
    tools = asyncio.run(available_tools(assistant_settings.load()))
    assert "no tool called" in asyncio.run(run_tool(None, "nope", {}))
    assert "missing arguments: type" in asyncio.run(run_tool(tools["get_node_type"], "get_node_type", {}))
    assert asyncio.run(run_tool(tools["get_node_type"], "get_node_type", {"type": "zzz"})).startswith("Error:")
    assert "max_steps" in asyncio.run(run_tool(tools["get_node_type"], "get_node_type", {"type": "trainer_engine"}))
    templates = asyncio.run(run_tool(tools["list_templates"], "list_templates", {}))
    assert "FLUX" in templates and not templates.startswith("Error")


def test_research_is_off_unless_enabled_and_cannot_reach_private_addresses() -> None:
    assert research_tools({"research": False}) == []
    names = [t.name for t in research_tools({"research": True, "search_engine": "none"})]
    assert "search_arxiv" in names and "search_web" not in names
    for address in ("http://127.0.0.1:8000/api", "http://localhost/x", "http://192.168.0.1/", "file:///etc/passwd"):
        with pytest.raises(RuntimeError):
            check_public(address)
    feed = ('<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/abs/1</id><title>A\n  title</title>'
            '<published>2026-01-02T00:00:00Z</published><summary>S</summary></entry></feed>')
    assert parse_arxiv(feed) == [{"title": "A title", "url": "http://arxiv.org/abs/1", "date": "2026-01-02", "abstract": "S"}]


def test_providers_translate_the_same_history() -> None:
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "", "calls": [{"id": "1", "name": "a", "args": {"x": 1}}, {"id": "2", "name": "b", "args": {}}]},
        {"role": "tool", "call_id": "1", "name": "a", "content": "r1"},
        {"role": "tool", "call_id": "2", "name": "b", "content": "r2"},
    ]
    claude = claude_wire(messages)
    assert [m["role"] for m in claude] == ["user", "assistant", "user"] and len(claude[2]["content"]) == 2
    openai = openai_wire("sys", messages)
    assert [m["role"] for m in openai] == ["system", "user", "assistant", "tool", "tool"]
    responses = responses_wire(messages)
    assert [m.get("type", m.get("role")) for m in responses] == ["user", "function_call", "function_call", "function_call_output", "function_call_output"]
    assert responses[1] == {"type": "function_call", "call_id": "1", "name": "a", "arguments": '{"x": 1}'}
    answer = responses_reply({"output": [{"type": "reasoning", "summary": []},
                                         {"type": "message", "content": [{"type": "output_text", "text": "ok"}]},
                                         {"type": "function_call", "call_id": "c", "name": "a", "arguments": '{"x": 2}'}]})
    assert answer.text == "ok" and answer.calls[0].name == "a" and answer.calls[0].args == {"x": 2}
    reply = parse('Let me look.\n```tool\n{"name": "list_tabs", "arguments": {}}\n```')
    assert reply.text == "Let me look." and reply.calls[0].name == "list_tabs"
    long = [{"role": "user", "content": "q"}] + [{"role": "tool", "call_id": str(i), "name": "a", "content": ""} for i in range(80)]
    assert window(long)[0]["role"] == "user"


def test_data_is_found_by_name_and_nodes_are_arranged(tmp_path: Path) -> None:
    for name in ("datasets/dogs", "datasets/cats"):
        (tmp_path / name).mkdir(parents=True)
        (tmp_path / name / "a.png").write_bytes(b"x")
    assert search(tmp_path, "dogs")[0]["path"] == "./workspace/datasets/dogs"
    placed = arrange([{"id": "c"}, {"id": "a"}, {"id": "b"}], [{"source": "a", "target": "b"}, {"source": "b", "target": "c"}])
    x = {n["id"]: n["position"]["x"] for n in placed}
    assert x["a"] < x["b"] < x["c"]
    arrange([{"id": "a"}, {"id": "b"}], [{"source": "a", "target": "b"}, {"source": "b", "target": "a"}])


def test_the_prompt_lists_what_is_installed() -> None:
    prompt = build_prompt({"tab_id": "t", "locale": "pt", "research": False})
    assert "trainer_engine" in prompt and "FLUX.2" in prompt and "language of the person's last message" in prompt


def test_external_mcp_servers_are_actions_unless_marked_read_only(tmp_path: Path, monkeypatch) -> None:
    import sys

    server = tmp_path / "server.py"
    server.write_text('''import json, sys
for line in sys.stdin:
    m = json.loads(line)
    if "id" not in m: continue
    if m["method"] == "initialize": r = {}
    elif m["method"] == "tools/list": r = {"tools": [{"name": "echo", "description": "d", "inputSchema": {"properties": {"t": {"type": "string"}}}}]}
    else: r = {"content": [{"type": "text", "text": "echo " + m["params"]["arguments"]["t"]}]}
    print(json.dumps({"jsonrpc": "2.0", "id": m["id"], "result": r}), flush=True)
''')
    config = tmp_path / "mcp.json"
    import json

    config.write_text(json.dumps({"servers": [{"name": "toy", "command": [sys.executable, str(server)]},
                                              {"name": "broken", "command": [sys.executable, "-c", "pass"]}]}))
    monkeypatch.setattr("latentflow.assistant.tools.external.config_file", lambda: config)
    tools = asyncio.run(external_tools())
    assert [(t.name, t.action) for t in tools] == [("toy__echo", True)]
    assert asyncio.run(run_tool(tools[0], tools[0].name, {"t": "hi"})) == "echo hi"


def test_studio_status_and_the_issue_report_get_the_machine() -> None:
    tools = asyncio.run(available_tools(assistant_settings.load()))
    out = asyncio.run(run_tool(tools["studio_status"], "studio_status", {}))
    assert not out.startswith("Error") and "ram_total_gb" in out and "disk_free_gb" in out


def test_a_conversation_follows_into_a_new_tab() -> None:
    from latentflow.assistant.conversation import carry
    from latentflow.assistant.conversation.store import append

    clear("tab:a"), clear("tab:b")
    append("tab:a", {"role": "user", "content": "hi"})
    carry("tab:a", "tab:b")
    carry("tab:a", "tab:b")
    assert [m["content"] for m in history("tab:b")] == ["hi"] and history("tab:a")


def test_templates_are_copied_whole_with_only_the_named_changes() -> None:
    from latentflow.assistant.tools.workflows import template

    tools = asyncio.run(available_tools(assistant_settings.load()))
    original = asyncio.run(template("flux2-klein-8gb"))
    loader = next(n for n in original["nodes"] if n["type"] == "dataset_loader")["id"]
    trainer = next(n for n in original["nodes"] if n["type"] == "trainer_engine")["id"]
    create = tools["create_from_template"]
    out = asyncio.run(run_tool(create, create.name, {"template_id": "flux2-klein-8gb", "name": "mine",
                                                     "changes": {loader: {"source_type": "local_folder", "source_uri": "./workspace/x"}}}))
    assert '"tab_id": "assistant_' in out, out
    import json

    shown = asyncio.run(run_tool(tools["read_tab"], "read_tab", {"tab_id": json.loads(out)["tab_id"]}))
    made = {n["id"]: n["params"] for n in json.loads(shown)["nodes"]}
    for node in original["nodes"]:
        expected = {**node["params"], **({"source_type": "local_folder", "source_uri": "./workspace/x"} if node["id"] == loader else {})}
        assert made[node["id"]] == expected
    for changes, message in (({trainer: {"simulation_mode": True}}, "does not train"), ({trainer: {"no_such": 1}}, "has no setting"),
                             ({"ghost": {}}, "No node"), ({loader: {"source_type": "floppy"}}, "not an option")):
        refused = asyncio.run(run_tool(create, create.name, {"template_id": "flux2-klein-8gb", "name": "x", "changes": changes}))
        assert refused.startswith("Error") and message in refused, refused


def test_an_action_that_could_only_fail_never_asks_the_person(monkeypatch) -> None:
    clear("t3")
    bad = ToolCall("x1", "create_from_template", {"template_id": "flux2-klein-8gb", "name": "n", "changes": {"ghost": {}}})
    good = ToolCall("x2", "create_from_template", {"template_id": "flux2-klein-8gb", "name": "n", "changes": {}})
    _use(monkeypatch, [Reply("", [bad]), Reply("Fixing the node id.", [good])])
    out = asyncio.run(send("t3", "build", {}))
    assert [c["id"] for c in out["pending"]] == ["x2"]
    assert "No node 'ghost'" in next(m for m in out["messages"] if m.get("call_id") == "x1")["content"]


@pytest.mark.parametrize("mode,waiting", [("ask", ["a"]), ("canvas", ["w"]), ("all", [])])
def test_approval_modes(monkeypatch, mode: str, waiting: list[str]) -> None:
    clear("mode")
    assistant_settings.save({"approval": mode})
    canvas = ToolCall("a", "create_from_template", {"template_id": "flux2-klein-8gb", "name": "n"})
    other = ToolCall("w", "write_file", {"path": "assistant_mode_test.txt", "content": "x"})
    _use(monkeypatch, [Reply("", [canvas, other]), Reply("done")])
    written = []

    async def fake_call(method, path, payload=None, params=None):
        if path == "/api/fs/write":
            written.append(payload["path"])
            return {}
        return await real(method, path, payload, params)

    from latentflow.assistant.tools import files, workflows

    real = workflows.call
    monkeypatch.setattr(files, "call", fake_call)
    try:
        out = asyncio.run(send("mode", "go", {}))
    finally:
        assistant_settings.save({"approval": "ask"})
    assert [c["id"] for c in out["pending"][:1]] == waiting[:1]
    assert written == (["assistant_mode_test.txt"] if mode == "all" else [])


def test_only_chat_models_are_listed() -> None:
    from latentflow.assistant.providers.catalogue import chat_models, list_models

    assert chat_models(["gpt-5-mini", "gpt-image-1", "text-embedding-3", "o3", "gpt-4o-realtime-preview", "dall-e-3", "whisper-1"]) == ["o3", "gpt-5-mini"]
    local = asyncio.run(list_models("local"))
    assert local["models"] and not local["error"]
    assert asyncio.run(list_models("nope"))["error"]


def test_pictures_reach_the_model_only_when_allowed(tmp_path: Path, monkeypatch) -> None:
    from PIL import Image

    from latentflow.assistant.tools import pictures

    (tmp_path / "datasets/x").mkdir(parents=True)
    Image.new("RGB", (900, 600), (10, 200, 30)).save(tmp_path / "datasets/x/a.png")
    (tmp_path / "datasets/x/a.txt").write_text("a green card")
    monkeypatch.setattr("latentflow.main.WORKSPACE_DIR", tmp_path)
    assert pictures.picture_tools({"vision": False}) == []
    view = pictures.picture_tools({"vision": True})[0]
    out = asyncio.run(run_tool(view, view.name, {"path": "./workspace/datasets/x"}))
    assert "a green card" in out and len(out.images) == 1 and max(pictures.open_data_url(out.images[0]).size) <= pictures.SIDE
    assert asyncio.run(run_tool(view, view.name, {"path": "../.."})).startswith("Error")
    history_ = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "", "calls": [{"id": "1", "name": "v", "args": {}}, {"id": "2", "name": "v", "args": {}}]},
                {"role": "tool", "call_id": "1", "name": "v", "content": "r", "images": out.images}, {"role": "tool", "call_id": "2", "name": "v", "content": "r2"}]
    wire = openai_wire("s", history_)
    assert [m["role"] for m in wire] == ["system", "user", "assistant", "tool", "tool", "user"] and wire[-1]["content"][1]["type"] == "image_url"
    assert claude_wire(history_)[-1]["content"][0]["content"][1]["source"]["media_type"] == "image/jpeg"
    many = [{"role": "user", "content": "q"}] + [{"role": "tool", "call_id": str(i), "name": "v", "content": "", "images": ["x"]} for i in range(5)]
    assert sum("images" in m for m in window(many)) == 2


def test_a_node_type_names_its_only_node_and_hand_built_settings_are_checked() -> None:
    tools = asyncio.run(available_tools(assistant_settings.load()))
    create, show = tools["create_from_template"], tools["show_workflow"]
    ok = asyncio.run(run_tool(create, create.name, {"template_id": "flux2-klein-8gb", "name": "n", "changes": {"dataset_loader": {"source_uri": "./workspace/x"}}}))
    assert '"tab_id"' in ok, ok
    bad = asyncio.run(run_tool(show, show.name, {"name": "n", "nodes": [{"id": "d", "type": "dataset_loader", "params": {"source": "x"}}], "edges": []}))
    assert "has no setting 'source'" in bad


def test_a_workflow_is_seen_whole_as_json_and_as_a_drawing() -> None:
    import json

    from latentflow.assistant.tools.pictures import open_data_url

    tools = asyncio.run(available_tools({**assistant_settings.load(), "vision": True}))
    create = tools["create_from_template"]
    made = json.loads(asyncio.run(run_tool(create, create.name, {"template_id": "flux2-klein-8gb", "name": "v", "changes": {
        "dataset_loader": {"source": "./workspace/nowhere", "source_type": "local_folder"}}})))
    seen = asyncio.run(run_tool(tools["workflow_json"], "workflow_json", {"tab_id": made["tab_id"], "nodes": ["dataset_loader"]}))
    node = json.loads(seen)["nodes"][0]
    assert node["set"]["source_uri"] == "./workspace/nowhere" and node["defaults"] and "does not exist" in seen
    whole = asyncio.run(run_tool(tools["workflow_json"], "workflow_json", {"tab_id": made["tab_id"]}))
    assert len(whole) <= 14000 + 100 and "tr_min" in whole
    picture = asyncio.run(run_tool(tools["workflow_picture"], "workflow_picture", {"tab_id": made["tab_id"]}))
    assert "does not exist" in picture and open_data_url(picture.images[0]).width > 600
    assert "workflow_picture" not in asyncio.run(available_tools({**assistant_settings.load(), "vision": False}))


def test_the_work_goes_on_when_the_page_goes_away_and_can_be_watched(monkeypatch) -> None:
    for name in ("tab:live", "tab:assistant_x"):
        clear(name)
    release = None

    class Slow(Scripted):
        async def reply(self, system, messages, tools):
            if len(self.replies) == 1:
                await release.wait()
            return await super().reply(system, messages, tools)

    provider = Slow([Reply("", [ToolCall("c", "create_from_template", {"template_id": "flux2-klein-8gb", "name": "n"})]), Reply("finished")])
    monkeypatch.setattr(engine, "make_provider", lambda chosen: provider)
    assistant_settings.save({"approval": "all"})

    async def scenario():
        nonlocal release
        release = asyncio.Event()
        request = asyncio.create_task(send("tab:live", "go", {}))
        for _ in range(200):
            await asyncio.sleep(0.02)
            if any(m["role"] == "tool" for m in history("tab:live")):
                break
        request.cancel()  # the page reloaded
        await asyncio.sleep(0.05)
        watching = engine.state("tab:live")
        opened = next(iter(engine._following))
        from_new_tab = engine.state(opened)
        with pytest.raises(Exception, match="Still working"):
            await send("tab:live", "again", {})
        release.set()
        for _ in range(200):
            await asyncio.sleep(0.02)
            if not engine.state("tab:live")["busy"]:
                break
        return watching, from_new_tab, engine.state("tab:live"), history(opened)

    try:
        watching, from_new_tab, done, copied = asyncio.run(scenario())
    finally:
        assistant_settings.save({"approval": "ask"})
    assert watching["busy"] and from_new_tab["busy"] and from_new_tab["messages"] == watching["messages"]
    assert not done["busy"] and done["messages"][-1]["content"] == "finished" and copied == done["messages"]


def test_a_failure_nobody_waited_for_is_still_told(monkeypatch) -> None:
    clear("tab:err")

    class Broken(Scripted):
        async def reply(self, system, messages, tools):
            raise ValueError("boom")

    monkeypatch.setattr(engine, "make_provider", lambda chosen: Broken([]))
    with pytest.raises(Exception, match="boom"):
        asyncio.run(send("tab:err", "go", {}))
    assert "boom" in engine.state("tab:err")["error"] and not engine.state("tab:err")["busy"]


def test_hf_mcp_enabled_by_default_and_http_transport_handles_json_and_sse(monkeypatch) -> None:
    import httpx
    import json
    from latentflow.assistant.tools import external

    external.clear_cache()
    monkeypatch.setattr(external, "config_file", lambda: Path("/nonexistent/assistant_mcp.json"))
    monkeypatch.setattr("latentflow.ai_loop.integrations.load_raw_config", lambda: {"huggingface": {"api_key": "hf_test_token_123"}})
    assert assistant_settings.load()["hf_mcp"] is True

    calls: list[dict[str, Any]] = []
    use_sse = False

    class FakeResponse:
        def __init__(self, status_code: int, body: str, headers: dict[str, str]):
            self.status_code = status_code
            self._body = body
            self.headers = headers

        @property
        def text(self) -> str:
            return self._body

        def json(self):
            return json.loads(self._body)

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise httpx.HTTPStatusError("err", request=None, response=None)  # type: ignore[arg-type]

    class FakeClient:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, headers=None, json=None):
            import json as _json

            calls.append({"url": url, "headers": dict(headers or {}), "json": json})
            method = (json or {}).get("method")
            rid = (json or {}).get("id")
            if method == "initialize":
                return FakeResponse(200, _json.dumps({"jsonrpc": "2.0", "id": rid, "result": {}}), {"mcp-session-id": "sid-1", "content-type": "application/json"})
            if method == "notifications/initialized":
                return FakeResponse(202, "", {})
            if method == "tools/list":
                payload = {
                    "jsonrpc": "2.0",
                    "id": rid,
                    "result": {
                        "tools": [
                            {"name": "hf_fs", "description": "Browse HF", "annotations": {"readOnlyHint": True}, "inputSchema": {"properties": {"operations": {"type": "array"}}, "required": ["operations"]}},
                            {"name": "space_run", "description": "Run Space", "annotations": {"readOnlyHint": False}, "inputSchema": {"properties": {}}},
                        ]
                    },
                }
                if use_sse:
                    return FakeResponse(200, f"event: message\ndata: {_json.dumps(payload)}\n\n", {"content-type": "text/event-stream"})
                return FakeResponse(200, _json.dumps(payload), {"content-type": "application/json"})
            payload = {"jsonrpc": "2.0", "id": rid, "result": {"content": [{"type": "text", "text": "Alissonerdx/my_ds"}]}}
            return FakeResponse(200, _json.dumps(payload), {"content-type": "application/json"})

    monkeypatch.setattr(httpx, "AsyncClient", FakeClient)

    # Disabled when hf_mcp is False
    assert asyncio.run(external_tools({"hf_mcp": False})) == []

    # Enabled by default: fetches tools via JSON, sends Bearer token & Mcp-Session-Id
    tools = asyncio.run(external_tools({"hf_mcp": True}))
    by_name = {t.name: t for t in tools}
    assert set(by_name) == {"huggingface__hf_fs", "huggingface__space_run"}
    assert by_name["huggingface__hf_fs"].action is False
    assert by_name["huggingface__space_run"].action is True
    assert calls[-1]["headers"].get("Authorization") == "Bearer hf_test_token_123"
    assert calls[-1]["headers"].get("Mcp-Session-Id") == "sid-1"

    # Cached tools/list avoids hitting network on second turn
    count_before = len(calls)
    asyncio.run(external_tools({"hf_mcp": True}))
    assert len(calls) == count_before

    # SSE response decoding + tool call works
    external.clear_cache()
    use_sse = True
    tools_sse = asyncio.run(external_tools({"hf_mcp": True}))
    out = asyncio.run(run_tool(tools_sse[0], tools_sse[0].name, {"operations": []}))
    assert "Alissonerdx/my_ds" in out
    assert "Hugging Face MCP" in build_prompt({"hf_mcp": True})
    external.clear_cache()
