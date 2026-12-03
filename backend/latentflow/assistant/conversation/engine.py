"""The loop: ask the model, run the tools it wants, stop at actions until the person decides."""

from __future__ import annotations

import asyncio
import re
from collections import defaultdict
from typing import Any

from latentflow.assistant import settings as assistant_settings
from latentflow.assistant.conversation import store
from latentflow.assistant.prompt import build_prompt
from latentflow.assistant.providers import Provider, make_provider
from latentflow.assistant.tools import Tool, available_tools, rejection, run_tool
from latentflow.assistant.types import AssistantError

ROUNDS = 10
_locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
# the work belongs to the server, not to the page that asked: it goes on through a reload and can be watched
_working: dict[str, asyncio.Task] = {}
_failed: dict[str, str] = {}
_following: dict[str, str] = {}  # a tab opened during a turn -> the thread doing the work


def pending(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Calls of the last assistant turn that have no result yet."""
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if message["role"] == "assistant":
            answered = {m["call_id"] for m in messages[index + 1:] if m["role"] == "tool"}
            return [c for c in message.get("calls") or [] if c["id"] not in answered]
        if message["role"] == "user":
            break
    return []


def state(thread: str) -> dict[str, Any]:
    source = _following.get(thread, thread)
    messages = store.history(source)
    busy = source in _working and not _working[source].done()
    return {"thread": thread, "messages": messages, "pending": [] if busy else pending(messages), "busy": busy,
            "error": _failed.get(source)}


def _result(thread: str, call: dict[str, Any], content: str) -> None:
    _follow_new_tabs(thread, call, str(content))
    message = {"role": "tool", "call_id": call["id"], "name": call["name"], "content": str(content)}
    if getattr(content, "images", None):
        message["images"] = content.images
    store.append(thread, message)


async def _run_waiting(thread: str, tools: dict[str, Tool], approval: str) -> bool:
    """Run what needs no approval; True when nothing is left waiting."""
    for call in pending(store.history(thread)):
        tool = tools.get(call["name"])
        if tool is not None and tool.needs_approval(approval):
            problem = await rejection(tool, call["name"], call["args"])
            if problem is None:
                return False  # in order: later calls may depend on this one
            _result(thread, call, problem)  # the model corrects itself before the person is asked anything
            continue
        _result(thread, call, await run_tool(tool, call["name"], call["args"]))
    return True


async def _loop(thread: str, context: dict[str, Any], provider: Provider, tools: dict[str, Tool], approval: str) -> None:
    system = build_prompt(context)
    specs = [t.spec for t in tools.values()]
    for _ in range(ROUNDS):
        if not await _run_waiting(thread, tools, approval):
            return
        messages = store.history(thread)
        if messages and messages[-1]["role"] == "assistant" and not pending(messages):
            return
        recent = store.window(messages)
        if provider.context_tokens:  # about 4 characters a token; the instructions, tools and the reply need room too
            used = len(system) + len(str([s.schema for s in specs])) + 4 * provider.reply_tokens
            recent = store.fit(recent, max(2000, 4 * provider.context_tokens - used))
        reply = await provider.reply(system, recent, specs)
        calls = [{**c.as_dict(), "action": bool(tools.get(c.name) and tools[c.name].action)} for c in reply.calls]
        store.append(thread, {"role": "assistant", "content": reply.text, "calls": calls})
        if not calls:
            return
    store.append(thread, {"role": "assistant", "content": "I stopped after many tool steps. Tell me to continue if it helps.", "calls": []})


def _follow_new_tabs(thread: str, call: dict[str, Any], content: str) -> None:
    """A tab opened by this turn shows this conversation while it runs, and gets a copy when it ends."""
    if thread.startswith("tab:") and call["name"] in ("create_from_template", "show_workflow"):
        found = re.search(r'"tab_id":\s*"([^"]+)"', content)
        if found and f"tab:{found[1]}" != thread:
            _following[f"tab:{found[1]}"] = thread


async def _turn(thread: str, context: dict[str, Any], chosen: dict[str, Any], prepare) -> None:
    async with _locks[thread]:
        try:
            tools = await available_tools(chosen)
            provider = make_provider(chosen)
            try:
                await prepare(tools)
                await _loop(thread, context, provider, tools, chosen["approval"])
            finally:
                await provider.close()
        except AssistantError as exc:
            _failed[thread] = str(exc)
            raise
        except Exception as exc:
            _failed[thread] = f"The assistant stopped on an unexpected error: {type(exc).__name__}: {exc}"[:600]
            raise AssistantError(_failed[thread]) from exc
        finally:
            for target in [t for t, source in _following.items() if source == thread]:
                store.carry(thread, target)
                del _following[target]


async def _with_model(thread: str, context: dict[str, Any], prepare) -> dict[str, Any]:
    chosen = assistant_settings.load()
    if not chosen["enabled"]:
        raise AssistantError("The assistant is switched off in its settings.")
    context = {**context, "research": chosen["research"], "vision": chosen["vision"], "hf_mcp": chosen.get("hf_mcp", True)}
    thread = _following.get(thread, thread)
    if thread in _working and not _working[thread].done():
        raise AssistantError("Still working on the previous message in this conversation.")
    _failed.pop(thread, None)
    task = asyncio.create_task(_turn(thread, context, chosen, prepare))
    task.add_done_callback(lambda t: t.cancelled() or t.exception())  # reported through the state, even with nobody waiting
    _working[thread] = task
    await asyncio.shield(task)  # a request that goes away does not take the work with it
    return state(thread)


async def send(thread: str, text: str, context: dict[str, Any]) -> dict[str, Any]:
    async def prepare(tools: dict[str, Tool]) -> None:
        # actions left undecided are declined by writing something else
        for call in pending(store.history(thread)):
            _result(thread, call, "The person did not approve this and wrote a new message instead.")
        store.append(thread, {"role": "user", "content": text})

    return await _with_model(thread, context, prepare)


async def approve(thread: str, decisions: dict[str, bool], context: dict[str, Any]) -> dict[str, Any]:
    async def prepare(tools: dict[str, Tool]) -> None:
        for call in pending(store.history(thread)):
            tool = tools.get(call["name"])
            if tool is not None and tool.action:
                if call["id"] not in decisions:
                    return
                if not decisions[call["id"]]:
                    _result(thread, call, "The person declined this action.")
                    continue
            _result(thread, call, await run_tool(tool, call["name"], call["args"]))

    return await _with_model(thread, context, prepare)
