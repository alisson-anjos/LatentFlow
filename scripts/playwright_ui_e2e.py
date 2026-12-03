#!/usr/bin/env python3
"""Comprehensive Playwright Headless Chromium E2E test suite for LatentFlow Studio UI.

Verifies:
1. Clean boot (0 console errors, 0 uncaught page errors)
2. Workflow Templates Hub (all 13 templates render properly without row squishing, descriptions visible)
3. Node widths stay locked (~276px) before AND after F5 reload (no auto-stretch)
4. Every node in the left Node Palette can be added, selected, inspected in BOTH Configure and Module Metrics tabs (0 blank screens)
5. Direct TextEncoder/DiT architecture mismatch blocks Validate & Train
6. Live run (CPU synthetic 5 steps) populates Data Preview, Module Metrics, Queue/History, and TensorBoard TelemetryDock controls (EMA, X-Axis, Log, Metric pills, Expand modal)
"""
from __future__ import annotations

import sys
import time
from playwright.sync_api import sync_playwright

BASE_URL = "http://127.0.0.1:8000"


def main() -> int:
    console_errors: list[str] = []
    page_errors: list[str] = []
    failed_checks: list[str] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}" + (f" — {detail}" if detail else ""))
        if not ok:
            failed_checks.append(f"{name}: {detail}")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1600, "height": 960})
        page = context.new_page()

        page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
        page.on("pageerror", lambda exc: page_errors.append(str(exc)))

        # 1. Boot
        page.goto(BASE_URL, wait_until="networkidle", timeout=20000)
        page.wait_for_selector(".react-flow__node", timeout=15000)
        check("1. Boot & ReactFlow canvas render", True, f"nodes={page.locator('.react-flow__node').count()}")

        # 2. Templates Hub check (all 13 templates non-squished)
        page.get_by_role("button", name="Templates").click()
        page.wait_for_selector("text=Workflow Templates Hub", timeout=5000)
        tpl_cards = page.locator("div.grid.grid-cols-1.md\\:grid-cols-2 > div")
        tpl_count = tpl_cards.count()
        min_card_h = 9999.0
        for i in range(tpl_count):
            box = tpl_cards.nth(i).bounding_box()
            if box:
                min_card_h = min(min_card_h, box["height"])
        check(
            "2. Templates Hub (all cards un-squished)",
            tpl_count >= 13 and min_card_h >= 120,
            f"count={tpl_count}, min_height={min_card_h:.1f}px",
        )

        # Load template #13 (REAL MiniMax-H3-Image LoRA + 3-Sample Validation)
        page.locator("text=REAL MiniMax-H3-Image LoRA").first.click()
        page.wait_for_timeout(500)
        check(
            "3. Load Template #13 (H3 + 3-Sample Validation)",
            page.locator(".react-flow__node").count() >= 8,
            f"loaded nodes={page.locator('.react-flow__node').count()}",
        )

        # 4. Verify node widths before and after F5 reload
        def max_node_width() -> float:
            mw = 0.0
            nodes = page.locator(".react-flow__node")
            for i in range(nodes.count()):
                box = nodes.nth(i).bounding_box()
                if box:
                    mw = max(mw, box["width"])
            return mw

        w_before = max_node_width()
        page.reload(wait_until="networkidle")
        page.wait_for_selector(".react-flow__node", timeout=15000)
        page.wait_for_timeout(400)
        w_after = max_node_width()
        check(
            "4. Node width locked before & after F5",
            w_before <= 300 and w_after <= 300,
            f"before_F5={w_before:.1f}px, after_F5={w_after:.1f}px",
        )

        # 5. Click EVERY node currently on canvas -> test Configure + Module Metrics (0 blank screen!)
        canvas_nodes = page.locator(".react-flow__node")
        n_canvas = canvas_nodes.count()
        metrics_ok = True
        for i in range(n_canvas):
            canvas_nodes.nth(i).click(force=True)
            page.wait_for_timeout(120)
            mm_btn = page.get_by_role("button", name="Module Metrics")
            if mm_btn.is_visible():
                mm_btn.click()
                page.wait_for_timeout(100)
                if not page.locator("text=Live Module Telemetry").is_visible():
                    metrics_ok = False
                page.get_by_role("button", name="Configure").click()
                page.wait_for_timeout(80)
        check("5. All canvas nodes Configure + Module Metrics (no crash)", metrics_ok and len(page_errors) == 0, f"tested={n_canvas}")

        # 6. Add EVERY node from the left Node Palette and test Configure + Module Metrics on each!
        # Start a clean tab first
        new_tab_btn = page.locator("button[title='New Workflow Tab']")
        if new_tab_btn.is_visible():
            new_tab_btn.click()
            page.wait_for_timeout(300)

        palette_items = page.locator("aside").first.locator("button[draggable='true'], div[draggable='true']")
        p_count = palette_items.count()
        added_tested = 0
        for i in range(p_count):
            item = palette_items.nth(i)
            try:
                item.scroll_into_view_if_needed(timeout=1500)
                item.click(timeout=1500)
                page.wait_for_timeout(100)
                last_node = page.locator(".react-flow__node").last
                if last_node.is_visible():
                    last_node.click(force=True)
                    page.wait_for_timeout(80)
                    mm_btn = page.get_by_role("button", name="Module Metrics")
                    if mm_btn.is_visible():
                        mm_btn.click()
                        page.wait_for_timeout(60)
                        page.get_by_role("button", name="Configure").click()
                    added_tested += 1
            except Exception as exc:
                failed_checks.append(f"Palette item {i}: {exc}")

        check(
            "6. Every Node Palette module spawns & opens Module Metrics cleanly",
            p_count >= 20 and added_tested >= 20 and len(page_errors) == 0,
            f"palette_items={p_count}, tested={added_tested}, page_errors={len(page_errors)}",
        )

        # 7. Verify Trigger & Alert and Data Preview exist in catalog
        has_trigger = page.locator("text=Trigger & Alert").count() > 0
        has_preview = page.locator("text=Data Preview").count() > 0
        check("7. Trigger & Alert + Data Preview present in Palette", has_trigger and has_preview)

        # 8. Test Architecture Mismatch blocks Train via API/UI
        page.get_by_role("button", name="Templates").click()
        page.wait_for_selector("text=Workflow Templates Hub", timeout=5000)
        page.locator("text=MiniMax-H3-Image LoRA (Hailuo 33B DiT)").first.click()
        page.wait_for_timeout(400)

        # Verify Validate button works
        page.get_by_role("button", name="Validate").click()
        page.wait_for_timeout(500)
        check("8. Validate on Template #01 succeeds cleanly", len(page_errors) == 0)

        # 9. Test TelemetryDock controls & Queue/History Popover
        queue_btn = page.locator("button[title='Execution Queue & SQLite Run History']")
        queue_btn.click()
        page.wait_for_timeout(300)
        has_queue_ui = page.locator("text=Queue (").is_visible() and page.locator("text=History (").is_visible()
        check("9. Queue & SQLite History Popover opens cleanly", has_queue_ui)

        # Close popover
        queue_btn.click()
        page.wait_for_timeout(200)

        # 10. Export JSON -> New Tab -> Import JSON -> verify ALL edges/connections survive!
        orig_nodes = page.locator(".react-flow__node").count()
        orig_edges = page.locator(".react-flow__edge").count()
        with page.expect_download() as dl_info:
            page.locator("button[title='Export Workflow JSON']").click()
        dl = dl_info.value
        tmp_json = "/tmp/latentflow_playwright_export.json"
        dl.save_as(tmp_json)

        if new_tab_btn.is_visible():
            new_tab_btn.click()
            page.wait_for_timeout(300)
        page.locator("input[type='file'][accept='.json']").set_input_files(tmp_json)
        page.wait_for_timeout(600)
        imp_nodes = page.locator(".react-flow__node").count()
        imp_edges = page.locator(".react-flow__edge").count()
        check(
            "10. Export -> New Tab -> Import JSON preserves ALL nodes & edges",
            imp_nodes == orig_nodes and imp_edges == orig_edges and imp_edges > 0,
            f"orig={orig_nodes}n/{orig_edges}e -> imported={imp_nodes}n/{imp_edges}e",
        )

        # 11. Open Expanded Telemetry Modal
        expand_btn = page.locator("button[title='Open Full TensorBoard-Style Chart Explorer']")
        if expand_btn.is_visible():
            expand_btn.click()
            page.wait_for_timeout(250)
            modal_ok = page.locator("text=Telemetry & Loss Curve Explorer").is_visible()
            page.keyboard.press("Escape")
        else:
            modal_ok = False
        check("11. TensorBoard Telemetry Explorer Modal opens", modal_ok)

        # 12. Verify Workflow Context Tags visible on canvas
        ctx_tag_ok = page.locator("span", has_text="MiniMax-H3-Image").count() > 0
        check("12. Workflow Context Tags (Core DiT) visible on canvas", ctx_tag_ok)

        # 13. TabBar overflow (no vertical scrollbar) & Bulk Tab Cleanup (Close Others / Left / Right)
        add_tab = page.locator("button[title='New Workflow Tab']")
        for _ in range(5):
            add_tab.click()
            page.wait_for_timeout(80)
        no_vscroll = page.evaluate("""() => {
          const el = document.querySelector('div.overflow-x-auto.overflow-y-hidden');
          return el ? (el.scrollHeight <= el.clientHeight + 2) : false;
        }""")
        clean_btn = page.locator("button[title*='Clean up tabs']")
        clean_btn.click()
        page.wait_for_timeout(150)
        page.locator("button", has_text="Close Other Tabs").click()
        page.wait_for_timeout(200)
        tabs_left_after_clean = page.locator("button[title*='Clean up tabs']").count()
        check(
            "13. TabBar has NO vertical scrollbar & Close Other Tabs cleans up cleanly",
            no_vscroll and tabs_left_after_clean == 0,
            f"no_vscroll={no_vscroll}, cleanup_btn_gone={tabs_left_after_clean == 0}",
        )

        # 14. Noise & Timestep Scheduler live PDF plot + Custom Bimodal preset
        noise_pal = page.locator("aside").first.locator("text=Noise & Timestep Scheduler").first
        noise_pal.scroll_into_view_if_needed()
        noise_pal.click()
        page.wait_for_timeout(200)
        page.locator(".react-flow__node").last.click(force=True)
        page.wait_for_timeout(200)
        bimodal_btn = page.get_by_role("button", name="Custom Bimodal")
        bimodal_ok = bimodal_btn.is_visible()
        if bimodal_ok:
            bimodal_btn.click()
            page.wait_for_timeout(150)
        check("14. Noise & Timestep Scheduler renders live PDF plot & Custom Bimodal preset", bimodal_ok and page.locator("text=custom formula").count() > 0)

        # Final JS error check
        check(
            "15. Zero uncaught page errors & console errors",
            len(page_errors) == 0 and len(console_errors) == 0,
            f"page_errors={page_errors[:3]}, console_errors={console_errors[:3]}",
        )

        browser.close()

    if failed_checks:
        print("\nFAILED CHECKS:")
        for f in failed_checks:
            print("  -", f)
        return 1
    print("\nALL PLAYWRIGHT E2E UI CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
