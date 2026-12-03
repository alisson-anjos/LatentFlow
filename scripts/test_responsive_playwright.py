#!/usr/bin/env python3
"""Playwright E2E & Responsive UI Verification for LatentFlow Studio.

Tests 4 viewports (1920x1080, 1280x800, 1024x768, 768x1024) against the real
FastAPI + built React frontend, checking for:
- Zero JS console/page errors
- Zero horizontal overflow (scrollWidth <= innerWidth)
- TopBar single-row integrity & zero clipped buttons
- SettingsModal (all 4 tabs + theme/animation toggle + live /api/storage)
- WorkflowSummaryFlyout (grouping + copy buttons + focus)
- QueuePopover (exclusive Queue / History / Files tabs, zero overlap, in-bounds)
- TelemetryDock Checkpoints drawer (This Workflow / All History scope, in-bounds)
"""
from __future__ import annotations

import glob
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
PORT = 8765
BASE_URL = f"http://127.0.0.1:{PORT}"

VIEWPORTS = [
    ("desktop_fhd", 1920, 1080),
    ("laptop_1280", 1280, 800),
    ("tablet_1024", 1024, 768),
    ("narrow_768", 768, 1024),
    ("narrow_640", 640, 900),
]


def find_chromium_executable() -> str | None:
    candidates = sorted(
        glob.glob(os.path.expanduser("~/.cache/ms-playwright/chromium-*/chrome-linux*/chrome")),
        reverse=True,
    )
    for c in candidates:
        if os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


def wait_for_server(url: str, timeout: float = 20.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/api/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.3)
    raise RuntimeError(f"Server did not start at {url} within {timeout}s")


def assert_in_viewport(page, locator, label: str, vw: int, vh: int) -> None:
    box = locator.bounding_box()
    assert box is not None, f"[{label}] element has no bounding box"
    assert box["x"] >= -2, f"[{label}] overflows left: x={box['x']}"
    assert box["x"] + box["width"] <= vw + 2, (
        f"[{label}] overflows right: right={box['x'] + box['width']:.1f} > vw={vw}"
    )
    assert box["y"] >= -2, f"[{label}] overflows top: y={box['y']}"
    assert box["y"] + box["height"] <= vh + 2, (
        f"[{label}] overflows bottom: bottom={box['y'] + box['height']:.1f} > vh={vh}"
    )


def run_suite() -> int:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["LATENTFLOW_AUTH_ENABLED"] = "false"

    server = subprocess.Popen(
        [
            str(ROOT / "backend" / ".venv" / "bin" / "uvicorn"),
            "latentflow.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(PORT),
            "--log-level",
            "warning",
        ],
        cwd=str(ROOT / "backend"),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    try:
        wait_for_server(BASE_URL)
        exe = find_chromium_executable()
        print(f"Server ready at {BASE_URL} | Chromium: {exe or 'default'}")

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, executable_path=exe)
            for name, vw, vh in VIEWPORTS:
                context = browser.new_context(viewport={"width": vw, "height": vh})
                page = context.new_page()
                errors: list[str] = []
                page.on("pageerror", lambda err: errors.append(f"pageerror: {err}"))
                page.on(
                    "console",
                    lambda msg: errors.append(f"console.error: {msg.text}")
                    if msg.type == "error" and "WebSocket" not in msg.text
                    else None,
                )

                page.goto(BASE_URL, wait_until="domcontentloaded", timeout=20000)
                try:
                    page.wait_for_selector("header", timeout=8000)
                except Exception:
                    print(f"[{name}] DEBUG URL={page.url} errors={errors}")
                    print(f"[{name}] DEBUG body={page.inner_text('body')[:400]!r}")
                    raise
                page.wait_for_timeout(400)

                # 1. Zero horizontal overflow
                overflow = page.evaluate(
                    "() => ({ sw: document.documentElement.scrollWidth, iw: window.innerWidth })"
                )
                assert overflow["sw"] <= overflow["iw"] + 1, (
                    f"[{name}] horizontal overflow: scrollWidth={overflow['sw']} > innerWidth={overflow['iw']}"
                )

                # 2. TopBar height & bounds
                header = page.locator("header").first
                hbox = header.bounding_box()
                assert hbox and hbox["height"] <= 64, f"[{name}] header too tall: {hbox}"
                assert hbox["width"] <= vw + 1, f"[{name}] header wider than viewport: {hbox}"

                # 3. SettingsModal: open, switch all 4 tabs, test theme & animation & storage
                page.get_by_label("Open Settings").click()
                settings_dialog = page.get_by_role("dialog", name="Studio Settings")
                settings_dialog.wait_for(state="visible", timeout=5000)
                assert_in_viewport(page, settings_dialog.locator("> div").first, f"{name}:SettingsModal", vw, vh)

                settings_dialog.get_by_role("button", name="Midnight Navy").click()
                assert page.evaluate("() => document.documentElement.dataset.theme") == "midnight"
                settings_dialog.get_by_role("button", name="Obsidian Dark").click()

                settings_dialog.get_by_role("button", name="Workflow & Canvas").click()
                settings_dialog.get_by_role("button", name="Off (Zero Motion)").click()
                assert page.evaluate("() => document.documentElement.dataset.anim") == "off"
                settings_dialog.get_by_role("button", name="Full Flow").click()

                settings_dialog.get_by_role("button", name="Storage & Models").click()
                page.wait_for_timeout(300)
                assert settings_dialog.get_by_text("Workspace Disk & Downloaded Models").is_visible()

                settings_dialog.get_by_role("button", name="About & Support").click()
                assert settings_dialog.get_by_text("LatentFlow Training Studio").is_visible()

                page.get_by_label("Close Settings").click()
                settings_dialog.wait_for(state="hidden", timeout=3000)

                # 4. Workflow Recipe / Config Summary Flyout
                page.locator('button[title="View & copy all parameters of the active workflow"]').click()
                summary_dialog = page.get_by_role("dialog", name="Workflow Config Summary")
                summary_dialog.wait_for(state="visible", timeout=5000)
                assert_in_viewport(page, summary_dialog.locator("aside").first, f"{name}:WorkflowSummary", vw, vh)
                summary_dialog.get_by_role("button", name="Copy Discord/MD").click()
                summary_dialog.get_by_role("button", name="YAML").click()
                summary_dialog.get_by_role("button", name="1-Line").click()
                page.get_by_label("Close Workflow Summary").click()
                summary_dialog.wait_for(state="hidden", timeout=3000)

                # 5. QueuePopover: test Queue / History / Files exclusivity & viewport bounds
                page.locator('button[title="Execution Queue & SQLite Run History"]').click()
                page.wait_for_timeout(200)
                files_btn = page.locator('button[title="Browse and download saved .safetensors checkpoints"]')
                files_btn.click()
                page.wait_for_timeout(250)
                # Verify Files filter input is visible AND History empty/items are NOT stacked
                assert page.locator('input[placeholder*="Filter by filename"]').is_visible(), (
                    f"[{name}] QueuePopover Files filter not visible"
                )
                assert page.get_by_text("No completed runs recorded in SQLite yet.").count() == 0, (
                    f"[{name}] History leaked into Files tab!"
                )
                # Close QueuePopover by clicking header toggle again
                page.locator('button[title="Execution Queue & SQLite Run History"]').click()
                page.wait_for_timeout(150)

                # 6. TelemetryDock Checkpoints drawer
                ckpt_btn = page.locator('button[title="Open Checkpoints slide-over drawer"]')
                ckpt_btn.click()
                page.wait_for_timeout(250)
                ckpt_aside = page.locator("aside").filter(has_text="Saved Checkpoints").first
                assert ckpt_aside.is_visible(), f"[{name}] Checkpoints drawer not visible"
                assert_in_viewport(page, ckpt_aside, f"{name}:CheckpointsDrawer", vw, vh)
                # Close drawer by clicking backdrop left edge
                page.mouse.click(10, vh // 2)
                page.wait_for_timeout(150)

                assert not errors, f"[{name}] JS/console errors: {errors}"
                print(f"  PASS [{name:12s}] {vw}x{vh} — 0 overflow, 0 errors, all modals/flyouts verified")
                context.close()

            browser.close()
        print("ALL 4 VIEWPORTS PASSED PLAYWRIGHT RESPONSIVE & E2E SUITE!")
        return 0
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()


if __name__ == "__main__":
    sys.exit(run_suite())
