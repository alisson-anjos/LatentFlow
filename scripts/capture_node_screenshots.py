#!/usr/bin/env python3
"""Capture every registered node from a running, built LatentFlow Studio."""

import argparse
import math
import re
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


VIEWPORT = {"width": 1500, "height": 1200}
PADDING = 14


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path, default=Path("docs_site/node-screenshots"))
    args = parser.parse_args()
    url = args.url.rstrip("/")
    args.output.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport=VIEWPORT, device_scale_factor=2, locale="en-US", reduced_motion="reduce")
        page.add_init_script("""(() => {
            localStorage.removeItem('latentflow_workspace_v1');
            localStorage.setItem('latentflow_studio_settings_v1', JSON.stringify({
                animationMode: 'off', nodeVisualMode: 'artwork', canvasBg: 'none',
                showPalette: false, showMinimap: false,
            }));
        })()""")
        response = page.request.get(f"{url}/api/nodes")
        assert response.ok, f"Could not load the node registry: HTTP {response.status}"
        specs = response.json()
        assert specs, "The node registry is empty"
        row = {
            "tab_id": "node_docs", "name": "Node Reference", "modality": "image", "is_active": True,
            "graph": {"nodes": [], "edges": []},
        }

        # Render the app's real node in an isolated browser workspace. Block autosave
        # so a capture cannot change the Studio's existing workflows or settings.
        page.route("**/api/workspaces", lambda route: route.fulfill(
            json=[row] if route.request.method == "GET" else {},
        ))
        page.route("**/api/runs", lambda route: route.fulfill(json={}))
        for spec in sorted(specs, key=lambda spec: spec["type"]):
            node_type = spec["type"]
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", node_type):
                raise ValueError(f"Unsupported node type for screenshot filename: {node_type!r}")
            capture_id = f"node-docs-{node_type}"
            row["graph"]["nodes"] = [{
                "id": capture_id, "kind": "latentNode", "specType": node_type,
                "position": {"x": 0, "y": 0},
                "params": {param["name"]: param["default"] for param in spec["params"]},
            }]
            page.goto(url, wait_until="domcontentloaded")
            # Use a fixed canvas scale so React Flow's delayed fitView cannot move
            # the card between measuring its handles and taking the screenshot.
            page.add_style_tag(content=".react-flow__viewport { transform: translate(96px, 72px) scale(1) !important; }")
            node = page.locator(f'.react-flow__node[data-id="{capture_id}"]')
            node.wait_for(state="visible")
            if node_type != "reroute":
                expect(node.get_by_text(spec["title"], exact=True).first).to_be_visible()
            bounds = node.evaluate("""async (node) => {
                await document.fonts.ready;
                await Promise.all([...node.querySelectorAll('img')].map(img => img.decode().catch(() => {})));
                const boxes = [node, ...node.querySelectorAll('.react-flow__handle')]
                    .map(element => element.getBoundingClientRect());
                return {
                    left: Math.min(...boxes.map(box => box.left)),
                    top: Math.min(...boxes.map(box => box.top)),
                    right: Math.max(...boxes.map(box => box.right)),
                    bottom: Math.max(...boxes.map(box => box.bottom)),
                };
            }""")
            x, y = math.floor(bounds["left"]) - PADDING, math.floor(bounds["top"]) - PADDING
            right, bottom = math.ceil(bounds["right"]) + PADDING, math.ceil(bounds["bottom"]) + PADDING
            if not (0 <= x < right <= VIEWPORT["width"] and 0 <= y < bottom <= VIEWPORT["height"]):
                raise RuntimeError(f"{node_type}: screenshot would be clipped: {bounds}")
            page.screenshot(path=args.output / f"{node_type}.png", animations="disabled",
                            clip={"x": x, "y": y, "width": right - x, "height": bottom - y})
        print(f"Captured {len(specs)} nodes in {args.output}")


if __name__ == "__main__":
    main()
