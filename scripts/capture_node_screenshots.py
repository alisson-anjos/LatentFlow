#!/usr/bin/env python3
"""Capture every registered node from a running, built LatentFlow Studio."""

import argparse
import re
from pathlib import Path

from playwright.sync_api import sync_playwright


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path, default=Path("docs_site/node-screenshots"))
    args = parser.parse_args()
    url = args.url.rstrip("/")
    args.output.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": 1400, "height": 1000}, device_scale_factor=2, locale="en-US")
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
        for spec in sorted(specs, key=lambda spec: spec["type"]):
            node_type = spec["type"]
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", node_type):
                raise ValueError(f"Unsupported node type for screenshot filename: {node_type!r}")
            row["graph"]["nodes"] = [{
                "id": "node-docs-capture", "kind": "latentNode", "specType": node_type,
                "position": {"x": 180, "y": 120},
                "params": {param["name"]: param["default"] for param in spec["params"]},
            }]
            page.goto(url, wait_until="domcontentloaded")
            node = page.locator('.react-flow__node[data-id="node-docs-capture"]')
            node.wait_for(state="visible")
            node.evaluate("""async (node) => {
                await document.fonts.ready;
                await Promise.all([...node.querySelectorAll('img')].map(img => img.decode().catch(() => {})));
            }""")
            node.screenshot(path=args.output / f"{node_type}.png", animations="disabled")
        print(f"Captured {len(specs)} nodes in {args.output}")


if __name__ == "__main__":
    main()
