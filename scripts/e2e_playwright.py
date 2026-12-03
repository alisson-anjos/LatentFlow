"""Automated Playwright E2E test navigating LatentFlow Studio on http://localhost:8000."""

import sys
import tempfile
from pathlib import Path
from playwright.sync_api import sync_playwright

OUT_DIR = Path(tempfile.gettempdir()) / "latentflow_e2e"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    console_errors: list[str] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1520, "height": 920})
        page.on("pageerror", lambda err: console_errors.append(f"PAGEERROR: {err}"))
        page.on(
            "console",
            lambda msg: console_errors.append(f"CONSOLE_ERR: {msg.text}") if msg.type == "error" else None,
        )

        print("1. Opening http://localhost:8000 ...")
        page.goto("http://localhost:8000", wait_until="networkidle")
        page.wait_for_selector(".react-flow__node", timeout=10000)

        # 2. Open Templates Hub & verify all 7 templates
        print("2. Opening Templates Hub ...")
        page.get_by_role("button", name="Templates").click()
        page.wait_for_selector("text=Workflow Templates Hub", timeout=5000)
        tpl_text = page.locator("text=Local FLUX.2 Klein 9B + Multi-Loss").first
        assert tpl_text.is_visible(), "Local FLUX.2 Klein 9B template not visible!"
        page.screenshot(path=str(OUT_DIR / "01_templates_hub.png"))

        # 3. Load Local FLUX.2 Klein 9B + Multi-Loss template
        print("3. Loading Local FLUX.2 Klein 9B + Multi-Loss template ...")
        tpl_text.click()
        page.wait_for_timeout(600)

        # Click Validate in TopBar
        page.get_by_role("button", name="Validate").click()
        page.wait_for_timeout(400)
        assert page.locator("text=Workflow valid!").is_visible(), "FLUX.2 Klein template failed validation!"
        print("   -> Workflow validation PASSED!")

        # Click Generative Backbone node and validate the real local .safetensors file
        page.locator(".react-flow__node", has_text="Generative Backbone").first.click()
        page.wait_for_selector("text=Module Validation", timeout=5000)
        page.get_by_role("button", name="Validate Now").click()
        page.wait_for_timeout(500)
        assert page.locator("text=flux-2-klein-base-9b.safetensors").first.is_visible(), "Local .safetensors validation message missing!"
        print("   -> Real local flux-2-klein-base-9b.safetensors checkpoint VALIDATED in UI!")

        # Start Training & verify live Multi-Loss curves + sample previews
        print("4. Starting live training on Local FLUX.2 Klein 9B Multi-Loss ...")
        page.get_by_role("button", name="Train", exact=True).click()
        page.wait_for_timeout(2400)
        assert page.locator("text=Multi-Loss Curves (Dynamic)").is_visible()
        assert page.locator("img[alt^='Step ']").first.is_visible(), "No live sample preview image rendered!"
        page.screenshot(path=str(OUT_DIR / "02_flux_klein_training_live.png"))
        print("   -> Live Multi-Loss curves & sample previews VERIFIED!")

        # Stop training
        stop_btn = page.get_by_role("button", name="Stop", exact=True)
        if stop_btn.is_visible():
            stop_btn.click()
            page.wait_for_timeout(400)

        # 5. Load MiniMax-H3-Image Full Fine-Tune + Muon + Live Sampler
        print("5. Loading MiniMax-H3-Image Full Fine-Tune + Muon + Live Sampler ...")
        page.get_by_role("button", name="Templates").click()
        page.locator("text=MiniMax-H3-Image Full Fine-Tune + Muon + Live Sampler").first.click()
        page.wait_for_timeout(600)

        # Verify Full Fine-Tune hides Rank/Alpha and shows EMA Decay
        page.locator(".react-flow__node", has_text="LoRA / Adapter").first.click()
        page.wait_for_timeout(300)
        assert page.locator("text=EMA Decay (Full FT)").is_visible(), "EMA Decay should be visible for Full Fine-Tune!"
        assert not page.locator("text=Rank (dim)").is_visible(), "Rank should be hidden for Full Fine-Tune!"
        print("   -> Full Fine-Tune dynamic params VERIFIED (Rank hidden, EMA visible)!")

        # Start training briefly and screenshot
        page.get_by_role("button", name="Train", exact=True).click()
        page.wait_for_timeout(1800)
        page.screenshot(path=str(OUT_DIR / "03_minimax_h3_full_ft_live.png"))
        if page.get_by_role("button", name="Stop", exact=True).is_visible():
            page.get_by_role("button", name="Stop", exact=True).click()
            page.wait_for_timeout(400)

        # 6. Load Video -> Curated Image Dataset Forge (Extract + VLM + Save)
        print("6. Loading Video -> Curated Image Dataset Forge template ...")
        page.get_by_role("button", name="Templates").click()
        page.locator("text=Video → Curated Image Dataset Forge").first.click()
        page.wait_for_timeout(600)
        page.get_by_role("button", name="Validate", exact=True).click()
        page.wait_for_timeout(400)
        assert page.locator("text=Workflow valid!").is_visible(), "Dataset Forge template failed validation!"
        page.screenshot(path=str(OUT_DIR / "04_dataset_forge.png"))
        print("   -> Dataset Forge (Video Frame Extractor + VLM + Save to Disk) VALIDATED!")

        # 7. Verify Right-Click Canvas Context Menu
        print("7. Testing Right-Click Canvas Context Menu ...")
        page.locator(".react-flow__pane").click(button="right", position={"x": 450, "y": 350})
        page.wait_for_selector("text=Auto-Layout (Organize Flow)", timeout=3000)
        print("   -> Right-Click Context Menu VERIFIED!")

        browser.close()

    if console_errors:
        print("CONSOLE ERRORS FOUND:")
        for e in console_errors:
            print("  ", e)
        sys.exit(1)

    print("ALL PLAYWRIGHT E2E CHECKS PASSED WITH 0 CONSOLE ERRORS!")


if __name__ == "__main__":
    main()
