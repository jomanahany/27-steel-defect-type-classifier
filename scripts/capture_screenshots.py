"""Capture the README/UI_REDESIGN screenshots from the RUNNING app into docs/screenshots.

Usage (app already running): .venv\\Scripts\\python scripts\\capture_screenshots.py [--url http://localhost:8502]
Requirements: requirements-dev.txt (playwright) and Microsoft Edge.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "screenshots"
PAGES = {"Overview": "overview", "Prediction studio": "prediction_studio", "Batch queue": "batch_queue",
         "AI insights": "ai_insights", "Model performance": "model_performance", "Quality insights": "quality_insights"}


def settle(page, extra=2.5):
    time.sleep(0.6)
    for _ in range(160):
        if not page.locator('[data-testid="stStatusWidget"], [data-testid="stSpinner"]').count():
            break
        time.sleep(0.25)
    time.sleep(extra)


def capture(browser, url, width, height, scale, suffix, pages):
    page = browser.new_context(viewport={"width": width, "height": height}, device_scale_factor=scale).new_page()
    page.goto(url, wait_until="networkidle")
    page.get_by_role("heading", name="SteelVision").first.wait_for(timeout=90000)
    settle(page, 4)
    for label in pages:
        if label != "Overview":
            expand = page.locator('[data-testid="stExpandSidebarButton"]')
            if width < 800 and expand.count():
                expand.first.click(); time.sleep(0.6)
            page.locator('[data-testid="stSidebar"] [data-testid="stRadioOption"]').filter(has_text=label).click()
            settle(page)
            if width < 800:
                page.locator('[data-testid="stSidebarCollapseButton"] button').first.click(force=True); time.sleep(0.6)
        if label == "Prediction studio":
            page.get_by_role("combobox", name="Start from example plate").click()
            page.get_by_role("option").filter(has_text="P003").first.click(); settle(page)
            page.get_by_role("button", name="Classify defect").click(); settle(page)
        full = page.evaluate("document.querySelector('[data-testid=stMain]').scrollHeight")
        page.mouse.move(width - 5, height // 2)
        page.screenshot(path=OUT / f"{PAGES[label]}{suffix}.png")
        if not suffix:
            if label == "Model performance":  # also used on slide 3 of the demo video
                chart = page.locator('[data-testid="stVegaLiteChart"]').nth(2)
                chart.scroll_into_view_if_needed(); time.sleep(1.5)
                chart.screenshot(path=ROOT / "reports" / "demo" / "assets" / "confusion_app.png")
            page.set_viewport_size({"width": width, "height": full + 10}); time.sleep(2)
            page.screenshot(path=OUT / f"{PAGES[label]}_full.png")
            page.set_viewport_size({"width": width, "height": height}); time.sleep(0.5)
    page.context.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--url", default="http://localhost:8502")
    url = ap.parse_args().url
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        b = pw.chromium.launch(channel="msedge", headless=True)
        capture(b, url, 1440, 900, 2, "", list(PAGES))
        capture(b, url, 390, 844, 2, "_phone", ["Overview", "Prediction studio"])
        capture(b, url, 820, 1180, 2, "_tablet", ["Overview"])
        b.close()
    for f in sorted(OUT.glob("*.png")):
        print(f.name, f"{f.stat().st_size / 1e6:.2f} MB")
