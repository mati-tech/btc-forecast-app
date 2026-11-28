"""Open the web app in Chromium and save screenshots (used by CI). Usage: python screenshots.py URL OUT_DIR"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

url, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
shots = [("desktop", {"width": 1366, "height": 2300}, 1), ("phone", {"width": 390, "height": 2600}, 2)]

with sync_playwright() as p:
    browser = p.chromium.launch(args=["--use-gl=swiftshader", "--enable-unsafe-swiftshader"])
    for name, size, scale in shots:
        page = browser.new_page(viewport=size, device_scale_factor=scale)
        logs = []
        page.on("console", lambda m, logs=logs: logs.append(f"{m.type}: {m.text}"))
        page.goto(url, wait_until="networkidle", timeout=120_000)
        page.wait_for_timeout(12_000)
        page.screenshot(path=str(out / f"{name}.png"))
        if name == "desktop":  # open the 1-day detail view (the "1D" button of the horizon selector)
            page.mouse.click(279, 245)
            page.wait_for_timeout(4_000)
            page.screenshot(path=str(out / "desktop-1d.png"))
        (out / f"{name}-console.txt").write_text("\n".join(logs))
        page.close()
    browser.close()
print("screenshots saved to", out)
