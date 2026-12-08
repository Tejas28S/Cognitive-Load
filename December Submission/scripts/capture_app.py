"""Capture application screenshots for the user manual (Appendix B), the slides and the poster.
Requires the demo to be running (scripts/demo_up.ps1).  Output: assets/screenshots/*.png
    python scripts/capture_app.py [--base http://127.0.0.1:5173]
"""
import argparse, glob, os, urllib.request
from playwright.sync_api import sync_playwright

SUB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(SUB, "assets", "screenshots")


def chromium_path():
    """Use the newest cached Playwright Chromium (avoids a download when the pip build expects a newer one)."""
    c = sorted(glob.glob(os.path.join(os.environ.get("LOCALAPPDATA", ""), "ms-playwright", "chromium-*", "*", "chrome.exe")))
    return c[-1] if c else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--base", default="http://127.0.0.1:5173")
    a = ap.parse_args(); B = a.base
    os.makedirs(OUT, exist_ok=True)
    tpl = os.path.join(SUB, "work", "upload_template.csv")
    urllib.request.urlretrieve("http://127.0.0.1:8000/api/predict/upload/template", tpl)
    errors = []
    with sync_playwright() as p:
        br = p.chromium.launch(executable_path=chromium_path())
        pg = br.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1.5)
        pg.on("console", lambda m: errors.append(f"{pg.url}: {m.text}") if m.type == "error" else None)

        def shot(name, full=False):
            pg.wait_for_timeout(1200)
            pg.screenshot(path=os.path.join(OUT, f"{name}.png"), full_page=full)
            print("saved", name)

        for route, name in [("/", "01_home"), ("/dashboard", "02_dashboard"), ("/methodology", "03_methodology"),
                            ("/insights", "07_insights"), ("/evaluation", "08_evaluation")]:
            pg.goto(B + route, wait_until="networkidle"); shot(name)

        # live prediction: pick defaults, run the forward pass
        pg.goto(B + "/live", wait_until="networkidle"); shot("04a_live_before")
        pg.locator("button.btn-solid").first.click()
        pg.wait_for_timeout(2500); shot("04b_live_result")
        pg.mouse.wheel(0, 700); shot("04c_live_report")

        # session trend
        pg.goto(B + "/session", wait_until="networkidle")
        btn = pg.locator("main button.btn").first
        btn.click(); pg.wait_for_timeout(9000); shot("05_session")

        # upload
        pg.goto(B + "/upload", wait_until="networkidle"); shot("06a_upload")
        pg.locator('input[type="file"]').first.set_input_files(tpl)
        pg.locator("button.btn-solid", has_text="").filter(has_not_text="Feature CSV").last.click()
        pg.wait_for_timeout(4000); pg.mouse.wheel(0, 500); shot("06b_upload_result")
        br.close()
    print("console errors:", len(errors))
    for e in errors[:10]: print("  ", e)


if __name__ == "__main__":
    main()
