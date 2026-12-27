"""Capture full-page screenshots of every DerivaQuant page with a headless browser.

Usage:  streamlit run app.py &   then   python scripts/take_screenshots.py [base_url] [out_dir]
Requires: pip install playwright && playwright install chromium (or a local Chrome).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8501"
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "docs/screenshots")
PAGES = [("01_overview", ""), ("02_options_pricing", "pricing"), ("03_model_comparison", "models"),
         ("04_monte_carlo_lab", "monte-carlo"), ("05_greeks_analysis", "greeks"), ("06_implied_volatility", "implied-vol"),
         ("07_portfolio_risk", "risk"), ("08_delta_hedging", "hedging"), ("10_methodology", "methodology")]
# Extra shots: (file name, url path, tab label to click)
TABS = [("06b_volatility_surface", "implied-vol", "tab:Smile, skew & surface"),
        ("04b_variance_reduction", "monte-carlo", "tab:Variance reduction"),
        ("07b_var_expected_shortfall", "risk", "tab:Value at Risk & Expected Shortfall"),
        ("08b_hedge_pnl_distribution", "hedging", "tab:P&L distribution"),
        ("09_market_data", "market-data", "text:Synthetic sample")]  # Yahoo may be unreachable
CHROME = ["/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser"]


def wait_idle(page, timeout=90):
    """Wait until Streamlit finishes running the script (no 'running' indicator)."""
    t0 = time.time()
    page.wait_for_selector('[data-testid="stAppViewContainer"]', timeout=timeout * 1000)
    time.sleep(1.5)
    while time.time() - t0 < timeout:
        running = page.query_selector('[data-testid="stStatusWidget"]')
        if not running or not running.is_visible():
            break
        time.sleep(0.5)
    time.sleep(2.0)  # let Plotly finish drawing


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    problems = []
    with sync_playwright() as p:
        exe = next((c for c in CHROME if Path(c).exists()), None)
        browser = p.chromium.launch(executable_path=exe, args=["--no-sandbox"]) if exe else p.chromium.launch()
        page = browser.new_page(viewport={"width": 1600, "height": 1000}, device_scale_factor=1)
        jobs = [(n, pth, None) for n, pth in PAGES] + TABS
        for name, path, tab in sorted(jobs):
            page.goto(f"{BASE}/{path}", wait_until="networkidle")
            wait_idle(page)
            if tab:
                kind, label = tab.split(":", 1)
                target = page.get_by_role("tab", name=label) if kind == "tab" else page.get_by_text(label, exact=True)
                target.first.click()
                wait_idle(page)
            errs = page.query_selector_all('[data-testid="stException"]')
            if errs:
                problems.append(f"{name}: {len(errs)} exception block(s)")
            height = page.evaluate("""() => {
                const m = document.querySelector('section.stMain, [data-testid="stMain"], section.main');
                return m ? m.scrollHeight : document.body.scrollHeight; }""")
            page.set_viewport_size({"width": 1600, "height": min(max(1000, int(height) + 40), 9000)})
            time.sleep(2.5)
            page.screenshot(path=str(OUT / f"{name}.png"), full_page=True)
            page.set_viewport_size({"width": 1600, "height": 1000})
            print(f"saved {name}.png ({height}px)")
        browser.close()
    if problems:
        print("PROBLEMS:", *problems, sep="\n  ")
        return 1
    print("No exceptions on any page.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
