"""
Headless Chromium keep-alive script for the Streamlit Community Cloud app.

Unlike a plain HTTP GET (which never executes JavaScript or opens Streamlit's
WebSocket), this script opens the site in headless Chromium via Playwright,
clicks the wake-up button if the app is sleeping, and waits until the live
app container renders so Streamlit Cloud counts it as real user activity.
"""

import sys
import time
from playwright.sync_api import sync_playwright

URL = "https://21cmvision.streamlit.app/"
TIMEOUT_SECONDS = 120
POLL_INTERVAL_SECONDS = 2
KEEPALIVE_HOLD_SECONDS = 5

WAKEUP_SELECTORS = (
    'button:has-text("Yes, get this app back up")',
    '[data-testid="wakeup-button-viewer"]',
    'button:has-text("get this app back up")',
)


def _iter_contexts(page):
    """Yield the top-level page followed by any embedded iframes."""
    yield page
    for frame in page.frames:
        if frame != page.main_frame:
            yield frame


def find_app_ready(page) -> bool:
    """Return True once the Streamlit app UI is visibly rendered."""
    for ctx in _iter_contexts(page):
        try:
            if ctx.locator('[data-testid="stAppViewContainer"]').first.is_visible():
                return True
        except Exception:
            pass
        try:
            if ctx.get_by_text("The Global 21 cm Signal").first.is_visible():
                return True
        except Exception:
            pass
    return False


def click_wakeup_if_asleep(page) -> bool:
    """Click Streamlit's sleep-screen wake-up button if present in any frame."""
    for ctx in _iter_contexts(page):
        for selector in WAKEUP_SELECTORS:
            try:
                btn = ctx.locator(selector).first
                if btn.is_visible():
                    btn.click(timeout=5000)
                    return True
            except Exception:
                continue
    return False


def main() -> int:
    clicked_wakeup = False
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            context = browser.new_context(viewport={"width": 1280, "height": 800})
            page = context.new_page()
            print(f"Navigating to {URL} ...")
            page.goto(URL, wait_until="domcontentloaded", timeout=60000)

            deadline = time.monotonic() + TIMEOUT_SECONDS
            while time.monotonic() < deadline:
                if find_app_ready(page):
                    print(
                        f"App is live and rendered! Holding session open for "
                        f"{KEEPALIVE_HOLD_SECONDS}s..."
                    )
                    time.sleep(KEEPALIVE_HOLD_SECONDS)
                    print("Keep-alive succeeded.")
                    return 0

                if not clicked_wakeup and click_wakeup_if_asleep(page):
                    clicked_wakeup = True
                    print("App was asleep — clicked wake-up button; waiting for startup...")

                time.sleep(POLL_INTERVAL_SECONDS)

            # Timeout diagnostics
            print(f"ERROR: App did not become ready within {TIMEOUT_SECONDS}s.", file=sys.stderr)
            print(f"Final URL: {page.url}", file=sys.stderr)
            try:
                print(f"Title: {page.title()}", file=sys.stderr)
            except Exception:
                pass
            for i, ctx in enumerate(_iter_contexts(page)):
                try:
                    snippet = ctx.locator("body").inner_text(timeout=3000).strip().replace("\n", " ")[:300]
                    if snippet:
                        print(f"Frame[{i}] text: {snippet}", file=sys.stderr)
                except Exception:
                    pass
            return 1
        finally:
            browser.close()


if __name__ == "__main__":
    sys.exit(main())
