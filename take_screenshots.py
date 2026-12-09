"""
take_screenshots.py - captures the report screenshots automatically.

Starts the Streamlit app, drives it in a headless Chromium browser (types the test questions,
opens the retrieval trace, switches to the prediction view, presses Predict) and saves every
screenshot to report_screenshots/.

One-time setup (in the project folder, venv active):
    pip install playwright
    python -m playwright install chromium
Run:
    python take_screenshots.py
"""
import os
import subprocess
import sys
import time
import urllib.request

from playwright.sync_api import sync_playwright

PORT = 8599
URL = f"http://localhost:{PORT}"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "report_screenshots")
os.makedirs(OUT, exist_ok=True)
VIEW = {"width": 1500, "height": 1300}
WAIT = 300_000  # ms: the first question loads the embedding model and calls two LLMs


def start_app():
    proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app.py", "--server.headless", "true",
                             "--server.port", str(PORT), "--browser.gatherUsageStats", "false"],
                            cwd=os.path.dirname(os.path.abspath(__file__)),
                            stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    for _ in range(120):
        try:
            urllib.request.urlopen(URL, timeout=2)
            return proc
        except Exception:
            time.sleep(1)
    proc.kill()
    raise RuntimeError("Streamlit did not start on port %d" % PORT)


def idle(page, extra=1.5):
    """Wait until Streamlit has finished running (no spinner, no 'running' status)."""
    time.sleep(1.0)
    page.wait_for_function(
        """() => !document.querySelector('[data-testid="stSpinner"]') &&
                 !document.querySelector('[data-testid="stStatusWidget"] [aria-label*="Running" i]')""",
        timeout=WAIT)
    time.sleep(extra)


def ask(page, text, wait_for_chat=True):
    n = page.locator('[data-testid="stChatMessage"]').count()
    box = page.locator('[data-testid="stChatInputTextArea"], [data-testid="stChatInput"] textarea').first
    box.click()
    box.fill(text)
    box.press("Enter")
    if wait_for_chat:
        page.wait_for_function(f"document.querySelectorAll('[data-testid=\"stChatMessage\"]').length >= {n + 2}",
                               timeout=WAIT)
    idle(page)


def show_last(page, n=1):
    """Scroll so that the n-th last chat message is at the top of the screen."""
    msgs = page.locator('[data-testid="stChatMessage"]')
    msgs.nth(msgs.count() - n).evaluate("e => e.scrollIntoView({block: 'start'})")
    time.sleep(1)


def to_top(page, text):
    """Scroll so that the element with this text is at the top of the screen."""
    page.get_by_text(text).first.evaluate("e => e.scrollIntoView({block: 'start'})")
    time.sleep(1.5)


def shot(page, name, locator=None):
    path = os.path.join(OUT, name)
    if locator is not None:
        locator.scroll_into_view_if_needed()
        locator.screenshot(path=path)
    else:
        page.screenshot(path=path)
    print("saved", path)


def main():
    proc = start_app()
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="msedge")  # uses the installed Microsoft Edge
            page = browser.new_page(viewport=VIEW, device_scale_factor=1.5)
            page.goto(URL)
            page.wait_for_selector('[data-testid="stChatInput"]', timeout=WAIT)
            idle(page)

            # 1) grounded answer, two models side by side
            ask(page, "How many wins did Hamilton have at Silverstone before 2020?")
            last = page.locator('[data-testid="stChatMessage"]').last
            shot(page, "01_chat_two_models.png", last)

            # 2) retrieval trace (intent, entities, Cypher, params, rows, subgraph, node/edge tables)
            last.get_by_text("Retrieval trace").click()
            time.sleep(6)  # let the subgraph drawing settle
            shot(page, "02_retrieval_trace.png", last)
            last.get_by_text("Retrieval trace").click()  # close it again
            idle(page)

            # 3) follow-up + entity cache in the sidebar
            ask(page, "What about Verstappen?")
            show_last(page, 2)
            shot(page, "03_followup_entity_cache.png")

            # 4) ambiguous name -> clarifying question in the same thread
            ask(page, "How many races did Schumacher win?")
            ask(page, "Michael")
            show_last(page, 4)  # question, clarification, reply, answer
            shot(page, "04_clarification.png")

            # 5) out-of-domain refusal, no trace
            ask(page, "What's the weather in Cairo?")
            show_last(page, 2)
            shot(page, "05_out_of_scope_refusal.png")

            # 6) chat -> prediction view, fields pre-filled (message values black, defaults gray)
            ask(page, "Predict Norris at the 2024 Miami Grand Prix from P2", wait_for_chat=False)
            page.wait_for_selector("text=Podium prediction", timeout=WAIT)
            idle(page)
            shot(page, "06_prediction_prefilled.png")

            # 7) predict -> probability, class, actual finish, SHAP plot beside the explanation
            page.get_by_role("button", name="Predict").click()
            page.wait_for_selector("text=Podium probability", timeout=WAIT)
            idle(page, extra=3)
            to_top(page, "Podium probability")
            shot(page, "07_prediction_result_shap.png")

            # 8) manual input: empty fields are refused
            page.get_by_text("Enter all features manually").click()
            idle(page)
            page.get_by_role("button", name="Predict").click()
            page.wait_for_selector("text=Cannot predict", timeout=WAIT)
            idle(page)
            to_top(page, "Cannot predict")
            shot(page, "08_validation_missing.png")

            # 9) out-of-range value is refused
            page.get_by_text("Pre-filled from the data (edit any value)").click()
            idle(page)
            grid = page.locator('[data-testid="stNumberInput"] input').first
            grid.fill("40")
            grid.press("Tab")
            idle(page)
            page.get_by_role("button", name="Predict").click()
            page.wait_for_selector("text=outside the valid range", timeout=WAIT)
            idle(page)
            to_top(page, "Predict")
            shot(page, "09_validation_out_of_range.png")

            browser.close()
    finally:
        proc.kill()
    print(f"\nDone: screenshots in {OUT}")


if __name__ == "__main__":
    main()
