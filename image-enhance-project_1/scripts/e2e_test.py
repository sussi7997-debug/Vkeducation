import sys, time, json
from playwright.sync_api import sync_playwright

URL = "http://127.0.0.1:8791/index.html"
FILE = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/project/test-assets/sample.jpg"

console_errors = []

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page()
    page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
    page.on("pageerror", lambda err: console_errors.append(f"PAGEERROR: {err}"))

    page.goto(URL)
    page.wait_for_timeout(400)

    file_input = page.locator("#fileInput")
    t0 = time.time()
    file_input.set_input_files(FILE)

    page.wait_for_selector("#downloadBtn:not([disabled])", timeout=35000)
    elapsed = time.time() - t0

    status_text = page.locator("#statusText").inner_text()
    timing_text = page.locator("#timing").inner_text()
    params_html = page.locator("#params").inner_html()
    engine_badge = page.locator("#engineBadge").inner_text()

    after_src = page.locator("#afterBox img").get_attribute("src")
    before_src = page.locator("#beforeBox img").get_attribute("src")

    page.screenshot(path="/home/claude/project/test-assets/screenshot.png", full_page=True)

    print("STATUS:", status_text)
    print("TIMING:", timing_text)
    print("ENGINE:", engine_badge)
    print("WALL_TIME_S:", round(elapsed, 2))
    print("AFTER_SRC_OK:", bool(after_src and after_src.startswith("blob:")))
    print("PARAMS_HTML:", params_html.replace("\n", " ")[:400])
    print("CONSOLE_ERRORS:", console_errors)

    browser.close()
