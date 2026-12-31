"""Check browser inference, input handling and screenshots from the project root."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

with sync_playwright() as driver:
    browser = driver.chromium.launch()
    page = browser.new_page(viewport={"width": 1320, "height": 1000})
    page.goto(Path("index.html").resolve().as_uri())
    page.click("#predict")
    assert page.inner_text("#error")
    reference = json.loads(Path("reference.json").read_text())
    probs = page.evaluate("digitModel.examples.map(classify)")
    error = max(abs(x-y) for a, b in zip(reference, probs) for x, y in zip(a, b))
    print("Maximum probability difference", error)
    assert error < 1e-5
    for digit in range(10):
        page.locator("#choices button").nth(digit).click()
        assert page.inner_text("#digit") == str(digit)
    page.locator("#choices button").nth(7).click()
    page.mouse.move(0, 0)
    page.screenshot(path="docs/desktop.png", full_page=True)
    page.click("#clear")
    rect = page.locator("#pad").bounding_box()
    page.mouse.move(rect["x"] + 80, rect["y"] + 68)
    page.mouse.down()
    page.mouse.move(rect["x"] + 271, rect["y"] + 68, steps=12)
    page.mouse.move(rect["x"] + 145, rect["y"] + 295, steps=12)
    page.mouse.up()
    page.click("#predict")
    print("Drawn seven:", page.inner_text("#digit"))
    assert page.inner_text("#digit") == "7"
    page.set_input_files("#file", "seven.png")
    page.wait_for_function("document.querySelector('#digit').textContent === '7'")
    page.set_input_files("#file", {"name":"bad.png", "mimeType":"image/png", "buffer":b'bad'})
    page.wait_for_function("document.querySelector('#error').textContent.length > 0")
    page.set_viewport_size({"width": 375, "height": 812})
    page.locator("#choices button").nth(3).click()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.screenshot(path="docs/mobile.png", full_page=True)
    browser.close()
    print("Browser checks passed")
