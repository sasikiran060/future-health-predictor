import json
import os
import re
import time
from pathlib import Path
from urllib.parse import urlparse

from playwright.sync_api import expect, sync_playwright

URL = os.environ.get("ANATOMY_TEST_URL", "http://127.0.0.1:18501")
EVIDENCE = Path(os.environ.get("ANATOMY_EVIDENCE", "browser-evidence"))
MODULES = [
    ("Heart", "Heart"), ("Brain", "Brain"), ("Lungs", "Lungs"),
    ("Liver", "Liver"), ("Kidney", "Kidneys"), ("Diabetes", "Pancreas"),
]


def atlas(page):
    return page.frame_locator('iframe[title$="anatomy_studio"]').first


def landing(page):
    page.goto(URL)
    expect(atlas(page).get_by_role("heading", name="Explore anatomy")).to_be_visible(timeout=30_000)


def ready(frame):
    expect(frame.locator('[data-model-ready="true"]')).to_have_count(1, timeout=30_000)


def test_webgl(browser):
    page = browser.new_page(viewport={"width": 1440, "height": 1080}, reduced_motion="reduce")
    errors, external = [], []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("request", lambda request: external.append(request.url)
            if urlparse(request.url).hostname != urlparse(URL).hostname else None)
    launch = time.perf_counter()
    landing(page)
    frame = atlas(page)
    ready(frame)
    ready_seconds = time.perf_counter() - launch
    canvas = frame.locator(".viewport canvas")
    box = canvas.bounding_box()
    page.screenshot(path=EVIDENCE / "landing.png", full_page=True)

    viewport = frame.locator(".viewport")
    expect(viewport).to_have_attribute("data-camera", re.compile(r"^-?\d"))
    initial = viewport.get_attribute("data-camera")
    x, y = box["x"] + box["width"] * .35, box["y"] + box["height"] * .55
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 86, y + 18, steps=12)
    page.mouse.up()
    expect(viewport).not_to_have_attribute("data-camera", initial)
    after_drag = viewport.get_attribute("data-camera")
    page.mouse.wheel(0, -300)
    expect(viewport).not_to_have_attribute("data-camera", after_drag)
    frame.get_by_role("button", name="Reset view").click()
    frame.locator(".stage").focus()
    frame.locator(".stage").press("ArrowLeft")
    frame.get_by_role("button", name="Reset view").click()

    # Select a real rendered mesh by raycasting pointer moves over the body.
    tooltip = frame.get_by_role("tooltip")
    found = False
    for y_fraction in (.28, .33, .37, .41, .45, .20, .49):
        for x_fraction in (.5, .53, .47, .56, .44):
            point = box["x"] + box["width"] * x_fraction, box["y"] + box["height"] * y_fraction
            page.mouse.move(*point)
            if tooltip.is_visible():
                organ = tooltip.inner_text()
                page.mouse.click(*point)
                expect(frame.get_by_text("Isolated view")).to_be_visible()
                assert organ in {label for _, label in MODULES}
                found = True
                break
        if found:
            break
    assert found, "Pointer motion never intersected an anatomical mesh"

    for module, label in MODULES:
        page.get_by_text("Population health", exact=True).first.click()
        frame = atlas(page)
        ready(frame)
        button = frame.get_by_role("button", name=label, exact=True)
        button.hover()
        expect(frame.get_by_role("tooltip")).to_have_text(label)
        button.click()
        expect(button).to_have_attribute("aria-pressed", "true")
        frame.get_by_role("button", name=f"Open {module.lower()} module").click()
        expect(page.get_by_role("heading", name=f"{module} education")).to_be_visible(timeout=15_000)
        ready(atlas(page))
        page.get_by_test_id("stMain").evaluate("(body) => body.scrollTop = 0")
        page.screenshot(path=EVIDENCE / f"{module.lower()}.png", full_page=True)
        if module == "Heart":
            controls = page.frame_locator('iframe[title$="anatomy_studio"]').nth(1)
            pressure = controls.get_by_role("slider", name="Resting systolic pressure")
            pressure.focus()
            pressure.press("End")
            expect(pressure).to_have_value("200")
            rate = controls.get_by_role("slider", name="Resting heart rate")
            bounds = rate.bounding_box()
            page.mouse.move(bounds["x"] + bounds["width"] * .22, bounds["y"] + bounds["height"] * .5)
            page.mouse.down()
            page.mouse.move(bounds["x"] + bounds["width"] * .72, bounds["y"] + bounds["height"] * .5, steps=8)
            page.mouse.up()
            assert int(rate.input_value()) > 90
            controls.get_by_text("Typical Angina", exact=True).click()
            controls.get_by_role("button", name="Apply to worksheet").click()
            controls.get_by_role("heading", name="Cardiovascular controls").scroll_into_view_if_needed()
            page.screenshot(path=EVIDENCE / "heart-controls.png", full_page=True)
            page.get_by_text("Worksheet vitals and accessible input controls").click()
            expect(page.get_by_text("200", exact=True).first).to_be_visible()
            page.get_by_role("button", name="Run educational simulation").click()
            expect(page.get_by_role("button", name="Download educational worksheet")).to_be_visible()

    page.get_by_text("Population health", exact=True).first.click()
    frame = atlas(page)
    ready(frame)
    frame.get_by_text("Labels and physiological illustrations").click()
    frame.get_by_role("textbox", name="Label for Heart").fill("Cardiac anatomy")
    expect(frame.locator(".organ-anchor")).to_have_text("Cardiac anatomy")
    frame.get_by_role("checkbox", name="Animate heart and lungs").check()
    pressure = frame.get_by_role("slider", name=re.compile("Illustrative systolic pressure"))
    pressure.press("End")
    expect(frame.get_by_role("meter")).to_have_attribute("value", "200")
    frame.get_by_role("button", name="Full screen").click()
    frame.get_by_role("button", name="Exit expanded view").click()
    page.screenshot(path=EVIDENCE / "anatomy-illustrations.png", full_page=True)
    page.get_by_text("CSC 533 data mining", exact=True).first.click()
    expect(page.get_by_role("heading", name="CSC 533 data mining")).to_be_visible()
    page.screenshot(path=EVIDENCE / "academic.png", full_page=True)

    assert not errors, errors
    assert not external, external
    return {"model_ready_seconds": round(ready_seconds, 2),
            "mesh_pointer_selection": organ, "browser": browser.version}


def test_responsive_and_fallback(browser):
    for width in (390, 768):
        rendered = browser.new_page(viewport={"width": width, "height": 950}, reduced_motion="reduce")
        landing(rendered)
        rendered_atlas = atlas(rendered)
        ready(rendered_atlas)
        assert rendered_atlas.locator("body").evaluate("(node) => node.scrollWidth <= innerWidth + 1")
        rendered.screenshot(path=EVIDENCE / f"webgl-{width}.png", full_page=True)
        rendered.close()

        context = browser.new_context(viewport={"width": width, "height": 950}, reduced_motion="reduce")
        page = context.new_page()
        context.add_init_script("""
        const original = HTMLCanvasElement.prototype.getContext;
        HTMLCanvasElement.prototype.getContext = function(kind, ...args) {
          return kind.startsWith('webgl') ? null : original.call(this, kind, ...args);
        };
        """)
        landing(page)
        frame = atlas(page)
        expect(frame.get_by_text("3D viewing is unavailable")).to_be_visible()
        assert frame.locator("body").evaluate("(node) => node.scrollWidth <= innerWidth + 1")
        frame.get_by_role("button", name="Pancreas", exact=True).press("Enter")
        frame.get_by_role("button", name="Open diabetes module").press("Enter")
        expect(page.get_by_role("heading", name="Diabetes education")).to_be_visible()
        page.screenshot(path=EVIDENCE / f"fallback-{width}.png", full_page=True)
        context.close()


if __name__ == "__main__":
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            channel=os.getenv("ANATOMY_CHROME_CHANNEL") or None,
            args=["--enable-unsafe-swiftshader", "--use-gl=angle", "--use-angle=swiftshader"],
        )
        evidence = test_webgl(browser)
        test_responsive_and_fallback(browser)
        browser.close()
    (EVIDENCE / "measurements.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(evidence))
