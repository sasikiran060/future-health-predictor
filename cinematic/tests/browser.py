"""Capture browser evidence from a served cinematic build."""
import json
import math
import os
import time
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

ROOT = os.environ.get("CINEMATIC_URL", "http://127.0.0.1:18415")
OUTPUT = Path(os.environ.get("CINEMATIC_EVIDENCE", "/tmp/fhp-cinematic-evidence"))


def chapter(page, name, scene):
    page.get_by_role("navigation", name="Documentary chapters").get_by_role("link", name=name, exact=True).click()
    expect(page.locator(".visual")).to_have_attribute("data-view", scene, timeout=15000)
    if scene != "lab":
        expect(page.locator(".stage")).to_have_attribute("data-scene", scene)


def desktop(browser):
    context = browser.new_context(viewport={"width": 1440, "height": 960},
                                  record_video_dir=str(OUTPUT), record_video_size={"width": 960, "height": 640})
    page = context.new_page()
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("console", lambda event: errors.append(event.text) if event.type == "error" else None)
    started = time.perf_counter()
    page.goto(ROOT)
    stage = page.locator(".stage")
    expect(stage).to_have_attribute("data-ready", "true", timeout=30000)
    expect(stage.locator("canvas")).to_be_visible()
    page.wait_for_function("Number(document.querySelector('.stage').dataset.triangles) > 20000")
    ready = time.perf_counter() - started
    page.screenshot(path=OUTPUT / "desktop-intro.png")
    page.get_by_role("link", name="Explore anatomy", exact=True).click()
    expect(stage).to_have_attribute("data-scene", "atlas")
    page.locator("#atlas").get_by_role("button", name="Lungs").click()
    expect(stage).to_have_attribute("data-organ", "Lungs")
    expect(stage.locator(".anchor")).to_be_visible()
    initial = stage.get_attribute("data-camera")
    page.get_by_role("button", name="Rotate right").press("Enter")
    page.wait_for_function("(initial) => document.querySelector('.stage').dataset.camera !== initial", arg=initial)
    page.get_by_role("checkbox", name="Skin").uncheck()
    chapter(page, "Cardiovascular", "heart")
    panel = page.locator("#heart")
    panel.get_by_role("textbox", name="Anatomy label").fill("Cardiac muscle")
    expect(stage.get_by_role("textbox", name="Edit anchored organ label")).to_have_value("Cardiac muscle")
    panel.get_by_role("textbox", name="Outflow label").fill("Aortic illustration")
    expect(stage.get_by_role("textbox", name="Edit anchored outflow label")).to_have_value("Aortic illustration")
    expect(stage).to_have_attribute("data-detail", "Heart")
    inline = stage.get_by_role("textbox", name="Edit anchored organ label")
    inline.fill("Ventricular wall")
    inline.press("Enter")
    expect(stage.get_by_role("textbox", name="Edit anchored organ label")).to_have_value("Ventricular wall")
    expect(stage.get_by_text("Schematic ECG", exact=False)).to_be_visible()
    panel.get_by_role("spinbutton", name="Edit heart rate value").fill("120")
    expect(panel.locator("[data-cycle]")).to_have_attribute("data-cycle", "0.5")
    panel.get_by_role("slider", name="Heart rate").press("End")
    expect(panel.locator("[data-cycle]")).to_have_attribute("data-cycle", "0.3")
    animated = stage.get_attribute("data-phase")
    page.wait_for_function("(phase) => document.querySelector('.stage').dataset.phase !== phase", arg=animated)
    page.get_by_role("button", name="Pause motion").click()
    expect(stage).to_have_attribute("data-animated", "false")
    stopped = stage.get_attribute("data-phase")
    page.wait_for_timeout(520)
    assert math.isclose(float(stopped), float(stage.get_attribute("data-phase")), abs_tol=.08)
    page.get_by_role("button", name="Resume motion").click()
    page.screenshot(path=OUTPUT / "desktop-heart.png")
    chapter(page, "Bloodstream", "vessel")
    page.wait_for_timeout(800)
    page.screenshot(path=OUTPUT / "desktop-vessel.png")
    cutaway = page.get_by_role("button", name="Show external cutaway")
    cutaway.click()
    expect(page.get_by_role("button", name="Enter vessel interior")).to_have_attribute("aria-pressed", "true")
    page.wait_for_timeout(900)
    page.screenshot(path=OUTPUT / "desktop-cutaway.png")
    vessel = {key: stage.get_attribute("data-" + key) for key in ("fps", "triangles", "geometries")}
    vessel["js_heap_bytes"] = page.evaluate("performance.memory?.usedJSHeapSize ?? null")
    chapter(page, "Respiration", "lungs")
    page.get_by_role("slider", name="Respiratory rate").press("Home")
    expect(page.locator("[data-breath-cycle]")).to_have_attribute("data-breath-cycle", "10")
    chapter(page, "Organ systems", "organs")
    page.locator("#organs").get_by_role("button", name="Pancreas").click()
    expect(stage).to_have_attribute("data-organ", "Diabetes")
    expect(stage).to_have_attribute("data-detail", "Diabetes")
    page.get_by_role("navigation", name="Main navigation").get_by_role("link", name="Research lab").click()
    module = page.get_by_role("navigation", name="Data mining modules")
    expect(module).to_be_visible(timeout=15000)
    for name in ["Preprocessing", "Warehouse & OLAP", "Frequent patterns", "Classification",
                 "Clustering", "Applications & ethics", "Knowledge discovery"]:
        module.get_by_role("button", name=name, exact=True).click()
        expect(page.get_by_role("heading", name=name, exact=True)).to_be_visible()
    module.get_by_role("button", name="Frequent patterns").click()
    page.get_by_role("slider", name="Minimum support").press("End")
    expect(page.get_by_text("No rows meet these thresholds.")).to_be_visible()
    module.get_by_role("button", name="Classification").click()
    expect(page.get_by_text("Held-out average precision")).to_be_visible()
    page.locator(".lab-heading").scroll_into_view_if_needed()
    page.screenshot(path=OUTPUT / "desktop-lab.png")
    heap = page.evaluate("performance.memory?.usedJSHeapSize ?? null")
    video = page.video
    context.close()
    video.save_as(OUTPUT / "desktop-interaction.webm")
    video.delete()
    assert not errors, errors
    return {"ready_seconds": round(ready, 2), "vessel": vessel, "js_heap_bytes_after_lab": heap}


def responsive(browser):
    for width in (390, 768):
        page = browser.new_page(viewport={"width": width, "height": 844}, is_mobile=True, has_touch=True,
                                reduced_motion="reduce")
        page.goto(ROOT)
        expect(page.locator(".stage")).to_have_attribute("data-ready", "true", timeout=30000)
        expect(page.locator(".stage")).to_have_attribute("data-animated", "false")
        assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
        page.screenshot(path=OUTPUT / f"responsive-{width}.png")
        page.close()
    page = browser.new_page(viewport={"width": 390, "height": 844}, reduced_motion="reduce")
    page.add_init_script("""const original = HTMLCanvasElement.prototype.getContext;
        HTMLCanvasElement.prototype.getContext = function(type, ...args) {
          return type.startsWith('webgl') ? null : original.call(this, type, ...args);
        };""")
    page.goto(ROOT)
    expect(page.get_by_text("3D rendering unavailable")).to_be_visible()
    page.get_by_role("link", name="Explore anatomy", exact=True).click()
    page.locator("#atlas").get_by_role("button", name="Brain").press("Enter")
    expect(page.get_by_text("The brain integrates sensation", exact=False).first).to_be_visible()
    page.locator("#intro").scroll_into_view_if_needed()
    page.screenshot(path=OUTPUT / "mobile-fallback.png")
    page.close()


if __name__ == "__main__":
    OUTPUT.mkdir(exist_ok=True, parents=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(args=["--enable-unsafe-swiftshader", "--use-gl=angle", "--use-angle=swiftshader"])
        evidence = desktop(browser)
        responsive(browser)
        evidence["browser"] = browser.version
        browser.close()
    (OUTPUT / "measurements.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(evidence))
