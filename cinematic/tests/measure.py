"""Measure an unrecorded desktop view and capture a brief mobile interaction."""
import json
from pathlib import Path
from time import perf_counter

from playwright.sync_api import expect, sync_playwright

from browser import OUTPUT, ROOT, chapter


def measure(browser):
    page = browser.new_page(viewport={"width": 1440, "height": 960})
    start = perf_counter()
    page.goto(ROOT)
    stage = page.locator(".stage")
    expect(stage).to_have_attribute("data-ready", "true", timeout=30000)
    page.wait_for_function("Number(document.querySelector('.stage').dataset.triangles) > 20000")
    ready = perf_counter() - start
    page.screenshot(path=OUTPUT / "desktop-intro.png")
    expect(page.locator("footer")).to_contain_text("CC Attribution 4.0 International")
    chapter(page, "Bloodstream", "vessel")
    page.wait_for_function("Number(document.querySelector('.stage').dataset.triangles) > 20000")
    page.wait_for_timeout(1500)
    tab = page.context.new_cdp_session(page)
    tab.send("Performance.enable")
    elapsed = page.evaluate("""() => new Promise(resolve => {
        const frames = [];
        const tick = time => {
          frames.push(time);
          if (frames.at(-1) - frames[0] > 3500) resolve(frames);
          else requestAnimationFrame(tick);
        };
        requestAnimationFrame(tick);
      })""")
    metrics = {row["name"]: row["value"] for row in tab.send("Performance.getMetrics")["metrics"]}
    result = {
        "ready_seconds": round(ready, 2),
        "vessel_mean_fps": round(1000 * (len(elapsed) - 1) / (elapsed[-1] - elapsed[0]), 1),
        "vessel_js_heap_used_bytes": int(metrics["JSHeapUsedSize"]),
        "vessel_triangles": int(stage.get_attribute("data-triangles")),
        "vessel_pixel_ratio": float(stage.get_attribute("data-dpr")),
        "browser": browser.version,
        "renderer": "ANGLE SwiftShader software rendering",
    }
    page.screenshot(path=OUTPUT / "desktop-vessel.png")
    page.close()
    return result


def mobile(browser):
    context = browser.new_context(viewport={"width":390, "height":844}, is_mobile=True, has_touch=True,
                                  reduced_motion="reduce", record_video_dir=str(OUTPUT),
                                  record_video_size={"width":390, "height":844})
    page = context.new_page()
    page.goto(ROOT)
    expect(page.locator(".stage")).to_have_attribute("data-ready", "true", timeout=30000)
    page.get_by_role("link", name="Explore anatomy", exact=True).tap()
    page.locator("#atlas").get_by_role("button", name="Heart").tap()
    expect(page.locator(".stage")).to_have_attribute("data-organ", "Heart")
    page.get_by_role("navigation", name="Documentary chapters").get_by_role("link", name="Respiration").tap()
    expect(page.locator(".stage")).to_have_attribute("data-scene", "lungs")
    page.get_by_role("slider", name="Respiratory rate").focus()
    page.get_by_role("slider", name="Respiratory rate").press("ArrowRight")
    expect(page.get_by_role("slider", name="Respiratory rate")).to_have_value("15")
    page.wait_for_timeout(600)
    video = page.video
    context.close()
    video.save_as(Path(OUTPUT) / "mobile-walkthrough.webm")
    video.delete()


if __name__ == "__main__":
    OUTPUT.mkdir(exist_ok=True, parents=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(args=["--enable-unsafe-swiftshader", "--use-gl=angle", "--use-angle=swiftshader"])
        result = measure(browser)
        (OUTPUT / "desktop-benchmark.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)
        mobile(browser)
        browser.close()
