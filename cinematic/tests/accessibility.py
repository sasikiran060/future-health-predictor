"""Run axe-core against the intro and two interactive chapters."""
import json
import os
from pathlib import Path
from playwright.sync_api import sync_playwright

from browser import ROOT

with sync_playwright() as playwright:
    browser = playwright.chromium.launch()
    page = browser.new_page(viewport={"width": 1440, "height": 900}, reduced_motion="reduce")
    page.goto(ROOT)
    page.add_script_tag(path=Path(os.environ["AXE_JS"]))
    for chapter in ("intro", "heart", "lab"):
        page.locator("#" + chapter).scroll_into_view_if_needed()
        page.wait_for_timeout(500)
        result = page.evaluate("""async () => (await axe.run({
          runOnly: {type:'tag', values:['wcag2a','wcag2aa','wcag21aa']}
        })).violations.map(({id, nodes}) => ({id, targets:nodes.map(node => node.target)}))""")
        print(chapter, json.dumps(result), flush=True)
        assert not result
    browser.close()
