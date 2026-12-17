import json, hashlib, threading, http.server, functools
from pathlib import Path
from playwright.sync_api import sync_playwright

p = Path(__file__).resolve().parents[1] / "docs/dec16-figure-gallery"
d = json.loads((p / "manifest.json").read_text())
for r in d["figures"]:
    assert hashlib.sha256((p / r["image"]).read_bytes()).hexdigest() == r["sha256"]


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


s = http.server.ThreadingHTTPServer(
    ("127.0.0.1", 0), functools.partial(Quiet, directory=str(p))
)
threading.Thread(target=s.serve_forever, daemon=True).start()
with sync_playwright() as pw:
    b = pw.chromium.launch(channel="chrome", headless=True)
    page = b.new_page(viewport={"width": 1400, "height": 900})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(f"http://127.0.0.1:{s.server_port}/")
    page.wait_for_function("document.querySelector('#count').textContent.length > 0")
    assert page.locator("details.figure").count() == len(d["figures"])
    for g in ["SCOPe40", "midi-plus / Pfam", "Time-split"]:
        page.select_option("#group", g)
        assert page.locator("details.figure:visible").count() == sum(
            r["group"] == g for r in d["figures"]
        )
    page.select_option("#group", "All")
    page.fill("#search", "impossibleterm")
    assert page.locator("details.figure:visible").count() == 0
    page.fill("#search", "")
    page.click("#collapse")
    assert page.locator("details.figure[open]").count() == 0
    page.click("#expand")
    assert page.locator("details.figure[open]").count() == len(d["figures"])
    page.evaluate("document.querySelectorAll('img').forEach(i=>i.loading='eager')")
    page.wait_for_function(
        "Array.from(document.images).every(i=>i.complete&&i.naturalWidth>0)",
        timeout=60000,
    )
    assert not errors, errors
    for width, height in [(1400, 900), (390, 844)]:
        page.set_viewport_size({"width": width, "height": height})
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    with page.expect_download() as info:
        page.click("#download")
    assert info.value.suggested_filename == "shown-figures.tsv"
    b.close()
s.shutdown()
print(
    f"{len(d['figures'])} image hashes and loads, filters, search, expand/collapse, TSV and two viewport widths passed"
)
