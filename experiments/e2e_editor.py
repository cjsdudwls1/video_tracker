#!/usr/bin/env python
"""End-to-end smoke test of the web editor in a phone-sized headless Chromium.
  python experiments/e2e_editor.py http://127.0.0.1:8000 <project_id> <screenshot_dir>"""
import os
import sys
import time

from playwright.sync_api import sync_playwright

base, pid, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
with sync_playwright() as p:
    b = p.chromium.launch(executable_path=os.environ.get("CHROME", None) or None,
                          args=["--autoplay-policy=no-user-gesture-required"])
    ctx = b.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2, has_touch=True,
                        is_mobile=True)
    page = ctx.new_page()
    logs = []
    page.on("console", lambda m: logs.append(f"{m.type}: {m.text}"))
    page.on("pageerror", lambda e: logs.append(f"PAGEERROR: {e}"))
    page.goto(base + "/")
    if os.environ.get("VT_PASSWORD"):
        page.wait_for_selector("#login:not(.hidden)")
        page.fill("#pw", os.environ["VT_PASSWORD"]); page.click("#pwBtn")
    page.wait_for_selector("#projects li")
    page.screenshot(path=f"{out}/1_home.png")
    page.click("#projects li button.primary")
    try:
        page.wait_for_function("typeof S !== \"undefined\" && S.doc && S.baked")
    except Exception:
        print("\n".join(logs)); page.screenshot(path=f"{out}/fail.png"); raise
    time.sleep(1)
    page.screenshot(path=f"{out}/2_editor.png")
    n_kf0 = page.evaluate("S.doc.keyframes.length")
    # scrub the timeline to 12 s
    page.evaluate("document.querySelector('#tlScroll').scrollLeft = 12*60")
    time.sleep(1.0)
    t = page.evaluate("document.querySelector('#video').currentTime")
    # drag the preview (pan left) with the mouse
    box = page.locator("#preview").bounding_box()
    cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    before = page.evaluate("cropAt(curT())")
    page.mouse.move(cx, cy); page.mouse.down(); page.mouse.move(cx + 60, cy, steps=5); page.mouse.up()
    time.sleep(1.2)
    after = page.evaluate("cropAt(curT())")
    user_kf = page.evaluate("S.doc.keyframes.filter(k=>k.src==='user')")
    page.screenshot(path=f"{out}/3_after_drag.png")
    # zoom in via button
    page.click("#zoomIn"); time.sleep(1.0)
    # effects tab: add an effect at the nearest beat
    page.click("#tabs button[data-tab=fx]")
    page.click("#fxAdd"); time.sleep(1.0)
    page.click("#fxBulk"); time.sleep(1.2)
    fx = page.evaluate("S.doc.effects")
    page.screenshot(path=f"{out}/4_effects.png")
    # draft tab: regenerate with high preset
    page.click("#tabs button[data-tab=draft]")
    time.sleep(0.5)
    page.screenshot(path=f"{out}/5_draft.png")
    page.once("dialog", lambda d: d.accept())
    page.click("#presetSeg button[data-v=high]")
    page.click("#redraft")
    page.wait_for_function("S.doc.draft.preset==='high' && S.baked && S.baked.seq===S.bakeSeq", timeout=60000)
    n_kf_high = page.evaluate("S.doc.keyframes.length")
    fx_after = page.evaluate("S.doc.effects.length")
    # 4:3
    page.click("#aspectSeg button[data-aspect='4:3']")
    page.wait_for_function("S.aspect==='4:3' && S.baked && S.baked.seq===S.bakeSeq", timeout=60000)
    time.sleep(0.8)
    page.screenshot(path=f"{out}/6_4x3.png")
    page.click("#aspectSeg button[data-aspect='9:16']")
    page.wait_for_function("S.aspect==='9:16' && S.baked && S.baked.seq===S.bakeSeq", timeout=60000)
    saved = page.evaluate("fetch('/api/projects/%s/edit/9x16').then(r=>r.json()).then(d=>[d.draft.preset,d.effects.length])" % pid)
    # export
    page.click("#exportBtn")
    page.wait_for_selector("#exportLink:not(.hidden)", timeout=900000)
    page.screenshot(path=f"{out}/7_export.png")
    href = page.get_attribute("#exportLink", "href")
    print(dict(kf_initial=n_kf0, scrub_t=round(t, 2), crop_before=round(before["cx"], 1), crop_after=round(after["cx"], 1),
               user_kf=len(user_kf), effects=len(fx), kf_high=n_kf_high, effects_kept=fx_after, saved=saved, export=href))
    print("\n".join(logs[-20:]))
    b.close()
