#!/usr/bin/env python
"""Headless Chromium run of the on-device page: analyse -> drafts -> export.
  python ondevice/test/e2e.py http://127.0.0.1:8765 <video.mp4> <outdir> [target ids, e.g. 2,4]"""
import json
import os
import sys
import time

from playwright.sync_api import sync_playwright

url, video, out = sys.argv[1:4]
targets = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else None
os.makedirs(out, exist_ok=True)
with sync_playwright() as p:
    b = p.chromium.launch(executable_path="/opt/pw-browsers/chromium-1194/chrome-linux/chrome",
                          # E2E_GPU=1: software WebGPU (very slow, and <video> -> canvas draws black there)
                          args=(["--enable-unsafe-webgpu", "--enable-features=Vulkan", "--use-angle=swiftshader"]
                                if os.environ.get("E2E_GPU") else []) + ["--autoplay-policy=no-user-gesture-required"])
    page = b.new_page(viewport={"width": 412, "height": 915}, device_scale_factor=2)
    logs = []
    page.on("console", lambda m: logs.append(f"{m.type}: {m.text}"))
    page.on("pageerror", lambda e: logs.append(f"PAGEERROR: {e}"))
    page.goto(url)
    t0 = time.time()
    try:
        page.wait_for_function("window.__vt && window.__vt.report.runtime", timeout=180000)
        print("runtime", page.evaluate("JSON.stringify(window.__vt.report.runtime)"), f"{time.time()-t0:.1f}s")
        page.set_input_files("#file", video)
        page.wait_for_function("window.__vt.A || !document.getElementById('err1').hidden", timeout=1800000, polling=1000)
        if not page.evaluate("!!window.__vt.A"):
            raise RuntimeError(page.inner_text("#err1"))
        if targets:
            page.evaluate(f"(() => {{ const S = window.__vt; S.targets = []; }})()")
            for t in targets:
                page.click(f".chip[data-id='{t}']")
        page.wait_for_function("window.__vt.plans", timeout=120000)
        time.sleep(1.5)
        lit = """(id) => { const c = document.getElementById(id), d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
                   let n = 0; for (let i = 0; i < d.length; i += 4) if (d[i] + d[i+1] + d[i+2] > 30) n++; return +(n / (d.length / 4)).toFixed(3); }"""
        print("non-black fraction: picker", page.evaluate(lit, "picker"), "preview", page.evaluate(lit, "preview"),
              "video", page.evaluate("[document.getElementById('src').videoWidth, document.getElementById('src').readyState]"))
        page.screenshot(path=f"{out}/1_after_analysis.png", full_page=True)
        page.click("#exportBtn")
        page.wait_for_function("window.__vt.report.export || !document.getElementById('err2').hidden", timeout=1800000, polling=1000)
        page.screenshot(path=f"{out}/2_after_export.png", full_page=True)
        rep = page.evaluate("window.__vt.report")
        print(json.dumps(rep, ensure_ascii=False, indent=1))
        if page.evaluate("!!window.__vt.result"):
            data = page.evaluate("""async () => { const b = window.__vt.result.blob; const u = new Uint8Array(await b.arrayBuffer());
              let s = ''; for (let i = 0; i < u.length; i += 0x8000) s += String.fromCharCode.apply(null, u.subarray(i, i + 0x8000)); return btoa(s); }""")
            import base64
            open(f"{out}/export.mp4", "wb").write(base64.b64decode(data))
            print("saved", f"{out}/export.mp4")
        # identity summary for comparison with the Python pipeline
        print("identities", page.evaluate("window.__vt.A.identities.filter(i=>i.presence>=0.03).map(i=>[i.id, +i.presence.toFixed(2), Math.round(i.medianH)])"))
    except Exception as e:
        page.screenshot(path=f"{out}/fail.png", full_page=True)
        print("FAILED:", e)
    print("\n".join(logs[-25:]))
    b.close()
