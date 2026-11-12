"""Headless Chrome check of the step-3 controls (aspect / layout / framing / draft) on a real clip.

Analyses the clip once, then for each combo records the plan span, preview fill ratio, which buttons
are disabled, a screenshot of step 3, and (for some combos) runs an export and saves the mp4.

    pip install playwright && python -m playwright install chrome   # or use an installed Chrome
    python ondevice/test/serve.py 8765
    python ondevice/test/layout_e2e.py "http://127.0.0.1:8765/?backend=wasm" clip.mp4 out_dir

channel="chrome" (real Chrome) can decode H.264; bundled Chromium cannot (convert to VP9 then).
Never commit the clip or the outputs if the clip is someone's personal video.
"""
import base64, json, os, sys, time
from playwright.sync_api import sync_playwright

URL, CLIP, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
# (aspect, layout, framing, draft, export?)
COMBOS = [("orig", "fill", "normal", "mid", True), ("16:9", "fit", "normal", "mid", True),
          ("1:1", "center", "normal", "mid", False), ("9:16", "fill", "wide", "high", False),
          ("9:16", "fill", "close", "mid", False)]

PICK = """([a,l,f,d]) => { const c=(g,v)=>document.querySelector('#'+g+' button[data-v="'+v+'"]').click();
  c('segAspect',a); c('segLayout',l); if (!document.querySelector('#segFraming button').disabled) c('segFraming',f);
  if (!document.querySelector('#segDraft button').disabled) c('segDraft',d); }"""
SEEK = """async () => { const v=document.getElementById('src'); v.currentTime = Math.min(10, v.duration/2);
  await new Promise(r=>v.addEventListener('seeked', r, {once:true})); await new Promise(r=>setTimeout(r,500)); }"""
PROBE = """() => { const S=window.__vt, p=S.cur, c=document.getElementById('preview'), d=c.getContext('2d').getImageData(0,0,c.width,c.height).data;
  let lit=0; for (let i=0;i<d.length;i+=4) if (d[i]+d[i+1]+d[i+2]>30) lit++;
  const span=(a)=>[+Math.min(...a).toFixed(1), +Math.max(...a).toFixed(1)];
  return { state:[S.aspect,S.layout,S.framing,S.draft], zoom:S.plans.zoom, canvas:[c.width,c.height], lit:+(lit/(d.length/4)).toFixed(3),
    cx:span(p.cx), cy:span(p.cy), h:span(p.h),
    disabled:{ framing: document.querySelector('#segFraming button').disabled, draft: document.querySelector('#segDraft button').disabled } }; }"""
BLOB = """async () => { const u = new Uint8Array(await window.__vt.result.blob.arrayBuffer()); let s='';
  for (let i=0;i<u.length;i+=0x8000) s += String.fromCharCode.apply(null, u.subarray(i,i+0x8000)); return btoa(s); }"""

with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", headless=True, args=["--autoplay-policy=no-user-gesture-required"])
    page = b.new_page(viewport={"width": 412, "height": 915}, device_scale_factor=2)
    logs = []
    page.on("console", lambda m: logs.append(f"{m.type}: {m.text}"))
    page.on("pageerror", lambda e: logs.append(f"PAGEERROR: {e}"))
    page.goto(URL)
    try:
        page.wait_for_function("window.__vt && window.__vt.report.runtime", timeout=180000)
        print("runtime", page.evaluate("JSON.stringify(window.__vt.report.runtime)"))
        t0 = time.time()
        page.set_input_files("#file", CLIP)
        page.wait_for_function("window.__vt.A || !document.getElementById('err1').hidden", timeout=1800000, polling=2000)
        if not page.evaluate("!!window.__vt.A"):
            raise RuntimeError(page.inner_text("#err1"))
        page.wait_for_function("window.__vt.cur", timeout=120000)
        print("analysed", round(time.time() - t0), "s",
              page.evaluate("[window.__vt.A.mp4.W, window.__vt.A.mp4.H, document.getElementById('origRatio').textContent]"))
        for aspect, layout, framing, draft, do_export in COMBOS:
            page.evaluate(PICK, [aspect, layout, framing, draft])
            page.evaluate(SEEK)
            r = page.evaluate(PROBE)
            tag = f"{aspect.replace(':', 'x')}_{layout}_{framing}_{draft}"
            page.locator("#s-draft").screenshot(path=os.path.join(OUT, f"lay_{tag}.png"))
            if do_export:
                page.evaluate("window.__vt.report.export = null; document.getElementById('exportBtn').click()")
                page.wait_for_function("window.__vt.report.export || !document.getElementById('err2').hidden",
                                       timeout=900000, polling=2000)
                if page.evaluate("document.getElementById('err2').hidden"):
                    r["export"] = page.evaluate("(({size,aspect,layout,totalMs,mb})=>({size,aspect,layout,totalMs,mb}))(window.__vt.report.export)")
                    with open(os.path.join(OUT, f"exp_{tag}.mp4"), "wb") as f:
                        f.write(base64.b64decode(page.evaluate(BLOB)))
                else:
                    r["export"] = {"err": page.inner_text("#err2")}
            print(json.dumps(r, ensure_ascii=False))
    except Exception as e:
        page.screenshot(path=os.path.join(OUT, "lay_fail.png"), full_page=True)
        print("FAILED:", e)
    print("\n".join(logs[-15:]))
    b.close()
