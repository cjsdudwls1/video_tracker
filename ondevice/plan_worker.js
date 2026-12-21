// Camera planning off the page's thread: one draft = two LP solves (HiGHS), which took 0.6-1 s each
// on a desktop CPU and would freeze the page (taps, preview) for that long. See pipeline.js planOne.

import { planDraft } from "./core/camera.js";
import Module from "./vendor/highs.mjs";

const ready = Module();           // compile the solver right away, before the first job arrives
ready.catch(() => {});            // reported with the first job instead

self.onmessage = async ({ data: { id, args } }) => {
  let highs;
  try { highs = await ready; } catch (e) { self.postMessage({ id, init: true, error: String((e && e.message) || e) }); return; }
  try {
    const t0 = performance.now();
    const plan = planDraft({ ...args, highs });
    self.postMessage({ id, plan, ms: performance.now() - t0 }, [plan.cx.buffer, plan.cy.buffer, plan.w.buffer, plan.h.buffer]);
  } catch (e) {
    self.postMessage({ id, error: String((e && e.message) || e) });
  }
};
