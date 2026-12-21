// core/effects.js applyEffects vs vt/effects.apply on the synthetic case from test/effects_ref.py
// (server strength table, no on-device "aim").   node ondevice/test/effects_compare.mjs out/effects_ref.json
import { readFileSync } from "node:fs";
import { applyEffects } from "../core/effects.js";

const ref = JSON.parse(readFileSync(process.argv[2], "utf8"));
const P = { ...ref.plan, cx: Float64Array.from(ref.plan.cx), cy: Float64Array.from(ref.plan.cy), w: Float64Array.from(ref.plan.w), h: Float64Array.from(ref.plan.h), subject: ref.plan.subject.map((c) => Float64Array.from(c)) };
const out = applyEffects(P, ref.effects, { fps: ref.fps, W: ref.W, H: ref.H, aim: false, table: ref.table });
const maxDiff = (a, b) => a.reduce((m, v, i) => Math.max(m, Math.abs(v - b[i])), 0);
// python rounds w/h to 5 decimals of the frame size and angle to 3 decimals
console.log(`w max |diff| ${maxDiff(out.w, ref.out.w).toFixed(3)} px, h ${maxDiff(out.h, ref.out.h).toFixed(3)} px, angle ${maxDiff(out.angle, ref.out.angle).toFixed(4)} deg`);
const active = out.w.filter((v, i) => Math.abs(v - P.w[i]) > 1).length;
console.log(`frames changed by effects: ${active} / ${out.w.length}; max zoom ${Math.max(...Array.from(P.w, (v, i) => v / out.w[i])).toFixed(3)}x, max |angle| ${Math.max(...Array.from(out.angle, Math.abs)).toFixed(2)} deg`);
