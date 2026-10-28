#!/usr/bin/env bash
# Renders the comparison videos used in results/REPORT.md (needs experiments/make_jsons.py first)
set -e
PY=${PY:-.venv/bin/python}
M="$PY experiments/mosaic.py"
smooth() { # video tag
  c=out/$1/cmp; $M samples/$1.mp4 out/$1/cmp_smoothing_$2_9x16.mp4 \
    $c/$2_9x16_normal_raw.json:raw $c/$2_9x16_normal_one_euro.json:one_euro $c/$2_9x16_normal_kalman.json:kalman \
    $c/$2_9x16_normal_deadzone.json:deadzone $c/$2_9x16_normal_l1.json:l1; }
tilt() {
  c=out/$1/cmp; $M samples/$1.mp4 out/$1/cmp_tilt_$2.mp4 \
    $c/$2_9x16_dyn_score_l1.json:dynamic-score3 $c/$2_9x16_dyn_rank_l1.json:rank5 $c/$2_9x16_dyn_tier_l1.json:tier5 \
    $c/$2_4x3_dyn_rank_l1.json:4x3-rank5 $c/$2_4x3_dyn_tier_l1.json:4x3-tier5; }
tiltroom() {  # before/after: tier tilt limited by the frame vs tier tilt with zoom-in for room
  c=out/$1/cmp; $M samples/$1.mp4 out/$1/cmp_tiltroom_$2.mp4 \
    $c/$2_9x16_dyn_tier_l1.json:9x16-limit $c/$2_9x16_dynamic_l1.json:9x16-zoom \
    $c/$2_4x3_dyn_tier_l1.json:4x3-limit $c/$2_4x3_dynamic_l1.json:4x3-zoom; }
presets() {
  c=out/$1/cmp; $M samples/$1.mp4 out/$1/cmp_presets_$2.mp4 \
    $c/$2_9x16_calm_l1.json:calm $c/$2_9x16_normal_l1.json:normal $c/$2_9x16_dynamic_l1.json:dynamic \
    $c/$2_4x3_normal_l1.json:4x3-normal $c/$2_4x3_dynamic_l1.json:4x3-dynamic; }
smooth group3_a all
smooth group3_c all
smooth group3_b all
tilt solo all
tilt duo all
tilt group3_b all
tilt group3_a all
presets group3_c all
tiltroom group3_b all
tiltroom duo all
tiltroom solo all
