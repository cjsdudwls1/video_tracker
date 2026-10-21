#!/usr/bin/env bash
# Renders the comparison / debug videos used in results/REPORT.md (needs experiments/make_jsons.py first)
set -e
PY=${PY:-.venv/bin/python}
M="$PY experiments/mosaic.py"
smooth() { # video tag
  c=out/$1/cmp; $M samples/$1.mp4 out/$1/cmp_smoothing_$2_9x16.mp4 \
    $c/$2_9x16_normal_raw.json:raw $c/$2_9x16_normal_one_euro.json:one_euro $c/$2_9x16_normal_kalman.json:kalman \
    $c/$2_9x16_normal_deadzone.json:deadzone $c/$2_9x16_normal_l1.json:l1; }
presets() {
  c=out/$1/cmp; $M samples/$1.mp4 out/$1/cmp_presets_$2.mp4 \
    $c/$2_9x16_calm_l1.json:calm $c/$2_9x16_normal_l1.json:normal $c/$2_9x16_dynamic_l1.json:dynamic \
    $c/$2_4x3_normal_l1.json:4x3-normal $c/$2_4x3_dynamic_l1.json:4x3-dynamic; }
smooth group3_c id2
presets solo all
presets duo all
presets group3_a id2
presets group3_b id2
presets group3_c id2
presets group3_c all
