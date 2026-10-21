#!/usr/bin/env bash
# Final outputs (l1/normal) + debug overlays for a few representative runs.
set -e
PY=${PY:-.venv/bin/python}
run() { # video targets
  $PY analyze.py samples/$1.mp4 --targets $2 --max-upscale 2.0 --preset normal > /dev/null
  $PY render.py samples/$1.mp4 out/$1/crop_9x16_normal_l1.json
  $PY render.py samples/$1.mp4 out/$1/crop_4x3_normal_l1.json
  $PY render.py samples/$1.mp4 out/$1/crop_9x16_normal_l1.json --debug
}
run duo auto
run solo auto
run group3_b 2
run group3_c 2
run group3_a 2
