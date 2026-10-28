#!/usr/bin/env bash
# Auto drafts (low / mid / high movement, no effects) side by side + an effects demo.
set -e
PY=${PY:-.venv/bin/python}
for v in duo solo group3_a group3_b group3_c; do
  $PY analyze.py samples/$v.mp4 > /dev/null
done
for v in duo solo group3_a group3_b group3_c; do
  o=out/$v
  $PY experiments/mosaic.py samples/$v.mp4 $o/drafts_9x16.mp4 \
    $o/crop_9x16_low_l1.json:low $o/crop_9x16_mid_l1.json:mid $o/crop_9x16_high_l1.json:high
done
for v in duo group3_c; do
  o=out/$v
  $PY experiments/mosaic.py samples/$v.mp4 $o/drafts_4x3.mp4 \
    $o/crop_4x3_low_l1.json:low $o/crop_4x3_mid_l1.json:mid $o/crop_4x3_high_l1.json:high
done
# user-picked zoom: same three drafts at 1.5x instead of auto
$PY analyze.py samples/duo.mp4 --zoom 9:16=1.5 --aspect 9:16 --out out/duo_zoom1.5 > /dev/null
o=out/duo_zoom1.5
$PY experiments/mosaic.py samples/duo.mp4 $o/drafts_9x16.mp4 \
  $o/crop_9x16_low_l1.json:low-1.5x $o/crop_9x16_mid_l1.json:mid-1.5x $o/crop_9x16_high_l1.json:high-1.5x
# effects demo: mid draft + effects on chosen beats
$PY effects.py out/duo/crop_9x16_mid_l1.json --add 3.4 --beats 8-16:2 20-28:3:tilt -o out/duo/crop_9x16_mid_l1_fx.json
$PY experiments/mosaic.py samples/duo.mp4 out/duo/fx_demo_9x16.mp4 \
  out/duo/crop_9x16_mid_l1.json:draft-mid out/duo/crop_9x16_mid_l1_fx.json:mid+effects
echo ALLDONE
