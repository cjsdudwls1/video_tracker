#!/usr/bin/env python
"""Reference beats from the server code (vt/signals.music_beats: ffmpeg -> librosa) for
test/beats_compare.mjs. Writes only numbers (no audio), but keep the output next to your clips,
not in the repository.

  python ondevice/test/beats_ref.py clip.mp4 out/clip_beats.json
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import librosa  # noqa: E402
import numpy as np  # noqa: E402

from vt.signals import music_beats  # noqa: E402
from vt.video import load_audio  # noqa: E402

src, out = sys.argv[1:3]
b = music_beats(src)
y = load_audio(src, 22050)
env = librosa.onset.onset_strength(y=y, sr=22050, hop_length=512)
ref = {
    "tempo": b["tempo"],
    "tempo_fn": float(np.atleast_1d(librosa.feature.tempo(onset_envelope=env, sr=22050, hop_length=512))[0]),
    "times": [round(float(t), 5) for t in b["times"]],
    "strength": [round(float(s), 5) for s in b["strength"]],
    "env": [round(float(v), 6) for v in env],
    "n_samples": int(len(y)),
}
with open(out, "w") as f:
    json.dump(ref, f)
print(f"{os.path.basename(src)}: tempo {ref['tempo']:.1f} (tempo() {ref['tempo_fn']:.1f}), {len(ref['times'])} beats -> {out}")
