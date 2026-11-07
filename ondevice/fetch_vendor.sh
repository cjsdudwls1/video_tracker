#!/usr/bin/env bash
# Populate ondevice/vendor/ (not committed: ~45 MB of third-party builds + the model).
# Needs npm and the project's Python venv (for the ONNX export of yolo11n-pose).
set -euo pipefail
cd "$(dirname "$0")"
V=vendor; mkdir -p $V; T=$(mktemp -d)
( cd $T && npm pack onnxruntime-web@1.30.0 mp4box@2.4.1 mp4-muxer@5.2.2 highs@1.15.3 --silent >/dev/null \
  && for f in *.tgz; do mkdir -p "${f%.tgz}" && tar xzf "$f" -C "${f%.tgz}"; done )
ORT=$T/onnxruntime-web-1.30.0/package/dist
cp $ORT/ort.webgpu.bundle.min.mjs $V/ort.mjs
# the WebGPU/wasm runtime is ~27 MB; artifact hosting caps a file at 15 MB -> two parts, joined in JS
split -b 14000000 -d -a 1 $ORT/ort-wasm-simd-threaded.asyncify.wasm $V/ort-wasm.part
mkdir -p $V/mp4box && cp $T/mp4box-2.4.1/package/dist/*.mjs $V/mp4box/   # mp4box.all.mjs imports sibling chunks
cp $T/mp4-muxer-5.2.2/package/build/mp4-muxer.mjs $V/mp4-muxer.mjs
cp $T/highs-1.15.3/package/build/highs.mjs $V/highs.mjs
cp $T/highs-1.15.3/package/build/highs.wasm $V/highs.wasm
# pose model: yolo11n-pose, 640x640, opset 17
if [ ! -f ../models/yolo11n-pose.onnx ]; then
  ( cd ../models && ../.venv/bin/python -c "from ultralytics import YOLO; YOLO('yolo11n-pose.pt').export(format='onnx', imgsz=640, opset=17, simplify=True)" )
fi
cp ../models/yolo11n-pose.onnx $V/pose.onnx
rm -rf $T
ls -la $V
