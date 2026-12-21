#!/usr/bin/env bash
# Static build of ondevice/ for Cloudflare Pages (or any static host) -> dist_pages/
#
# Cloudflare Pages settings (Git integration):
#   Build command:          bash ondevice/build_pages.sh
#   Build output directory: dist_pages
#
# - runs fetch_vendor.sh (npm is available in the Pages build image)
# - wraps index.html (a body fragment) in the same skeleton test/serve.py uses, so the hosted page = the tested page
# - writes _headers with COOP/COEP: without cross-origin isolation the browser disables WASM threads
#   and analysis falls back to 1 thread (~2x slower, see CLAUDE.md measurements)
# SKIP_FETCH=1 skips the vendor download (local check of the wrapping only).
set -euo pipefail
cd "$(dirname "$0")"
[ "${SKIP_FETCH:-0}" = 1 ] || bash fetch_vendor.sh
OUT=../dist_pages
rm -rf "$OUT"; mkdir -p "$OUT"
cp -r ./*.js core vendor "$OUT"/          # every app module (app, pipeline, media, layout, ...)
{
  printf '%s' '<!doctype html><html lang="ko"><head><meta charset=utf8><meta name=viewport content="width=device-width,initial-scale=1,viewport-fit=cover"><link rel="icon" href="data:,"><style>:root{color-scheme:light}body{margin:0;font:14px system-ui}img{max-width:100%}[hidden]{display:none!important}</style></head><body>'
  cat index.html
  printf '%s\n' '</body></html>'
} > "$OUT/index.html"
cat > "$OUT/_headers" <<'EOF'
/*
  Cross-Origin-Opener-Policy: same-origin
  Cross-Origin-Embedder-Policy: require-corp
EOF
# Cloudflare Pages rejects files over 25 MiB
big=$(find "$OUT" -type f -size +25M)
if [ -n "$big" ]; then echo "too large for Pages: $big" >&2; exit 1; fi
du -sh "$OUT"
