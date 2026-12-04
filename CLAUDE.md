# video_tracker — 작업 맥락 (다음 세션용)

댄스 연습 영상(고정 카메라)을 9:16 등 가상 카메라로 자동 크롭하는 프로젝트. 답변은 한국어로.
마지막 갱신: 2026-11-12 (로컬 PC 세션 → 클라우드 세션으로 넘김).

## 두 갈래

| 갈래 | 위치 | 상태 |
|---|---|---|
| 서버판 (Python, YOLO11s-pose + BoT-SORT + scipy/HiGHS 경로 최적화) | `analyze.py` `render.py` `effects.py` `vt/` `webapp/` (VLLO식 폰 웹 편집기, `DEPLOY.md`) | MVP 완성. 사용법은 `README.md` |
| **온디바이스판** (서버 없이 폰 브라우저에서 분석·내보내기 전부) | `ondevice/` (`ondevice/README.md`) | **현재 주력.** 지인 실사용 피드백 반영 중 |

방향: 서버 비용 없이 출시하려고 온디바이스판을 폰에서 실측하며 다듬는 단계.

## 브랜치

- 기본 브랜치: `ccr-71a874a2-um0ywu` (9290c78, 온디바이스 첫 검증까지)
- 작업 브랜치: `claude/ondevice-speed` (푸시됨, 머지 안 함) — 이 파일도 여기 있음
  - 066661c WASM 멀티스레드(기본 `min(4, 코어)`), 단계별 시간 측정, `?size=480`
  - 1c199da 1차 피드백: 화면 크기 가깝게/보통/넓게, 비율 4:5·1:1·16:9, "많이" 움직임 강화
  - 5d3032a 2차 피드백: 비율 "원본", 영상 배치 채움·따라가기 / 끼움·전체(블러 배경) / 가운데·고정
  - 그 뒤: 이 CLAUDE.md, `ondevice/test/layout_e2e.py`

## 온디바이스판 구조 (요약)

- `core/` = 서버판 Python 로직을 그대로 옮긴 순수 JS. `core/camera.js`의 `DRAFTS`는 서버판과 **같은 값 유지**
  (`test/compare.mjs`로 Python과 대조). 온디바이스 전용 조정은 `pipeline.js`의 `TUNE`에만.
- `pipeline.js`: `makeDrafts(A, targets, aspect, zoom, framing)`, `layoutPlan(plan, layout, aspect, W, H)`
- `app.js`: 상태 `S`(aspect/layout/framing/draft/cur), 미리보기·내보내기, 리포트(JSON) 복사 버튼
- `media.js`: WebCodecs 디코드/인코드 + mp4box/mp4-muxer
- `vendor/`: `pose.onnx`, `pose480.onnx`만 커밋됨. 나머지(onnxruntime-web 등 ~30MB)는 **`ondevice/fetch_vendor.sh`로 받아야 함** (npm 필요)

## 실측 기록 (실제로 잰 값만)

갤럭시 A55, 28.4초 영상(284프레임), 640 입력 분석 시간:
1스레드 203초 / 2스레드 125초 / 4스레드 88~92초 / 6스레드 214초(그래서 상한 4) / 480 입력+4스레드 62초(작은 세 번째 인물 놓침 → 기본값 아님).
내보내기 22~27초, 대부분 인코더 대기(realtime 모드 효과 없음). WebGPU: `navigator.gpu`는 있으나 어댑터 null(Xclipse 530), 원인 미확인.

5d3032a 검증(PC 헤드리스 Chrome, wasm 4스레드, 1080x1920 실영상): 분석 137초.
원본/채움 내보내기 1080x1920 7.0초, 16:9/끼움 1078x606 6.6초. 끼움은 크롭 고정·크기/움직임 버튼 비활성, 가운데는 카메라 고정 확인.
**폰에서는 5d3032a 미검증.** 콘솔에 정체 미확인 404 하나(파비콘 추정, 확인 안 함), getImageData willReadFrequently 경고.

## 피드백 이력 (테스터 = 사용자 여자친구, 아이폰 카톡 인앱 브라우저)

1. "너무 확대됨 · 비율 더 · '많이'는 줌 움직임이 적음" → 1c199da
2. 다른 앱 설정 화면 캡처(첫 장면 비율 / 4:5 / 1:1 / 16:9, 영상 배치 끼움·채움·가운데)를 보내며 "화면 비율 요것도 포함해서 디벨롭" → 5d3032a
3. **대기 중:** 5d3032a 재테스트 판정. 다음 피드백이 오면 여기에 이어 적기.

## 테스트 방법

```bash
ondevice/fetch_vendor.sh                                   # 처음 한 번
python ondevice/test/serve.py 8765                          # COOP/COEP 헤더 붙여 서빙(멀티스레드 필수 조건)
node ondevice/test/compare.mjs duo <highs.mjs 경로>          # JS vs Python 대조
python ondevice/test/layout_e2e.py "http://127.0.0.1:8765/?backend=wasm" clip.mp4 out/   # 3단계 버튼 조합 점검
```
- 헤드리스 검사는 Playwright `channel="chrome"`(실제 Chrome, H.264 가능). 번들 Chromium은 H.264를 못 열어 VP9 변환 필요.
- 클라우드 환경에서 Chrome 설치가 안 되면 VP9 테스트 영상 + 번들 Chromium으로 대체.

## 폰 테스트 호스팅 (클라우드에서 할 때 주의)

- 로컬 PC 시절: `serve.py 8765` + `cloudflared tunnel --url http://localhost:8765` → trycloudflare HTTPS 주소를 폰에 전달. 주소는 켤 때마다 바뀜. **PC를 끄면 이 주소는 죽음.**
- 클라우드 세션은 폰·adb에 접근 못 하고, 세션 컨테이너에서 띄운 터널은 세션이 끝나면 사라짐.
  상시 주소가 필요하면 정적 호스팅이 필요함. 조건: HTTPS + `Cross-Origin-Opener-Policy: same-origin` + `Cross-Origin-Embedder-Policy: require-corp`
  (없으면 1스레드로 떨어져 분석이 약 2배 이상 느려짐 — 위 실측 기준).
- **2026-12-04 결정: Cloudflare Pages** (사용자 선택). `ondevice/build_pages.sh` → `dist_pages/`(index.html 을 serve.py 와 같은 껍데기로 감쌈 + `_headers` 에 COOP/COEP + 빈 파비콘으로 404 제거).
  Pages 설정: Git 연동, 브랜치 `claude/ondevice-speed`, Build command `bash ondevice/build_pages.sh`, Output `dist_pages`.
  **상시 주소: https://video-tracker-b74.pages.dev** (12-04 연결, 프로젝트명 video-tracker). 브랜치 push 마다 자동 재배포.
  환경변수 `SKIP_DEPENDENCY_INSTALL=1`(루트 requirements.txt 의 torch 등을 Pages 가 설치하지 않게). 배포본에서 crossOriginIsolated=true, 콘솔 오류 0 확인.
- 큰 파일 주의: onnxruntime wasm은 14MB씩 두 조각(`ort-wasm.part0/1`)으로 나눠 JS에서 합침(파일당 15MB 제한 대비).

## 지켜야 할 것

- 테스트에 쓴 개인 영상(사용자 폰의 카톡 영상 등)은 **커밋·공개 URL 노출 금지**. `samples/*.mp4`, `out/`은 gitignore됨.
- 수치는 실제로 잰 것만 말하고, 안 잰 건 "확인 안 함 / 추정"으로 표시.
- 기본 브랜치 직접 푸시·머지·force-push 금지. 작업은 `claude/` 브랜치 + draft PR.
- 커밋 트레일러: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`
