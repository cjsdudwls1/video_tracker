# 온디바이스 리프레임 (서버 없는 버전, 프로토타입)

분석(포즈 검출 → 추적 → 사람 구분 → 카메라 경로)과 내보내기(크롭 → 인코딩)를 **전부 폰 브라우저 안에서** 한다.
영상은 어디에도 업로드되지 않는다. 필요한 건 정적 파일 호스팅뿐.

- AI: YOLO11n-pose (ONNX Runtime Web, WebGPU가 있으면 GPU, 없으면 WASM/CPU)
- 영상: WebCodecs 하드웨어 디코드/인코드 (H.264 우선), 원본 오디오 그대로 복사
- 카메라 경로: HiGHS(wasm) — 서버판(scipy)과 같은 솔버라 결과가 같음
- 코드: `core/` = 서버판 Python을 그대로 옮긴 순수 로직 (`test/compare.mjs`로 Python과 대조 검증)

## PC에서 띄우고 폰으로 열기

```bash
git pull
ondevice/fetch_vendor.sh                 # 라이브러리 받기 (npm 필요, 처음 한 번)
python ondevice/test/serve.py 8765       # http://localhost:8765
```

폰은 **HTTPS 주소**로 열어야 한다 (WebGPU·WebCodecs는 보안 연결에서만 켜짐). 방법 두 가지:

1. **Cloudflare 임시 터널 (추천, 계정 불필요)**
   `cloudflared tunnel --url http://localhost:8765` → 출력되는 `https://….trycloudflare.com` 주소를 폰에서 연다.
   (설치: Windows `winget install Cloudflare.cloudflared`, Mac `brew install cloudflared`)
2. **같은 와이파이 + 크롬 플래그 (갤럭시 크롬만)**
   폰 크롬에서 `chrome://flags/#unsafely-treat-insecure-origin-as-secure` → `http://<PC의 IP>:8765` 입력 → 다시 시작.
   PC 쪽은 `serve.py`가 127.0.0.1에만 열리므로 이 방법을 쓸 땐 `0.0.0.0`으로 바꿔서 실행.

**상시 주소 (Cloudflare Pages):** 저장소를 Pages 에 연결하고 Build command `bash ondevice/build_pages.sh`, Build output directory `dist_pages`.
헤더(`_headers`)와 라이브러리 받기는 빌드 스크립트가 처리한다.

**다른 곳에 호스팅할 때:** CPU 멀티스레드를 쓰려면 페이지에 `Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Embedder-Policy: require-corp` 헤더가 있어야 한다(`serve.py`는 이미 붙임). 없으면 동작은 하지만 1스레드로 떨어져 분석이 느려진다.

## 측정용 URL 옵션

| 옵션 | 뜻 |
|---|---|
| `?threads=N` | WASM 스레드 수 (기본 `min(4, 코어 수)`, 교차 출처 격리일 때만) |
| `?size=480` | 입력 480 모델(`vendor/pose480.onnx`). 빠르지만 멀리 있는 작은 사람을 놓칠 수 있음 |
| `?latency=realtime` | 인코더 지연 모드 변경 |
| `?backend=wasm` | GPU 대신 CPU 강제 |
| `?planner=main` | 카메라 경로 계산(LP)을 워커 대신 페이지에서 (비교용. 계산하는 동안 화면이 멈춤) |

## 초안 옵션 (3단계 화면)

- 화면 비율: 원본(영상 자체 비율, 예 0.56 : 1) · 9:16 · 4:5 · 1:1 · 4:3 · 16:9
- 영상 배치 (`pipeline.js` `layoutPlan`):
  - 채움 · 따라가기: 기존 동작. 고른 비율로 잘라내며 사람을 따라감.
  - 끼움 · 전체: 원본 전체를 안 자르고 넣고, 남는 칸은 같은 영상을 흐리게 깔아 채움. 화면 크기·움직임 버튼은 비활성.
  - 쓰지 않는 버튼 줄(끼움의 화면 크기·움직임, 가운데의 움직임)은 눌린 표시 없이 잠기고, 측정 결과·저장 파일 이름에도 안 들어간다.
    파일 이름 예: 채움 `…_9x16_fill_normal_mid.mp4`, 가운데 `…_9x16_center_normal.mp4`, 끼움 `…_16x9_fit.mp4`.
  - 가운데 · 고정: 움직이지 않는 카메라(움직임 버튼 비활성). 따라갈 사람이 영상 내내 움직인 범위(박스 가장자리의 2~98번째 백분위)에
    화면 크기만큼의 여백을 더해 그 범위가 다 들어가는 가장 작은 크롭을 범위 가운데에 둔다(`layout.js` `stillCrop`). 고른 화면 크기보다 작아지지는 않음.
    가장 넓은 크롭으로도 범위가 안 들어가면(예: 세로 영상 → 16:9) 끼움처럼 크롭을 원본 밖으로 넓히고 남는 칸은 흐린 배경으로 채운다.
- 화면 크기: 가깝게(사람 주변 여백 1.3배, 서버판 기본값) · 보통(1.7배, 기본) · 넓게(줌 없음, 고른 비율로 자를 수 있는 가장 넓은 화면). 어느 쪽이든 원본보다 크게 잘라내지는 않음(줌 ≥ 1).
- 움직임 "많이": 이 페이지에서만 travel 0.8 · 줌 폭 ±25%로 더 키움(`pipeline.js` `TUNE`). `core/camera.js`의 `DRAFTS`는 서버판과 같은 값 그대로라 `compare.mjs` 대조에 영향 없음.
- 계산: 채움(따라가기)은 비율·화면 크기·사람이 바뀔 때 카메라 경로(LP)를 다시 푼다. 풀이는 `plan_worker.js`(Web Worker)에서 해서 화면이 멈추지 않고,
  그동안 미리보기 위에 "계산 중…"이 뜨고 버튼이 잠긴다. 고른 움직임 초안 하나를 먼저 풀어 보여 주고 나머지 둘은 두 번째 워커가 뒤에서 이어 푼다
  (탭한 쪽이 뒤 작업 뒤에 줄 서지 않게 워커를 둘로 나눔).
  결과는 `사람|비율|화면 크기`별로 기억해서 다시 고르면 바로 나온다. 끼움·가운데는 LP가 필요 없어 바로 나온다.
  워커를 못 띄우는 브라우저에선 예전처럼 페이지에서 풀고(그동안 멈춤), 나머지 초안은 고를 때 푼다.
- 잘림 안내: 지금 초안에서 따라가는 사람 전신이 다 보이는 장면(분석한 프레임 기준, 박스 98% 이상이 화면 안)이 90% 미만이면
  미리보기 아래에 "이 비율에선 머리·발이 잘려요 (전신이 다 보이는 장면 N%)"와 [끼움 · 전체로 바꾸기] 버튼이 뜬다(`layout.js` `coverage`).
  주로 옆이 잘리면 "양옆이", 둘 다면 "사람이"로 바뀐다. 예: 세로 영상(2인)을 16:9 채움으로 하면 0%.

## 테스트

```bash
node ondevice/test/compare.mjs duo <highs.mjs 경로>       # JS 포팅 vs Python (experiments/export_for_js.py 먼저)
python ondevice/test/e2e.py "http://127.0.0.1:8765/?backend=wasm" <영상.mp4> <결과폴더> [따라갈 id]
```
`?backend=wasm`은 GPU 대신 CPU로 강제(테스트용). 헤드리스 크로미움은 H.264를 못 열어서 테스트 영상은 VP9로 변환해 쓴다.

## 알려진 한계

- 첫 실행 때 약 40MB(AI 런타임 + 모델)를 받는다. 이후엔 브라우저 캐시.
- 아이폰은 iOS 26(사파리) 이상에서 GPU 사용. 그보다 낮으면 CPU로 느리게 동작.
- 효과(줌 펀치/틸트)와 키프레임 편집은 아직 서버판 편집기에만 있음 — 이 페이지는 속도·품질 측정용.
