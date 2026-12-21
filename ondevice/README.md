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

## 초안 옵션 (3단계 화면)

- 화면 비율: 원본(영상 자체 비율, 예 0.56 : 1) · 9:16 · 4:5 · 1:1 · 4:3 · 16:9
- 영상 배치 (`pipeline.js` `layoutPlan`):
  - 채움 · 따라가기: 기존 동작. 고른 비율로 잘라내며 사람을 따라감.
  - 끼움 · 전체: 원본 전체를 안 자르고 넣고, 남는 칸은 같은 영상을 흐리게 깔아 채움. 화면 크기·움직임 버튼은 비활성.
  - 가운데 · 고정: 따라가기 계획의 중앙값 위치·크기에 고정된 카메라(움직임 버튼 비활성).
- 화면 크기: 가깝게(사람 주변 여백 1.3배, 서버판 기본값) · 보통(1.7배, 기본) · 넓게(줌 없음, 고른 비율로 자를 수 있는 가장 넓은 화면). 어느 쪽이든 원본보다 크게 잘라내지는 않음(줌 ≥ 1).
- 움직임 "많이": 이 페이지에서만 travel 0.8 · 줌 폭 ±25%로 더 키움(`pipeline.js` `TUNE`). `core/camera.js`의 `DRAFTS`는 서버판과 같은 값 그대로라 `compare.mjs` 대조에 영향 없음.

## 편집 (3단계, `edit.js`)

현직 댄서가 VLLO로 연습 영상을 다듬는 과정(앞부분 자르기 → 프레임 단위로 넘기며 박자에 줌 키프레임 → 내보내기)을 이 페이지 안에서 하도록 만든 것.

- **탐색**: 재생 위치 막대, ◁ ▷ 한 프레임씩(1/fps), −1초 / +1초, 시간 표시 `0:09.0 / 0:47.0`.
- **자르기**: 멈춘 곳에서 "여기부터" / "여기까지", "처음부터 끝까지"로 되돌림. 미리보기 재생은 자른 구간 안에서만(끝에서 멈추고, 다시 누르면 시작점부터).
  - 내보내기는 그 구간만: 영상은 첫 프레임이 0초, 디코딩은 시작점 앞의 키프레임부터(`media.js` `sampleRange`). 소리는 같은 구간의 AAC 프레임을 재인코딩 없이 복사.
  - 자동 "화면 크기"(줌)는 자른 구간의 사람 크기로 다시 계산(들어오는 걸음 등 잘라낸 부분이 줌을 넓히지 않게). 카메라 경로는 전체 영상으로 계획.
- **박자 효과** (소리 트랙이 없으면 숨김):
  - 박자 찾기: `core/beats.js` = 서버판 `vt/signals.music_beats`(librosa: 로그 멜 스펙트럴 플럭스 → 템포 자기상관 + 120 BPM 사전분포 → 동적계획 박자 추적)를 그대로 옮긴 것. 분석이 끝난 뒤 백그라운드(웹 워커)에서 돈다.
    시험 영상 3개(24·40·47초)에서 같은 소리를 넣으면 librosa와 템포·박자 위치·세기가 같음(`test/beats_compare.mjs`), 브라우저 디코딩(두 경로 모두)으로도 같음.
    소리 디코딩은 WebCodecs `AudioDecoder`, 없으면 AAC 프레임을 ADTS로 감싸 Web Audio `decodeAudioData`(`audio.js`, `?audio=adts`로 강제). 22050Hz 모노로 리샘플.
  - 박자 등급: 박자 세기(±50ms 안 최대 onset ÷ 98 백분위) × 춤 에너지(따라가는 사람 관절 속도, 서버판 `camera.beat_scores`와 같은 식) 순위로 3 = 상위 10% · 2 = 25% · 1 = 55% · 0 = 나머지. 순위는 자른 구간 안에서 매김.
  - 자동: 없음 / 센 박자만(등급 ≥ 2) / 박자마다(등급 ≥ 1). 세기: 약 · 중 · 강 · 박자 세기대로(등급 3→강, 2→중, 1·0→약). 종류: 줌 / 줌+기울기.
  - 세기 표(이 페이지 전용, `core/effects.js` `STRENGTH`): 크롭 축소 약 0.10 · 중 0.18 · 강 0.25 (= 줌 111% · 122% · 133%), 기울기 2° · 3.5° · 5°. 서버판(0.08/0.13/0.18)은 그대로.
  - 모양은 서버판 `vt/effects.py`와 같음: 박자 0.07초 전부터 올라가 박자에 최대, 줌은 0.24초 · 기울기는 0.53초 시간상수로 풀림. 사람이 잘리지 않게 줌을 제한(protect_body), 기울일 땐 화면 밖이 안 보이게 최대 20%까지 더 확대.
    이 페이지에서 더한 것: 줄어든 크롭을 원래 크롭 안에서 사람 쪽으로 옮김(편집자가 손으로 위치를 맞추던 것).
  - 박자 표시줄: 현재 위치 앞뒤 8초. 막대 = 박자(진하기·높이 = 세기), ★ = 효과(✦ = 줌+기울기), 빨간 선 = 지금, 회색 = 잘라낸 부분. 탭하면 그 시점으로, 끌면 앞뒤로 이동.
  - "★ 여기에 효과": 지금 프레임에 효과(±0.15초 안에 박자가 있으면 박자에 맞춤). "여기 효과 빼기": ±0.5초 안의 가장 가까운 효과를 뺌. 자동으로 채운 목록 위에 더하고 빼는 방식.
  - 미리보기에 바로 보이고 내보내기에 그대로 들어감. 측정 결과 JSON에 `beats`(템포·개수·디코더·걸린 시간), `effects`, `trim`.

## 테스트

```bash
node ondevice/test/compare.mjs duo <highs.mjs 경로>       # JS 포팅 vs Python (experiments/export_for_js.py 먼저)
python ondevice/test/beats_ref.py clip.mp4 out/clip_beats.json   # 서버판 박자(librosa) 내보내기
node ondevice/test/beats_compare.mjs clip.mp4 out/clip_beats.json [페이지 박자.json]   # core/beats.js vs librosa
python ondevice/test/effects_ref.py out/effects_ref.json && node ondevice/test/effects_compare.mjs out/effects_ref.json   # core/effects.js vs vt/effects.py
python ondevice/test/e2e.py "http://127.0.0.1:8765/?backend=wasm" <영상.mp4> <결과폴더> [따라갈 id]
```
`?backend=wasm`은 GPU 대신 CPU로 강제(테스트용). 헤드리스 크로미움은 H.264를 못 열어서 테스트 영상은 VP9로 변환해 쓴다.

## 알려진 한계

- 첫 실행 때 약 40MB(AI 런타임 + 모델)를 받는다. 이후엔 브라우저 캐시.
- 아이폰은 iOS 26(사파리) 이상에서 GPU 사용. 그보다 낮으면 CPU로 느리게 동작.
- 효과는 박자 위치에 넣고 빼는 것까지. 키프레임을 직접 그리는 편집(위치·크기 값 조절)은 서버판 편집기에만 있음.
- 내보낸 MP4에는 편집 목록(edit list)을 못 써서(mp4-muxer), 원본 편집 목록이 건너뛰는 AAC 앞부분(인코더 지연, 시험 영상은 2112샘플 ≈ 48ms)은 그 프레임을 빼서 맞춤.
  이전 버전은 이걸 무시해서 내보낸 영상의 소리가 48ms 늦었음(ffmpeg 상호상관으로 잼). 지금은 자르지 않으면 1.5ms, 자르면 AAC 프레임 단위라 ±12ms 안.
- 미리보기 재생은 자른 끝에서 멈추지만 화면 갱신 주기만큼(보통 1프레임, 느린 기기에선 몇 프레임) 넘어갈 수 있음. 내보내기는 정확히 자른 구간만.
- 아이폰(카톡 인앱 브라우저 포함)에서 `AudioDecoder`가 없으면 ADTS + `decodeAudioData`로 디코딩함. 이 경로가 실제 아이폰에서 되는지는 확인 안 함(PC 크롬에서 강제로만 확인). 실패하면 박자 효과 칸에 이유가 뜨고 나머지 기능은 그대로.
