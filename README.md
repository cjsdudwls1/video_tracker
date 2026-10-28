# video_tracker — 댄스 영상 자동 리프레이밍 (프로토타입)

고정 카메라로 찍은 연습 영상을 9:16 / 4:3 가상 카메라로 자동 크롭.
**분석(영상 → 크롭 키프레임 JSON)** 과 **렌더(JSON → 영상)** 가 완전히 분리돼 있음
(최종 구조: 서버가 720p 프록시로 분석 → 폰이 4K 원본에 JSON 적용).

## 웹 편집기 (폰 브라우저, VLLO식)

업로드 → 자동 분석 → 초안 3개 중 선택 → 타임라인에서 키프레임/효과 직접 수정 → 내보내기.
배포는 [DEPLOY.md](DEPLOY.md) (Docker, CPU 서버 하나).

```bash
.venv/bin/pip install -r requirements.txt
VT_PASSWORD=비밀번호 .venv/bin/uvicorn webapp.server:app --host 0.0.0.0 --port 8000
```

- 미리보기 화면: 드래그 = 위치, 두 손가락 = 줌 → 손을 떼면 현재 시점에 키프레임(◆, 파란색 = 직접 고친 것)
- 타임라인: 가운데 흰 선이 현재 시점, 노란 눈금 = 비트(진할수록 센 박자), ★ = 넣은 효과
- 효과 탭: 가장 가까운 비트에 펀치/틸트/둘 다, 세기 약·중·강 또는 비트 등급대로. "이 구간 센 비트에 모두"
- 초안 탭: 움직임 적게/보통/많이, 기본 줌, 따라갈 사람 → 다시 만들기 (효과는 유지)
- 9:16 / 4:3 각각 따로 편집·저장 (자동 저장)
- 내부 구조: 분석은 720p 프록시로 (CPU에서 빠름), 내보내기는 원본 해상도로. 키프레임 보간은
  `vt/keyframes.py`와 `webapp/static/app.js`가 같은 단조 3차 보간을 씀.
- 테스트: `python experiments/e2e_editor.py http://127.0.0.1:8000 <프로젝트id> <스크린샷폴더>` (폰 크기 헤드리스 크롬)

## 설치

```bash
python3 -m venv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # GPU면 CUDA 휠
.venv/bin/pip install -r requirements.txt
mkdir -p models && cd models && for m in yolo11s-pose.pt yolo11n-pose.pt; do
  curl -LO https://github.com/ultralytics/assets/releases/download/v8.3.0/$m; done
```
ffmpeg(ffprobe 포함)이 PATH에 있어야 함.

## 사용법

```bash
# 1) 솔로/2인: 자동 모드 (주 댄서 자동 선택, 뒤에 앉은 사람 등은 제외)
.venv/bin/python analyze.py samples/duo.mp4          # 초안 3개: low / mid / high (카메라 움직임 양), 줌 자동
#   out/duo/zoom_preview_9x16.jpg 보고 줌을 정해서 다시: 초안은 그 줌의 ±0/5/10% 안에서만 움직임
.venv/bin/python analyze.py samples/duo.mp4 --zoom 9:16=1.5 4:3=1.1
.venv/bin/python render.py samples/duo.mp4 out/duo/crop_9x16_mid_l1.json

# 2) 단체: ID 확인 후 지정 모드
.venv/bin/python analyze.py samples/group3_a.mp4 --list-ids    # out/group3_a/ids.jpg 보고 번호 고르기
.venv/bin/python analyze.py samples/group3_a.mp4 --targets 2
#    추적이 틀린 구간 수동 수정: 31.5초부터는 #3을 따라감
.venv/bin/python analyze.py samples/group3_a.mp4 --targets 2 --reassign 31.5=3

# 3) 효과는 원하는 곳에만 직접 추가 (자동 초안에는 효과 없음)
.venv/bin/python effects.py out/duo/crop_9x16_mid_l1.json --list                  # 비트 마커 보기
.venv/bin/python effects.py out/duo/crop_9x16_mid_l1.json --add 12.4 15.2:tilt --beats 20-28:3
.venv/bin/python render.py samples/duo.mp4 out/duo/crop_9x16_mid_l1_fx.json

# 4) 튜닝용 디버그 영상 (원본+bbox/ID/크롭박스 | 결과)
.venv/bin/python render.py samples/duo.mp4 out/duo/crop_9x16_normal_l1.json --debug
```

주요 옵션 (`analyze.py`)

| 옵션 | 기본값 | 의미 |
|---|---|---|
| `--aspect` | `9:16 4:3` | 출력 비율 (여러 개 가능, 비율별 JSON 생성) |
| `--preset` | `low mid high` | 자동 초안 (카메라 움직임 적음/보통/많음, 효과 없음 — 효과는 `effects.py`로 직접). 예전 자동효과 프리셋: `calm` `normal` `dynamic` (+비교용 `dyn_score` `dyn_rank` `dyn_tier`) |
| `--zoom` | 자동 | 초안 줌. `1.8` 또는 `9:16=1.8 4:3=1.2`. 1.0 = 그 비율의 가장 넓은 화면. 범위를 안 넘기므로 사람이 잘릴 수 있음 |
| `--smooth` | `l1` | `raw` `ema` `one_euro` `kalman` `deadzone` `l1` |
| `--max-upscale` | 없음 | 크롭이 출력보다 최대 몇 배 작아도 되는지. 기본은 제한 없음, 1.0 = 업스케일 금지 (4K 원본용) |
| `--overflow` | `pad` | 대상이 원본 프레임에 다 안 들어갈 때: `pad` = 크롭을 원본 밖까지 넓히고 흐린 배경으로 채움(아무도 안 잘림), `cut` = 프레임 안에 머물고 자름 |
| `--analysis-fps` | `10` | 포즈 분석 샘플링 fps |
| `--model` | `yolo11s-pose.pt` | `yolo11n-pose.pt`는 3배 빠르고 약간 부정확 |

탐지 결과는 `out/<영상>/dets.npz` 에 캐시되므로 프리셋/스무딩/타겟만 바꿔서 다시 돌리는 건 몇 초면 끝남.

## 출력물 (`out/<영상>/`)

- `crop_<비율>_<프리셋>_<스무딩>.json` — 렌더러 입력 (아래 형식)
- `ids.jpg` — 대상 고르기용: ID를 표시한 프레임 + 사람별 썸네일
- `ids_timeline.jpg` — ID별로 2초마다 썸네일. 한 줄 안에서 사람이 바뀌면 ID 스위칭 → `--reassign`으로 수정
- `analysis.json` — ID 목록, 재식별 리포트, 지표
- `*_debug.mp4` — 디버그 영상

### 크롭 JSON 형식

```json
{
  "version": 1,
  "source": {"width": 1080, "height": 1920, "fps": 29.98, "fps_str": "127500/4253", "n_frames": 850, ...},
  "aspect": "9:16",
  "output": {"width": 1080, "height": 1920},
  "params": {"preset": {...}, "smoothing": "l1", "max_upscale": 1.0, "targets": [1, 2]},
  "beats": {"tempo": 107.7, "punches": [], "markers": [{"t": 6.53, "rank": 0.99, "tier": 3}, ...]},
  "subject": [[0.21, 0.48, 0.79, 0.83], ...],      // 프레임별 대상 union box (정규화 x1,y1,x2,y2)
  "effects": [{"t": 9.89, "type": "both", "strength": "strong", "snapped": true}],  // _fx.json에만
  "frames": [{"t": 0.0, "cx": 0.5123, "cy": 0.4581, "w": 0.6012, "h": 0.6012, "angle": 0.0}, ...]
}
```
`cx, w`는 원본 표시 너비, `cy, h`는 표시 높이 기준 **정규화 좌표** (회전 메타데이터 적용 후).
그래서 720p 프록시로 분석하고 4K 원본에 그대로 적용 가능. `angle`은 도 단위.
프레임마다 1개 (원본 fps). 나중에 VLLO식 키프레임 UI가 필요하면 여기서 희소 키프레임을 뽑으면 됨.

## 구조

```
analyze.py / render.py        CLI
vt/video.py                   probe(회전 반영), 프레임/오디오 IO
vt/detect.py                  YOLO11-pose + BoT-SORT (고정 카메라 설정) → dets.npz
vt/appearance.py              옷 색 HSV 히스토그램 (머리/상체/하체), 가림 비율
vt/identity.py                오프라인 재식별: 영상별 임계값 보정 → 스왑 분리 → tracklet 스티칭
vt/signals.py                 대상 union box, 포즈 에너지, 이동량, librosa 비트
vt/smoothing.py               스무더 6종 (L1 최적 경로 = LP)
vt/camera.py                  줌 계획 (수용 제약, 해상도 하한, 비트 펀치, 틸트) + 위치 경로
vt/effects.py                 효과 레이어 (펀치/틸트를 사용자가 고른 위치에, 비트 스냅)
effects.py                    CLI
vt/keyframes.py               촘촘한 경로 <-> 편집용 키프레임 (RDP 단순화, 단조 3차 보간)
webapp/server.py              웹 편집기 백엔드 (FastAPI): 업로드, 프록시, 분석, bake, 내보내기
webapp/static/                편집기 화면 (HTML/CSS/JS, 빌드 없음)
vt/render.py                  warpAffine 1회 리샘플 + ffmpeg 인코딩 (오디오 복사)
vt/debug.py                   디버그 오버레이
experiments/                  비교 실험 (compare.py → results/metrics.csv, mosaic.py, render_all.sh)
results/REPORT.md             실험 결과
```
