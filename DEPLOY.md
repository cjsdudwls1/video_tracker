# 클라우드 배포 (웹 편집기)

GPU 없이 CPU 서버 하나로 돌아감. 서버가 하는 일: 업로드 받기 → 720p 프록시 → 분석 → 내보내기 렌더.
편집 중 미리보기는 폰 브라우저가 직접 그려서 서버 부담이 거의 없음.

## 1. 서버 고르기

| 선택지 | 사양 | 비용 | 비고 |
|---|---|---|---|
| **Oracle Cloud Always Free** (Ampere A1) | 4 OCPU / 24GB RAM, ARM | 무료 | 가입 시 카드 인증 필요, 인기 리전은 자리 없을 때 있음. 춘천/서울 리전 |
| Hetzner CX32 | 4 vCPU / 8GB | 월 약 €7 | 독일/핀란드라 업로드 조금 느림 |
| AWS Lightsail / Vultr / 기타 VPS | 4 vCPU / 8GB 이상 | 월 $20~40 | 서울 리전 있음 |

메모리는 최소 4GB, **CPU 4코어 권장** (2코어면 분석·렌더가 2배 느림).
Render/Railway/Fly 무료 플랜은 CPU·메모리·디스크가 부족해서 비추.

예상 처리 시간 (4코어 기준, 1분 영상): 분석 약 1~2분, 내보내기(1080×1920) 약 4분.

## 2. 설치 (Ubuntu 22.04/24.04 서버)

```bash
# Docker
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker $USER && newgrp docker

# 코드
git clone https://github.com/cjsdudwls1/video_tracker.git
cd video_tracker
git checkout ccr-71a874a2-um0ywu        # main에 머지되기 전까지

# 설정: 비밀번호와 도메인
cat > .env <<'ENV'
VT_PASSWORD=여기에-비밀번호
DOMAIN=서버공인IP.sslip.io
ENV
#   도메인이 없으면 sslip.io가 공짜로 됨: IP가 1.2.3.4면 DOMAIN=1.2.3.4.sslip.io

docker compose up -d --build            # 첫 빌드 5~10분
```

방화벽에서 **80, 443 포트**를 열어야 함 (Oracle은 VCN 보안 목록 + 서버 내부 iptables 둘 다).

폰에서 `https://<DOMAIN>` 접속 → 비밀번호 입력 → 영상 올리기.
홈 화면에 추가(사파리 공유 → 홈 화면에 추가)하면 앱처럼 쓸 수 있음.

## 3. 운영

```bash
docker compose logs -f app      # 로그
docker compose pull && git pull && docker compose up -d --build   # 업데이트
du -sh data/                    # 영상이 쌓임 - 원본 + 프록시 + 내보낸 파일
```

- 데이터는 `./data/<프로젝트>/` 에 있음. 앱에서 삭제하면 폴더째 지워짐.
- 작업은 한 번에 하나씩 순서대로 처리 (CPU 하나를 나눠 쓰면 둘 다 느려지니까). 서버가 재시작되면 분석 중이던 건 자동으로 다시 시작.

## 4. 알려진 한계 (MVP)

- **업로드가 병목**: 4K 1분 영상은 300~400MB. LTE/와이파이에 따라 수 분. 최종 구조(폰에서 720p만 올리고 4K 렌더는 폰에서)로 가면 해결됨.
- 비밀번호 하나로 모두가 같은 목록을 봄 (계정 없음).
- iOS Safari에서 화면을 끄면 업로드가 끊길 수 있음 → 업로드 중엔 화면 켜두기.
