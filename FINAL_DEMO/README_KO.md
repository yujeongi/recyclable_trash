# 폐기물 분류기 FINAL_DEMO

Jetson Orin Nano에서 USB 카메라 영상을 분석하고, 같은 LAN의 브라우저에 실시간
분류 결과를 보여 주는 최종 데모 패키지입니다. 검증된 V16dp 추론/UI를 기준으로
실행 코드와 웹 자산을 정리했습니다. TensorRT 엔진은 용량과 하드웨어 종속성 때문에
저장소에 포함하지 않으며, 실행 전에 대상 Jetson 환경에 맞게 별도로 준비해야 합니다.

## 빠른 실행

```bash
cd FINAL_DEMO
./check_demo.sh
./start_demo.sh
```

정상 기동 후 `start_demo.sh`가 현재 장비의 접속 주소를 출력합니다. 같은 장비에서는
다음 주소로 접속할 수 있습니다.

```text
http://127.0.0.1:8088
```

다른 PC나 휴대폰에서는 출력된 `http://<Jetson-IP>:8088` 주소를 사용합니다.

종료:

```bash
./stop_demo.sh
```

디렉터리를 다른 위치로 이동하거나 이름을 바꿔도 실행할 수 있습니다. Python 코드는
현재 파일 위치를 기준으로 모델과 웹 파일을 찾고, 실행 스크립트도 자신의 위치로
자동 이동합니다.

## 화면 판정

- `RECYCLABLE`: 재활용 가능 품목
- `GENERAL TRASH`: 일반 쓰레기
- `MIXED`: 재활용/일반 쓰레기가 함께 검출됨
- `READY`: 검출 대기
- `REMOVE LABEL`: PET/플라스틱 라벨 제거 필요
- `LABEL REMOVED`: 라벨 제거 완료

## 운영 명령

```bash
# 상태
docker compose ps

# 최근 로그
docker compose logs --tail=100

# 실시간 로그
docker compose logs -f

# HTTP 상태
curl http://127.0.0.1:8088/healthz
```

로그는 `logs/v16_web.log`에도 저장됩니다.

## 주의 사항

- 데모는 `/dev/video0`, 호스트 포트 `8088`, NVIDIA runtime을 사용합니다.
- 다른 카메라 프로그램과 동시에 실행하지 마세요.
- `start_demo.sh`는 충돌 방지를 위해 이 데모와 알려진 구버전 컨테이너만
  정지합니다. 그 외 프로세스가 카메라나 포트를 사용하면 종료하지 않고 중단합니다.
- 시작에 실패하면 이번 실행에서 정지했던 구버전 컨테이너를 자동 복구합니다.
- TensorRT 엔진은 이 JetPack/TensorRT 환경용입니다. 다른 JetPack 버전에서는 원본
  모델로 엔진을 다시 빌드해야 할 수 있습니다.

## 구성

- `web_waste_sorter_v16.py`: 웹 서버와 카메라 추론 진입점
- `final_waste_sorter_v16.py`: 공통 판정/UI 로직
- `run_aihub_waste_tensorrt.py`: TensorRT 추론 모듈
- `run_v12_final_camera.py`: 일반 쓰레기 temporal filter/메타데이터 모듈
- `recycle_both_union.py`, `can_vinyl.py`: 후처리 모듈
- `engines/`: 별도로 준비해야 하는 배포용 TensorRT 엔진 4개
- `web_v16/`: 브라우저 UI
- `Dockerfile`, `docker-compose.yml`: 재현 가능한 실행 환경
- `requirements.txt`: venv에 설치할 Python 패키지
- `실행 방법.md`: 제출용 설치 및 실행 절차
- `SHA256SUMS.txt`: 배포 파일 무결성 목록

`final_waste_sorter_v15_config.json`이라는 내부 파일명은 검증된 판정 파라미터와의
호환성을 유지하기 위해 그대로 둔 것입니다. 실제 UI/실행 코드는 V16dp 최종본입니다.
