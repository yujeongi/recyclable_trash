# AI 기반 실시간 재활용 쓰레기 분류 시스템

Jetson Orin Nano와 USB 카메라를 이용해 폐기물을 실시간 탐지하고, 재활용 가능 여부와 배출 상태를 웹 화면에 안내하는 엣지 AI 프로젝트입니다. TensorRT로 최적화한 여러 모델의 결과를 결합하고, 시간축 필터링과 품목별 판정 규칙을 적용해 실제 시연 환경에서 안정적으로 동작하도록 구성했습니다.

## 주요 기능

- 일반 쓰레기와 재활용품 실시간 객체 탐지
- 종이, 캔, 유리, PET, 플라스틱, 비닐 등 9개 재활용 분류 표시
- PET 라벨 제거 및 캔 찌그러짐 등 배출 상태 판정
- 여러 탐지 모델 결과의 union/ensemble 처리
- 최근 프레임 투표 기반 temporal filter로 오탐 억제
- 같은 네트워크의 PC·모바일에서 확인 가능한 실시간 웹 UI
- Docker Compose 기반 Jetson 배포와 상태 점검·자동 복구 스크립트

## 시스템 구성

```text
USB Camera
    │
    ▼
Jetson Orin Nano
    ├─ TensorRT object detection
    ├─ multi-model ensemble
    ├─ temporal filtering
    └─ waste/state decision
             │
             ▼
      Web UI (port 8088)
```

## 모델 성능 개선

동일 테스트 조건에서 V2부터 V2.4까지 비교했으며, 최종 V2.4가 가장 높은 성능을 기록했습니다.

| 버전 | Precision | Recall | mAP50 | mAP50-95 |
| --- | ---: | ---: | ---: | ---: |
| V2 | 0.713 | 0.682 | 0.650 | 0.472 |
| V2.1 | 0.857 | 0.803 | 0.830 | 0.590 |
| V2.2 | 0.818 | 0.787 | 0.840 | 0.596 |
| V2.3 | 0.755 | 0.793 | 0.814 | 0.583 |
| **V2.4** | **0.880** | **0.847** | **0.892** | **0.680** |

V2 대비 V2.4의 mAP50은 약 0.242, mAP50-95는 약 0.208 향상되었습니다.

![버전별 mAP 추이](./evaluation/gt4_v2_to_v24_map_trend.png)

![V2.4 정규화 혼동행렬](./evaluation/yolo_standard_plots/V2.4/confusion_matrix_normalized.png)

## 저장소 구성

```text
.
├── FINAL_DEMO/                 # Jetson 실시간 분류 및 웹 데모
│   ├── web_waste_sorter_v16.py # 웹 서버·카메라 진입점
│   ├── final_waste_sorter_v16.py
│   ├── run_aihub_waste_tensorrt.py
│   ├── run_v12_final_camera.py
│   ├── web_v16/                # 브라우저 UI
│   ├── Dockerfile
│   └── docker-compose.yml
└── evaluation/                 # 버전별 CSV 및 성능 시각화
```

## 실행 방법

### 요구 환경

- Jetson Orin Nano
- JetPack 6.2 / TensorRT 10.3
- Docker 및 NVIDIA Container Runtime
- `/dev/video0`으로 인식되는 USB 카메라
- 배포 환경에 맞게 변환한 TensorRT 엔진 4개

모델 엔진을 `FINAL_DEMO/engines/`에 배치한 후 실행합니다.

```bash
cd FINAL_DEMO
./check_demo.sh
./start_demo.sh
```

정상 실행 후 Jetson에서는 `http://127.0.0.1:8088`, 같은 LAN의 다른 장치에서는 `http://<Jetson-IP>:8088`로 접속합니다. 자세한 내용은 [실행 방법](./FINAL_DEMO/실행%20방법.md)을 참고하세요.

## 데이터셋과 모델 파일

이 저장소는 포트폴리오와 코드 리뷰에 필요한 소스, 설정, 문서, 평가 결과만 제공합니다. 원본 학습 데이터셋, 라벨링 이미지, TensorRT 엔진, 학습 가중치는 용량·라이선스·하드웨어 종속성 때문에 포함하지 않습니다.

- 데이터셋 이미지: Git에서 제외
- `*.pt`, `*.onnx`: 학습/변환 산출물로 제외
- `*.engine`: JetPack·TensorRT·GPU 환경에 맞춰 대상 Jetson에서 생성

제3자 모델 관련 사항은 [Third-party notice](./FINAL_DEMO/THIRD_PARTY_NOTICE.md)를 확인하세요.
