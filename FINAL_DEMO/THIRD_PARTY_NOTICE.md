# Third-party notice

`engines/multihead_fp16.engine`은 다음 저장소의 `weights/multihead.onnx`에서 변환된
TensorRT 엔진입니다.

- Repository: https://github.com/DongyangOne/2026expo_AI
- Retrieved from branch: `main`

2026-08-06 확인 당시 저장소 최상위에 LICENSE 파일이 없었습니다. 재배포 또는 상업적
사용 전 저장소 소유자에게 사용 허가와 배포 조건을 확인해야 합니다.

상태 모델 전처리는 해당 저장소 `app/services/inference.py`의 계약을 따릅니다:
12% padded crop, 224-pixel letterbox, ImageNet normalization, `dent`/`label` outputs.
