#!/usr/bin/env python3
"""TensorRT runner for the AIHub waste detector and crop state model.

The detector engine returns raw YOLOv7 predictions without NMS:
    [1, 25200, 14] = xywh + objectness + 9 class scores

This runner targets the TensorRT 10 I/O-tensor API installed on this Jetson and
uses the CUDA runtime through ctypes, avoiding PyCUDA or a large framework.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

try:
    import cv2
    import numpy as np
    import tensorrt as trt
except Exception as exc:
    raise SystemExit(
        "필수 패키지를 불러오지 못했습니다. 이 작업 폴더의 .venv/bin/python을 사용하세요.\n"
        f"원인: {type(exc).__name__}: {exc}"
    ) from exc

from can_vinyl import CanVinylVerifier, OpenCVDnnCanVinylVerifier


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DETECTOR_ENGINE = BASE_DIR / "engines" / "trash_fp16.engine"
DEFAULT_STATE_ENGINE = BASE_DIR / "engines" / "multihead_fp16.engine"
DEFAULT_VERIFIER_ONNX = BASE_DIR / "can_vinyl_verifier.onnx"
DEFAULT_VERIFIER_ENGINE = BASE_DIR / "engines" / "can_vinyl_verifier_fp16.engine"

CLASS_NAMES_ASCII = [
    "paper",
    "paper_pack_or_cup",
    "can",
    "glass",
    "PET",
    "plastic",
    "vinyl",
    "styrofoam",
    "battery",
]
CLASS_NAMES_KO = [
    "종이",
    "종이팩·종이컵",
    "캔류",
    "유리류",
    "페트",
    "플라스틱",
    "비닐",
    "스티로폼",
    "건전지",
]
GUIDANCE_KO = {
    0: "물기·오염 여부를 확인하고 깨끗한 종이만 분리배출",
    1: "내용물을 비우고 세척·건조한 뒤 지역 기준 확인",
    2: "내용물을 비우고 헹군 뒤 다른 재질 부품 분리",
    3: "내용물을 비우고 뚜껑 등 다른 재질 분리",
    4: "내용물을 비우고 라벨·뚜껑 제거 여부 확인",
    5: "내용물·이물질을 제거하고 재질 표시 확인",
    6: "이물질을 제거하고 깨끗하고 마른 상태인지 확인",
    7: "테이프·라벨·이물질을 제거하고 오염 여부 확인",
    8: "일반 배출 금지, 폐건전지 전용 수거함 이용",
}
COLORS = [
    (80, 180, 80),
    (80, 210, 180),
    (30, 190, 240),
    (180, 180, 80),
    (255, 120, 40),
    (220, 80, 220),
    (160, 80, 240),
    (220, 220, 120),
    (80, 80, 255),
]


@dataclass
class Detection:
    box: np.ndarray
    score: float
    class_id: int
    source: str = "trash"
    has_label: bool | None = None
    label_confidence: float | None = None
    is_dented: bool | None = None
    dent_confidence: float | None = None
    original_class_id: int | None = None
    verifier_can_probability: float | None = None
    verifier_vinyl_probability: float | None = None
    verifier_other_probability: float | None = None
    verifier_prediction: str = "disabled"
    was_overridden: bool = False
    override_reason: str = "verifier_disabled"
    verifier_ms: float = 0.0


@dataclass
class FrameTimings:
    detector_preprocess_ms: float = 0.0
    detector_inference_ms: float = 0.0
    detector_postprocess_ms: float = 0.0
    verifier_ms: float = 0.0
    state_preprocess_ms: float = 0.0
    state_inference_ms: float = 0.0
    state_postprocess_ms: float = 0.0
    total_ms: float = 0.0


class CudaRuntime:
    """Small checked wrapper around the CUDA runtime API."""

    MEMCPY_HOST_TO_DEVICE = 1
    MEMCPY_DEVICE_TO_HOST = 2

    def __init__(self) -> None:
        self.lib = ctypes.CDLL("libcudart.so")
        self.lib.cudaGetErrorString.argtypes = [ctypes.c_int]
        self.lib.cudaGetErrorString.restype = ctypes.c_char_p
        self.lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.lib.cudaMalloc.restype = ctypes.c_int
        self.lib.cudaFree.argtypes = [ctypes.c_void_p]
        self.lib.cudaFree.restype = ctypes.c_int
        self.lib.cudaMemcpyAsync.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.lib.cudaMemcpyAsync.restype = ctypes.c_int
        self.lib.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self.lib.cudaStreamCreate.restype = ctypes.c_int
        self.lib.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
        self.lib.cudaStreamDestroy.restype = ctypes.c_int
        self.lib.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
        self.lib.cudaStreamSynchronize.restype = ctypes.c_int
        self.stream = ctypes.c_void_p()
        self._check(self.lib.cudaStreamCreate(ctypes.byref(self.stream)), "cudaStreamCreate")

    def _check(self, code: int, operation: str) -> None:
        if code:
            message = self.lib.cudaGetErrorString(code)
            detail = message.decode("utf-8", errors="replace") if message else "unknown"
            raise RuntimeError(f"{operation} 실패: CUDA {code} ({detail})")

    def malloc(self, size: int) -> ctypes.c_void_p:
        pointer = ctypes.c_void_p()
        self._check(self.lib.cudaMalloc(ctypes.byref(pointer), size), "cudaMalloc")
        return pointer

    def free(self, pointer: ctypes.c_void_p) -> None:
        if pointer and pointer.value:
            self._check(self.lib.cudaFree(pointer), "cudaFree")

    def copy_to_device(self, destination: ctypes.c_void_p, source: np.ndarray) -> None:
        self._check(
            self.lib.cudaMemcpyAsync(
                destination,
                ctypes.c_void_p(source.ctypes.data),
                source.nbytes,
                self.MEMCPY_HOST_TO_DEVICE,
                self.stream,
            ),
            "cudaMemcpyAsync(H2D)",
        )

    def copy_to_host(self, destination: np.ndarray, source: ctypes.c_void_p) -> None:
        self._check(
            self.lib.cudaMemcpyAsync(
                ctypes.c_void_p(destination.ctypes.data),
                source,
                destination.nbytes,
                self.MEMCPY_DEVICE_TO_HOST,
                self.stream,
            ),
            "cudaMemcpyAsync(D2H)",
        )

    def synchronize(self) -> None:
        self._check(self.lib.cudaStreamSynchronize(self.stream), "cudaStreamSynchronize")

    def close(self) -> None:
        if self.stream and self.stream.value:
            self._check(self.lib.cudaStreamDestroy(self.stream), "cudaStreamDestroy")
            self.stream = ctypes.c_void_p()


class TensorRTSession:
    """A fixed-shape, single-input TensorRT 10 execution session."""

    def __init__(self, engine_path: Path, expected_input_shape: tuple[int, ...]) -> None:
        if not engine_path.is_file():
            raise FileNotFoundError(f"TensorRT 엔진이 없습니다: {engine_path}")
        self.engine_path = engine_path
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(engine_path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"TensorRT 엔진 역직렬화 실패: {engine_path}")
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError(f"TensorRT 실행 context 생성 실패: {engine_path}")

        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.input_names = [
            name for name in names
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
        ]
        self.output_names = [
            name for name in names
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT
        ]
        if len(self.input_names) != 1:
            raise RuntimeError(f"입력 tensor가 하나가 아닙니다: {self.input_names}")
        self.input_name = self.input_names[0]
        engine_input_shape = tuple(self.engine.get_tensor_shape(self.input_name))
        if any(dimension < 0 for dimension in engine_input_shape):
            if not self.context.set_input_shape(self.input_name, expected_input_shape):
                raise RuntimeError(
                    f"입력 shape 설정 실패: {self.input_name}={expected_input_shape}"
                )
        elif engine_input_shape != expected_input_shape:
            raise RuntimeError(
                f"엔진 입력 shape 불일치: {engine_input_shape} != {expected_input_shape}"
            )
        self.input_shape = expected_input_shape
        self.input_dtype = np.dtype(trt.nptype(self.engine.get_tensor_dtype(self.input_name)))

        self.cuda = CudaRuntime()
        self.device_buffers: dict[str, ctypes.c_void_p] = {}
        self.host_outputs: dict[str, np.ndarray] = {}
        input_bytes = int(np.prod(expected_input_shape)) * self.input_dtype.itemsize
        self.device_buffers[self.input_name] = self.cuda.malloc(input_bytes)
        for name in self.output_names:
            shape = tuple(self.context.get_tensor_shape(name))
            if any(dimension < 0 for dimension in shape):
                raise RuntimeError(f"해결되지 않은 출력 shape: {name}={shape}")
            dtype = np.dtype(trt.nptype(self.engine.get_tensor_dtype(name)))
            output = np.empty(shape, dtype=dtype)
            self.host_outputs[name] = output
            self.device_buffers[name] = self.cuda.malloc(output.nbytes)
        for name, pointer in self.device_buffers.items():
            if not self.context.set_tensor_address(name, pointer.value):
                raise RuntimeError(f"TensorRT tensor 주소 설정 실패: {name}")

        description = ", ".join(
            f"{name}:{tuple(self.context.get_tensor_shape(name))}/"
            f"{np.dtype(trt.nptype(self.engine.get_tensor_dtype(name))).name}"
            for name in names
        )
        print(f"[engine] {engine_path} | {description}")

    def infer(self, tensor: np.ndarray) -> dict[str, np.ndarray]:
        contiguous = np.ascontiguousarray(tensor, dtype=self.input_dtype)
        if tuple(contiguous.shape) != self.input_shape:
            raise ValueError(
                f"입력 shape 불일치: {tuple(contiguous.shape)} != {self.input_shape}"
            )
        self.cuda.copy_to_device(self.device_buffers[self.input_name], contiguous)
        if not self.context.execute_async_v3(self.cuda.stream.value):
            raise RuntimeError(f"TensorRT 추론 실패: {self.engine_path}")
        for name, output in self.host_outputs.items():
            self.cuda.copy_to_host(output, self.device_buffers[name])
        self.cuda.synchronize()
        return {name: output.copy() for name, output in self.host_outputs.items()}

    def close(self) -> None:
        for pointer in self.device_buffers.values():
            self.cuda.free(pointer)
        self.device_buffers.clear()
        self.cuda.close()


class TensorRTDetector:
    IMAGE_SIZE = 640

    def __init__(self, engine_path: Path, name: str = "trash") -> None:
        self.name = name
        self.session = TensorRTSession(engine_path, (1, 3, self.IMAGE_SIZE, self.IMAGE_SIZE))
        if self.session.input_name != "images":
            raise RuntimeError(f"검출 입력 이름이 images가 아닙니다: {self.session.input_name}")
        if self.session.output_names != ["predictions"]:
            raise RuntimeError(
                f"검출 출력 이름이 predictions가 아닙니다: {self.session.output_names}"
            )
        output_shape = tuple(self.session.host_outputs["predictions"].shape)
        if output_shape != (1, 25200, 14):
            raise RuntimeError(f"검출 출력 shape 불일치: {output_shape}")

    def infer(
        self,
        image: np.ndarray,
        conf_threshold: float,
        paper_conf_threshold: float,
        can_conf_threshold: float,
        vinyl_conf_threshold: float,
        iou_threshold: float,
        multi_label: bool,
    ) -> tuple[list[Detection], tuple[float, float, float]]:
        start = time.perf_counter()
        tensor, ratio, pad = letterbox_tensor(image, self.IMAGE_SIZE)
        after_preprocess = time.perf_counter()
        outputs = self.session.infer(tensor)
        after_inference = time.perf_counter()
        detections = decode_predictions(
            outputs["predictions"],
            image.shape[:2],
            ratio,
            pad,
            conf_threshold,
            paper_conf_threshold,
            can_conf_threshold,
            vinyl_conf_threshold,
            iou_threshold,
            self.name,
            multi_label,
        )
        end = time.perf_counter()
        return detections, (
            (after_preprocess - start) * 1000.0,
            (after_inference - after_preprocess) * 1000.0,
            (end - after_inference) * 1000.0,
        )

    def close(self) -> None:
        self.session.close()


class TensorRTStateClassifier:
    STATE_SIZE = 224
    BOX_PAD = 0.12
    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    LABEL_CLASS_IDS = {4, 5}
    DENT_CLASS_IDS = {2, 4}

    def __init__(self, engine_path: Path, confidence: float) -> None:
        self.confidence = confidence
        self.session = TensorRTSession(engine_path, (1, 3, self.STATE_SIZE, self.STATE_SIZE))
        if self.session.input_name != "img":
            raise RuntimeError(f"상태 입력 이름이 img가 아닙니다: {self.session.input_name}")
        if set(self.session.output_names) != {"dent", "label"}:
            raise RuntimeError(f"상태 출력에 dent/label이 없습니다: {self.session.output_names}")
        for name in ("dent", "label"):
            shape = tuple(self.session.host_outputs[name].shape)
            if shape != (1, 2):
                raise RuntimeError(f"상태 출력 shape 불일치: {name}={shape}")

    @staticmethod
    def _softmax(logits: np.ndarray) -> tuple[int, float]:
        values = np.asarray(logits, dtype=np.float64).reshape(-1)
        shifted = values - values.max()
        probabilities = np.exp(shifted) / np.exp(shifted).sum()
        class_id = int(probabilities.argmax())
        return class_id, float(probabilities[class_id])

    @classmethod
    def _letterbox(cls, crop: np.ndarray) -> np.ndarray:
        height, width = crop.shape[:2]
        scale = cls.STATE_SIZE / max(height, width)
        new_height = max(1, int(height * scale))
        new_width = max(1, int(width * scale))
        resized = cv2.resize(crop, (new_width, new_height), interpolation=cv2.INTER_AREA)
        canvas = np.full((cls.STATE_SIZE, cls.STATE_SIZE, 3), 114, dtype=np.uint8)
        top = (cls.STATE_SIZE - new_height) // 2
        left = (cls.STATE_SIZE - new_width) // 2
        canvas[top : top + new_height, left : left + new_width] = resized
        return canvas

    def apply(self, image: np.ndarray, detection: Detection) -> tuple[float, float, float]:
        if detection.class_id not in self.LABEL_CLASS_IDS | self.DENT_CLASS_IDS:
            return 0.0, 0.0, 0.0
        start = time.perf_counter()
        image_height, image_width = image.shape[:2]
        x1, y1, x2, y2 = detection.box.astype(np.float32)
        box_width, box_height = x2 - x1, y2 - y1
        x1 = max(0, int(x1 - box_width * self.BOX_PAD))
        y1 = max(0, int(y1 - box_height * self.BOX_PAD))
        x2 = min(image_width, int(x2 + box_width * self.BOX_PAD))
        y2 = min(image_height, int(y2 + box_height * self.BOX_PAD))
        if x2 <= x1 or y2 <= y1:
            return 0.0, 0.0, 0.0

        crop = self._letterbox(image[y1:y2, x1:x2])
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = ((rgb - self.MEAN) / self.STD).transpose(2, 0, 1)[None]
        tensor = np.ascontiguousarray(tensor, dtype=np.float32)
        after_preprocess = time.perf_counter()
        outputs = self.session.infer(tensor)
        after_inference = time.perf_counter()

        dent_id, dent_confidence = self._softmax(outputs["dent"][0])
        label_id, label_confidence = self._softmax(outputs["label"][0])
        if detection.class_id in self.DENT_CLASS_IDS:
            detection.dent_confidence = dent_confidence
            detection.is_dented = (
                bool(dent_id) if dent_confidence >= self.confidence else None
            )
        if detection.class_id in self.LABEL_CLASS_IDS:
            detection.label_confidence = label_confidence
            detection.has_label = (
                bool(label_id) if label_confidence >= self.confidence else None
            )
        end = time.perf_counter()
        return (
            (after_preprocess - start) * 1000.0,
            (after_inference - after_preprocess) * 1000.0,
            (end - after_inference) * 1000.0,
        )

    def close(self) -> None:
        self.session.close()


class TensorRTCanVinylVerifier(CanVinylVerifier):
    """TensorRT backend using the same fixed-shape session as existing models."""

    def __init__(
        self,
        engine_path: Path,
        can_threshold: float = 0.75,
        vinyl_threshold: float = 0.80,
    ) -> None:
        super().__init__(can_threshold, vinyl_threshold)
        self.path = engine_path
        self.session = TensorRTSession(engine_path, (1, 3, 224, 224))
        if self.session.input_name != "images":
            raise RuntimeError(
                f"verifier 입력 이름이 images가 아닙니다: {self.session.input_name}"
            )
        if self.session.output_names != ["logits"]:
            raise RuntimeError(
                f"verifier 출력 이름이 logits가 아닙니다: {self.session.output_names}"
            )
        if tuple(self.session.host_outputs["logits"].shape) != (1, 3):
            raise RuntimeError(
                "verifier 출력 shape 불일치: "
                f"{self.session.host_outputs['logits'].shape}"
            )
        print(
            f"[can-vinyl-verifier] {engine_path} | backend=tensorrt "
            "| input=images:[1,3,224,224] | output=logits:[1,3]"
        )

    def infer_logits(self, tensor: np.ndarray) -> np.ndarray:
        return self.session.infer(tensor)["logits"]

    def close(self) -> None:
        self.session.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AIHub waste TensorRT camera/image/video inference"
    )
    parser.add_argument("--engine", type=Path, default=DEFAULT_DETECTOR_ENGINE)
    parser.add_argument("--state-engine", type=Path, default=DEFAULT_STATE_ENGINE)
    parser.add_argument(
        "--can-vinyl-verifier",
        type=Path,
        default=(DEFAULT_VERIFIER_ENGINE if DEFAULT_VERIFIER_ENGINE.is_file() else DEFAULT_VERIFIER_ONNX),
        help="can/vinyl verifier .engine or .onnx path",
    )
    parser.add_argument("--can-threshold", type=float, default=0.75)
    parser.add_argument("--vinyl-threshold", type=float, default=0.80)
    parser.add_argument("--disable-can-vinyl-verifier", action="store_true")
    parser.add_argument("--source", default="0", help="camera index, image, or video")
    parser.add_argument("--save", type=Path, help="annotated image/video output")
    parser.add_argument("--class-map", type=Path, help="optional class_map_ko.json")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--paper-conf", type=float, default=0.18)
    parser.add_argument("--can-conf", type=float, default=0.18)
    parser.add_argument("--vinyl-conf", type=float, default=0.20)
    parser.add_argument(
        "--paper-vinyl-conf",
        type=float,
        default=None,
        help="legacy option: set paper and vinyl thresholds together",
    )
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--state-conf", type=float, default=0.60)
    parser.add_argument("--no-state", action="store_true")
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--multi-label", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0, help="0 means unlimited")
    parser.add_argument("--max-seconds", type=float, default=0.0, help="0 means unlimited")
    parser.add_argument(
        "--warmup", type=int, default=10, help="model warm-up runs before input processing"
    )
    args = parser.parse_args()
    if args.paper_vinyl_conf is not None:
        args.paper_conf = args.paper_vinyl_conf
        args.vinyl_conf = args.paper_vinyl_conf
    for name, value in (
        ("--conf", args.conf),
        ("--paper-conf", args.paper_conf),
        ("--can-conf", args.can_conf),
        ("--vinyl-conf", args.vinyl_conf),
        ("--iou", args.iou),
        ("--state-conf", args.state_conf),
        ("--can-threshold", args.can_threshold),
        ("--vinyl-threshold", args.vinyl_threshold),
    ):
        if not 0.0 <= value <= 1.0:
            parser.error(f"{name}는 0~1 범위여야 합니다")
    if args.max_frames < 0 or args.max_seconds < 0 or args.warmup < 0:
        parser.error("--max-frames, --max-seconds, --warmup은 0 이상이어야 합니다")
    if not args.engine.is_file():
        parser.error(f"검출 엔진이 없습니다: {args.engine}")
    if not args.no_state and not args.state_engine.is_file():
        parser.error(f"상태 엔진이 없습니다: {args.state_engine}")
    return args


def load_korean_names(path: Path | None) -> list[str]:
    names = list(CLASS_NAMES_KO)
    if not path:
        return names
    data = json.loads(path.read_text(encoding="utf-8"))
    classes = data.get("classes", data)
    if isinstance(classes, list):
        for item in classes:
            class_id = int(item["class_id"])
            names[class_id] = item.get("name_ko", names[class_id])
    elif isinstance(classes, dict):
        for key, item in classes.items():
            class_id = int(key)
            names[class_id] = item.get("name_ko", names[class_id])
    return names


def letterbox_tensor(
    image: np.ndarray, image_size: int
) -> tuple[np.ndarray, float, tuple[float, float]]:
    height, width = image.shape[:2]
    ratio = min(image_size / height, image_size / width)
    resized_width = int(round(width * ratio))
    resized_height = int(round(height * ratio))
    resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    pad_x = (image_size - resized_width) / 2.0
    pad_y = (image_size - resized_height) / 2.0
    left, right = int(round(pad_x - 0.1)), int(round(pad_x + 0.1))
    top, bottom = int(round(pad_y - 0.1)), int(round(pad_y + 0.1))
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    tensor = rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(tensor), ratio, (pad_x, pad_y)


def decode_predictions(
    output: np.ndarray,
    original_shape: tuple[int, int],
    ratio: float,
    pad: tuple[float, float],
    conf_threshold: float,
    paper_conf_threshold: float,
    can_conf_threshold: float,
    vinyl_conf_threshold: float,
    iou_threshold: float,
    source: str,
    multi_label: bool,
) -> list[Detection]:
    prediction = np.asarray(output)
    if prediction.ndim == 3:
        prediction = prediction[0]
    if prediction.ndim != 2:
        raise RuntimeError(f"예상하지 못한 출력 차원: {output.shape}")
    if prediction.shape[1] != 14 and prediction.shape[0] == 14:
        prediction = prediction.T
    if prediction.shape[1] != 14:
        raise RuntimeError(f"9클래스 YOLO 출력 [N,14]이 아닙니다: {prediction.shape}")
    objectness = prediction[:, 4]
    class_scores = prediction[:, 5:14]
    combined = class_scores * objectness[:, None]
    class_thresholds = np.full(9, conf_threshold, dtype=np.float32)
    class_thresholds[0] = paper_conf_threshold
    class_thresholds[2] = can_conf_threshold
    class_thresholds[6] = vinyl_conf_threshold
    if multi_label:
        row_ids, class_ids = np.where(combined >= class_thresholds[None, :])
        scores = combined[row_ids, class_ids]
    else:
        class_ids = combined.argmax(axis=1)
        scores = combined[np.arange(combined.shape[0]), class_ids]
        row_ids = np.where(scores >= class_thresholds[class_ids])[0]
        class_ids = class_ids[row_ids]
        scores = scores[row_ids]
    if not len(row_ids):
        return []
    xywh = prediction[row_ids, :4].astype(np.float32)
    boxes = np.empty_like(xywh)
    boxes[:, 0] = xywh[:, 0] - xywh[:, 2] / 2
    boxes[:, 1] = xywh[:, 1] - xywh[:, 3] / 2
    boxes[:, 2] = xywh[:, 0] + xywh[:, 2] / 2
    boxes[:, 3] = xywh[:, 1] + xywh[:, 3] / 2
    pad_x, pad_y = pad
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) / ratio
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) / ratio
    original_height, original_width = original_shape
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, original_width - 1)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, original_height - 1)
    detections = [
        Detection(box, float(score), int(class_id), source)
        for box, score, class_id in zip(boxes, scores, class_ids)
        if box[2] > box[0] and box[3] > box[1]
    ]
    return class_aware_nms(detections, iou_threshold)


def box_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    if not len(boxes):
        return np.empty(0, dtype=np.float32)
    top_left = np.maximum(box[:2], boxes[:, :2])
    bottom_right = np.minimum(box[2:], boxes[:, 2:])
    intersection_wh = np.maximum(0.0, bottom_right - top_left)
    intersection = intersection_wh[:, 0] * intersection_wh[:, 1]
    area_a = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    area_b = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(
        0.0, boxes[:, 3] - boxes[:, 1]
    )
    return intersection / np.maximum(area_a + area_b - intersection, 1e-7)


def class_aware_nms(
    detections: Sequence[Detection], iou_threshold: float
) -> list[Detection]:
    kept: list[Detection] = []
    for class_id in range(9):
        candidates = [item for item in detections if item.class_id == class_id]
        candidates.sort(key=lambda item: item.score, reverse=True)
        while candidates:
            best = candidates.pop(0)
            kept.append(best)
            if not candidates:
                break
            remaining_boxes = np.stack([item.box for item in candidates])
            overlaps = box_iou(best.box, remaining_boxes)
            candidates = [
                item for item, overlap in zip(candidates, overlaps)
                if overlap < iou_threshold
            ]
    return sorted(kept, key=lambda item: item.score, reverse=True)


def infer_frame(
    frame: np.ndarray,
    detector: TensorRTDetector,
    can_vinyl_verifier: CanVinylVerifier | None,
    state_classifier: TensorRTStateClassifier | None,
    args: argparse.Namespace,
) -> tuple[list[Detection], FrameTimings]:
    frame_start = time.perf_counter()
    detections, detector_times = detector.infer(
        frame,
        args.conf,
        args.paper_conf,
        args.can_conf,
        args.vinyl_conf,
        args.iou,
        args.multi_label,
    )
    timings = FrameTimings(*detector_times)
    if can_vinyl_verifier is not None:
        for detection in detections:
            timings.verifier_ms += can_vinyl_verifier.apply(frame, detection)
    else:
        for detection in detections:
            detection.original_class_id = detection.class_id
    if state_classifier is not None:
        for detection in detections:
            state_times = state_classifier.apply(frame, detection)
            timings.state_preprocess_ms += state_times[0]
            timings.state_inference_ms += state_times[1]
            timings.state_postprocess_ms += state_times[2]
    timings.total_ms = (time.perf_counter() - frame_start) * 1000.0
    return detections, timings


def draw_detections(
    image: np.ndarray,
    detections: Sequence[Detection],
    fps: float,
) -> np.ndarray:
    canvas = image.copy()
    for detection in detections:
        class_id = detection.class_id
        x1, y1, x2, y2 = detection.box.round().astype(int)
        color = COLORS[class_id]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        label = f"{CLASS_NAMES_ASCII[class_id]} {detection.score:.2f}"
        if detection.was_overridden:
            original = CLASS_NAMES_ASCII[int(detection.original_class_id)]
            label += f" corrected={original}->{CLASS_NAMES_ASCII[class_id]}"
        if class_id in TensorRTStateClassifier.LABEL_CLASS_IDS:
            label_state = "ON" if detection.has_label is True else "OFF" if detection.has_label is False else "?"
            label += f" label={label_state}"
        if class_id in TensorRTStateClassifier.DENT_CLASS_IDS:
            dent_state = "YES" if detection.is_dented is True else "NO" if detection.is_dented is False else "?"
            label += f" dent={dent_state}"
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1
        )
        label_y1 = max(0, y1 - text_height - baseline - 6)
        cv2.rectangle(
            canvas,
            (x1, label_y1),
            (min(canvas.shape[1] - 1, x1 + text_width + 6), y1),
            color,
            -1,
        )
        cv2.putText(
            canvas,
            label,
            (x1 + 3, max(text_height + 1, y1 - baseline - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (20, 20, 20),
            1,
            cv2.LINE_AA,
        )
    summary = f"TensorRT objects={len(detections)} FPS={fps:.1f} | Q/ESC: quit"
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 28), (20, 20, 20), -1)
    cv2.putText(canvas, summary, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 1, cv2.LINE_AA)
    if not detections:
        cv2.putText(
            canvas,
            "No target detected - manual check required",
            (20, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 180, 255),
            2,
            cv2.LINE_AA,
        )
    return canvas


def detection_signature(
    detections: Sequence[Detection],
) -> tuple[tuple[int, bool | None, bool | None], ...]:
    return tuple(
        sorted(
            ((item.class_id, item.has_label, item.is_dented) for item in detections),
            key=lambda item: (
                item[0],
                -1 if item[1] is None else int(item[1]),
                -1 if item[2] is None else int(item[2]),
            ),
        )
    )


def print_results(
    detections: Sequence[Detection],
    timings: FrameTimings,
    korean_names: Sequence[str],
) -> None:
    print("\n=== TensorRT 분리배출 안내 ===")
    if not detections:
        print("대상 미검출: 일반쓰레기로 단정하지 말고 직접 확인하세요.")
    for index, detection in enumerate(detections, start=1):
        bbox = ",".join(str(int(round(value))) for value in detection.box)
        print(
            f"- #{index} {korean_names[detection.class_id]} "
            f"confidence={detection.score:.4f} bbox=[{bbox}]: "
            f"{GUIDANCE_KO[detection.class_id]}"
        )
        if detection.class_id in TensorRTStateClassifier.LABEL_CLASS_IDS:
            confidence = detection.label_confidence
            confidence_text = f"{confidence:.4f}" if confidence is not None else "N/A"
            state = "라벨 있음" if detection.has_label is True else "라벨 없음" if detection.has_label is False else "판단 불가"
            print(f"  has_label={detection.has_label} ({state}), label_confidence={confidence_text}")
        if detection.class_id in TensorRTStateClassifier.DENT_CLASS_IDS:
            confidence = detection.dent_confidence
            confidence_text = f"{confidence:.4f}" if confidence is not None else "N/A"
            state = "압착" if detection.is_dented is True else "미압착" if detection.is_dented is False else "판단 불가"
            print(f"  is_dented={detection.is_dented} ({state}), dent_confidence={confidence_text}")
    fps = 1000.0 / max(timings.total_ms, 1e-7)
    print(
        "[timing] "
        f"det_pre={timings.detector_preprocess_ms:.3f}ms "
        f"det_infer={timings.detector_inference_ms:.3f}ms "
        f"det_post={timings.detector_postprocess_ms:.3f}ms "
        f"verifier={timings.verifier_ms:.3f}ms "
        f"state_pre={timings.state_preprocess_ms:.3f}ms "
        f"state_infer={timings.state_inference_ms:.3f}ms "
        f"state_post={timings.state_postprocess_ms:.3f}ms "
        f"total={timings.total_ms:.3f}ms FPS={fps:.3f} RSS={rss_mib():.1f}MiB"
    )


def rss_mib() -> float:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return float("nan")


def is_image_path(path: Path) -> bool:
    return path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def run_image(
    path: Path,
    detector: TensorRTDetector,
    can_vinyl_verifier: CanVinylVerifier | None,
    state_classifier: TensorRTStateClassifier | None,
    args: argparse.Namespace,
    korean_names: Sequence[str],
) -> None:
    image = cv2.imread(str(path))
    if image is None:
        raise RuntimeError(f"이미지를 열 수 없습니다: {path}")
    detections, timings = infer_frame(
        image, detector, can_vinyl_verifier, state_classifier, args
    )
    annotated = draw_detections(image, detections, 1000.0 / max(timings.total_ms, 1e-7))
    print_results(detections, timings, korean_names)
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(args.save), annotated):
            raise RuntimeError(f"출력 이미지를 저장하지 못했습니다: {args.save}")
        print("저장:", args.save)
    if not args.no_display:
        cv2.imshow("AIHub Waste TensorRT", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def run_stream(
    source: int | str,
    detector: TensorRTDetector,
    can_vinyl_verifier: CanVinylVerifier | None,
    state_classifier: TensorRTStateClassifier | None,
    args: argparse.Namespace,
    korean_names: Sequence[str],
) -> None:
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(f"카메라/영상을 열 수 없습니다: {source}")
    writer = None
    save_single_image = bool(args.save and is_image_path(args.save))
    if save_single_image and args.max_frames != 1:
        raise RuntimeError("스트림을 이미지로 저장하려면 --max-frames 1을 지정하세요")
    if args.save and not save_single_image:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 1:
            fps = 30.0
        writer = cv2.VideoWriter(
            str(args.save), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )
        if not writer.isOpened():
            raise RuntimeError(f"출력 영상을 열 수 없습니다: {args.save}")

    started = time.perf_counter()
    frame_count = 0
    smoothed_fps = 0.0
    previous_signature: tuple[tuple[int, bool | None, bool | None], ...] | None = None
    totals: list[float] = []
    last_annotated = None
    try:
        while True:
            if args.max_seconds and time.perf_counter() - started >= args.max_seconds:
                break
            ok, frame = capture.read()
            if not ok:
                break
            detections, timings = infer_frame(
                frame, detector, can_vinyl_verifier, state_classifier, args
            )
            instantaneous = 1000.0 / max(timings.total_ms, 1e-7)
            smoothed_fps = instantaneous if smoothed_fps == 0 else 0.9 * smoothed_fps + 0.1 * instantaneous
            annotated = draw_detections(frame, detections, smoothed_fps)
            last_annotated = annotated
            frame_count += 1
            totals.append(timings.total_ms)
            signature = detection_signature(detections)
            if signature != previous_signature or frame_count == 1 or frame_count % 100 == 0:
                print_results(detections, timings, korean_names)
                previous_signature = signature
            if writer:
                writer.write(annotated)
            if not args.no_display:
                cv2.imshow("AIHub Waste TensorRT", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
            if args.max_frames and frame_count >= args.max_frames:
                break
    finally:
        capture.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
    if save_single_image and last_annotated is not None:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(args.save), last_annotated):
            raise RuntimeError(f"출력 이미지를 저장하지 못했습니다: {args.save}")
    elapsed = time.perf_counter() - started
    processing_fps = 1000.0 / float(np.mean(totals)) if totals else 0.0
    wall_fps = frame_count / elapsed if elapsed > 0 else 0.0
    print(
        f"[stream-summary] frames={frame_count} elapsed={elapsed:.3f}s "
        f"processing_FPS={processing_fps:.3f} wall_FPS={wall_fps:.3f} "
        f"RSS={rss_mib():.1f}MiB"
    )
    if args.save:
        print("저장:", args.save)


def main() -> int:
    args = parse_args()
    korean_names = load_korean_names(args.class_map)
    print(
        f"[threshold] paper={args.paper_conf:.2f} can={args.can_conf:.2f} "
        f"vinyl={args.vinyl_conf:.2f} others={args.conf:.2f}"
    )
    detector = TensorRTDetector(args.engine)
    state_classifier = None if args.no_state else TensorRTStateClassifier(
        args.state_engine, args.state_conf
    )
    can_vinyl_verifier = None
    if not args.disable_can_vinyl_verifier:
        try:
            path = args.can_vinyl_verifier
            if not path.is_file():
                raise FileNotFoundError(path)
            if path.suffix.lower() == ".engine":
                can_vinyl_verifier = TensorRTCanVinylVerifier(
                    path, args.can_threshold, args.vinyl_threshold
                )
            elif path.suffix.lower() == ".onnx":
                can_vinyl_verifier = OpenCVDnnCanVinylVerifier(
                    path, args.can_threshold, args.vinyl_threshold
                )
            else:
                raise ValueError("verifier는 .engine 또는 .onnx 파일이어야 합니다")
        except Exception as exc:
            print(
                "[경고] can/vinyl verifier 로드 실패; 기존 탐지 결과로 계속합니다: "
                f"{type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
    try:
        if args.warmup:
            detector_input = np.zeros((1, 3, 640, 640), dtype=np.float32)
            state_input = np.zeros((1, 3, 224, 224), dtype=np.float32)
            for _ in range(args.warmup):
                detector.session.infer(detector_input)
                if state_classifier is not None:
                    state_classifier.session.infer(state_input)
            if can_vinyl_verifier is not None:
                can_vinyl_verifier.warmup(args.warmup)
            print(f"[warmup] 활성 모델별 {args.warmup}회 완료")
        source_path = Path(args.source)
        if source_path.is_file() and is_image_path(source_path):
            run_image(
                source_path,
                detector,
                can_vinyl_verifier,
                state_classifier,
                args,
                korean_names,
            )
        else:
            source: int | str = int(args.source) if args.source.isdigit() else args.source
            run_stream(
                source,
                detector,
                can_vinyl_verifier,
                state_classifier,
                args,
                korean_names,
            )
    finally:
        if can_vinyl_verifier is not None:
            can_vinyl_verifier.close()
        if state_classifier is not None:
            state_classifier.close()
        detector.close()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n사용자가 중지했습니다.")
        raise SystemExit(130)
