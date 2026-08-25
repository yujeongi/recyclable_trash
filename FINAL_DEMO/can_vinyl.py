"""Shared can/vinyl verifier preprocessing and conservative override policy."""

from __future__ import annotations

import time
import warnings
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np


VERIFIER_CLASS_NAMES = ("can", "vinyl", "other")
ELIGIBLE_CLASS_IDS = frozenset({2, 4, 5, 6})
CAN_CLASS_ID = 2
VINYL_CLASS_ID = 6


class CanVinylVerifier(ABC):
    """Backend-neutral verifier with the integration policy in one place."""

    INPUT_SIZE = 224
    RESIZE_SHORT_SIDE = 256
    BOX_PAD = 0.12
    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, can_threshold: float = 0.75, vinyl_threshold: float = 0.80):
        self.can_threshold = can_threshold
        self.vinyl_threshold = vinyl_threshold

    @staticmethod
    def softmax(logits: np.ndarray) -> np.ndarray:
        values = np.asarray(logits, dtype=np.float64).reshape(-1)
        if values.size != 3 or not np.isfinite(values).all():
            raise RuntimeError(f"verifier logits가 유효한 3개 값이 아닙니다: {values}")
        shifted = values - values.max()
        exponentials = np.exp(shifted)
        probabilities = exponentials / exponentials.sum()
        if not np.isfinite(probabilities).all():
            raise RuntimeError(f"verifier softmax에 NaN/Inf가 있습니다: {probabilities}")
        return probabilities

    @classmethod
    def preprocess(cls, image: np.ndarray, box: np.ndarray) -> np.ndarray:
        """12% padded crop, short-side 256 resize, then a 224 center crop."""
        if image is None or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("verifier 입력은 BGR 3채널 이미지여야 합니다")
        image_height, image_width = image.shape[:2]
        x1, y1, x2, y2 = np.asarray(box, dtype=np.float32).reshape(4)
        box_width, box_height = x2 - x1, y2 - y1
        x1 = max(0, int(np.floor(x1 - box_width * cls.BOX_PAD)))
        y1 = max(0, int(np.floor(y1 - box_height * cls.BOX_PAD)))
        x2 = min(image_width, int(np.ceil(x2 + box_width * cls.BOX_PAD)))
        y2 = min(image_height, int(np.ceil(y2 + box_height * cls.BOX_PAD)))
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"verifier crop 좌표가 유효하지 않습니다: {(x1, y1, x2, y2)}")

        crop = image[y1:y2, x1:x2]
        height, width = crop.shape[:2]
        scale = cls.RESIZE_SHORT_SIDE / min(height, width)
        resized_height = max(cls.INPUT_SIZE, int(round(height * scale)))
        resized_width = max(cls.INPUT_SIZE, int(round(width * scale)))
        interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(
            crop, (resized_width, resized_height), interpolation=interpolation
        )
        top = (resized_height - cls.INPUT_SIZE) // 2
        left = (resized_width - cls.INPUT_SIZE) // 2
        center = resized[top : top + cls.INPUT_SIZE, left : left + cls.INPUT_SIZE]
        if center.shape != (cls.INPUT_SIZE, cls.INPUT_SIZE, 3):
            raise RuntimeError(f"verifier center crop shape 오류: {center.shape}")

        rgb = cv2.cvtColor(center, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = ((rgb - cls.MEAN) / cls.STD).transpose(2, 0, 1)[None]
        return np.ascontiguousarray(tensor, dtype=np.float32)

    @abstractmethod
    def infer_logits(self, tensor: np.ndarray) -> np.ndarray:
        """Return logits with shape [1, 3]."""

    def infer_probabilities(self, tensor: np.ndarray) -> np.ndarray:
        logits = np.asarray(self.infer_logits(tensor))
        if logits.shape != (1, 3):
            raise RuntimeError(f"verifier 출력 shape가 [1,3]이 아닙니다: {logits.shape}")
        probabilities = self.softmax(logits[0])
        if not np.isclose(probabilities.sum(), 1.0, rtol=1e-6, atol=1e-6):
            raise RuntimeError(f"verifier 확률 합이 1이 아닙니다: {probabilities.sum()}")
        return probabilities

    def warmup(self, count: int = 10) -> None:
        tensor = np.zeros((1, 3, self.INPUT_SIZE, self.INPUT_SIZE), dtype=np.float32)
        for _ in range(count):
            self.infer_probabilities(tensor)

    def apply(self, image: np.ndarray, detection: Any) -> float:
        """Apply one independent crop decision and return elapsed milliseconds.

        Any verifier error is fail-open: the detector class, box, and confidence
        remain unchanged and a warning is emitted.
        """
        started = time.perf_counter()
        original_class_id = int(detection.class_id)
        detection.original_class_id = original_class_id
        detection.was_overridden = False
        detection.verifier_can_probability = None
        detection.verifier_vinyl_probability = None
        detection.verifier_other_probability = None
        detection.verifier_prediction = "not_applicable"
        detection.override_reason = "class_not_eligible"

        if original_class_id not in ELIGIBLE_CLASS_IDS:
            elapsed = (time.perf_counter() - started) * 1000.0
            detection.verifier_ms = elapsed
            return elapsed

        try:
            tensor = self.preprocess(image, detection.box)
            probabilities = self.infer_probabilities(tensor)
            can_probability, vinyl_probability, other_probability = map(
                float, probabilities
            )
            prediction_id = int(probabilities.argmax())
            prediction = VERIFIER_CLASS_NAMES[prediction_id]
            detection.verifier_can_probability = can_probability
            detection.verifier_vinyl_probability = vinyl_probability
            detection.verifier_other_probability = other_probability
            detection.verifier_prediction = prediction

            final_class_id = original_class_id
            if prediction == "can" and can_probability >= self.can_threshold:
                final_class_id = CAN_CLASS_ID
                detection.override_reason = (
                    "verifier_can_override"
                    if original_class_id != CAN_CLASS_ID
                    else "verifier_can_confirmed"
                )
            elif prediction == "vinyl" and vinyl_probability >= self.vinyl_threshold:
                final_class_id = VINYL_CLASS_ID
                detection.override_reason = (
                    "verifier_vinyl_override"
                    if original_class_id != VINYL_CLASS_ID
                    else "verifier_vinyl_confirmed"
                )
            elif prediction == "other":
                detection.override_reason = "verifier_other_keep_original"
            elif prediction == "can":
                detection.override_reason = "can_below_threshold_keep_original"
            else:
                detection.override_reason = "vinyl_below_threshold_keep_original"

            detection.class_id = final_class_id
            detection.was_overridden = final_class_id != original_class_id
        except Exception as exc:  # fail-open is an explicit runtime requirement
            detection.class_id = original_class_id
            detection.was_overridden = False
            detection.verifier_prediction = "error"
            detection.override_reason = f"verifier_error_keep_original:{type(exc).__name__}"
            warnings.warn(
                f"can/vinyl verifier 실패; 기존 class_id={original_class_id} 유지: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )

        elapsed = (time.perf_counter() - started) * 1000.0
        detection.verifier_ms = elapsed
        return elapsed

    def close(self) -> None:
        """Backends may override this."""


class OnnxRuntimeCanVinylVerifier(CanVinylVerifier):
    def __init__(
        self,
        path: Path,
        providers: Sequence[str],
        can_threshold: float = 0.75,
        vinyl_threshold: float = 0.80,
    ) -> None:
        super().__init__(can_threshold, vinyl_threshold)
        import onnxruntime as ort

        self.path = Path(path)
        self.session = ort.InferenceSession(str(path), providers=list(providers))
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if len(inputs) != 1 or inputs[0].name != "images":
            raise RuntimeError(f"verifier 입력 이름 오류: {[item.name for item in inputs]}")
        if list(inputs[0].shape) != [1, 3, 224, 224]:
            raise RuntimeError(f"verifier 입력 shape 오류: {inputs[0].shape}")
        if len(outputs) != 1 or outputs[0].name != "logits":
            raise RuntimeError(f"verifier 출력 이름 오류: {[item.name for item in outputs]}")
        if list(outputs[0].shape) != [1, 3]:
            raise RuntimeError(f"verifier 출력 shape 오류: {outputs[0].shape}")
        print(
            f"[can-vinyl-verifier] {path} | backend=onnxruntime "
            f"provider={self.session.get_providers()} | input=images:[1,3,224,224] "
            "| output=logits:[1,3]"
        )

    def infer_logits(self, tensor: np.ndarray) -> np.ndarray:
        return self.session.run(["logits"], {"images": tensor})[0]


class OpenCVDnnCanVinylVerifier(CanVinylVerifier):
    """ONNX-direct fallback for the TensorRT runner when no engine is selected."""

    def __init__(
        self,
        path: Path,
        can_threshold: float = 0.75,
        vinyl_threshold: float = 0.80,
    ) -> None:
        super().__init__(can_threshold, vinyl_threshold)
        self.path = Path(path)
        self.net = cv2.dnn.readNetFromONNX(str(path))
        probe = np.zeros((1, 3, 224, 224), dtype=np.float32)
        output = self.infer_logits(probe)
        if np.asarray(output).shape != (1, 3):
            raise RuntimeError(f"verifier 출력 shape 오류: {np.asarray(output).shape}")
        print(
            f"[can-vinyl-verifier] {path} | backend=opencv-dnn "
            "| input=images:[1,3,224,224] | output=logits:[1,3]"
        )

    def infer_logits(self, tensor: np.ndarray) -> np.ndarray:
        self.net.setInput(np.ascontiguousarray(tensor, dtype=np.float32), "images")
        return self.net.forward("logits")
