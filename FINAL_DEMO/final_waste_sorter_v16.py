#!/usr/bin/env python3
"""V16 UI-only revision: V15 inference/decision logic with actionable label-removal guidance."""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import time
from collections import Counter, deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

os.environ.setdefault("QT_X11_NO_MITSHM", "1")

import cv2
import numpy as np

from recycle_both_union import fuse_detections
from run_aihub_waste_tensorrt import (
    CLASS_NAMES_ASCII,
    Detection,
    TensorRTDetector,
    TensorRTSession,
    TensorRTStateClassifier,
)
from run_v12_final_camera import GT4TemporalFilter, UnifiedDetection, load_aihub_metadata


BASE_DIR = Path(__file__).resolve().parent
WINDOW_NAME = "V16dp Waste Sorting AI"
GT4_NAMES = ["mask", "toothbrush", "sponge", "disposable_razor"]
AIHUB_RAW_NAMES = [f"c_{index}" for index in range(1, 10)]
SOURCE_PRIORITY = {"GT4": 0, "AIHUB_TRASH": 1, "AIHUB_RECYCLE": 2}
CATEGORY_COLORS = {
    "GENERAL_TRASH": (45, 70, 245),
    "RECYCLABLE": (45, 205, 80),
}
DECISION_COLORS = {
    "GENERAL_TRASH": (45, 70, 245),
    "RECYCLABLE": (45, 205, 80),
    "MIXED": (220, 60, 220),
    "READY": (235, 190, 70),
}
TEST_STEPS = [
    ("empty", "EMPTY / BACKGROUND"),
    ("pet_bottle", "PET BOTTLE"),
    ("can_metal", "CAN / METAL"),
    ("paper", "PAPER"),
    ("mask", "MASK"),
    ("toothbrush", "TOOTHBRUSH"),
    ("sponge", "SPONGE"),
    ("razor", "DISPOSABLE RAZOR"),
    ("mask_pet", "MASK + PET"),
    ("sponge_pet", "SPONGE + PET"),
    ("toothbrush_razor", "TOOTHBRUSH + RAZOR"),
    ("mixed", "GENERAL TRASH + RECYCLABLE"),
    ("multi_recycle", "MULTIPLE RECYCLABLE OBJECTS"),
]


@dataclass
class FinalDetection:
    box: np.ndarray
    confidence: float
    class_name: str
    source: str
    category: str
    detector: str
    class_id: int
    original_source: str
    has_label: bool | None = None
    label_confidence: float | None = None
    is_dented: bool | None = None
    dent_confidence: float | None = None

    def as_json(self) -> dict[str, Any]:
        return {
            "class_name": self.class_name,
            "confidence": round(float(self.confidence), 6),
            "source": self.source,
            "original_source": self.original_source,
            "category": self.category,
            "detector": self.detector,
            "class_id": int(self.class_id),
            "box": [round(float(value), 2) for value in self.box],
            "has_label": self.has_label,
            "label_confidence": (
                None if self.label_confidence is None
                else round(float(self.label_confidence), 6)
            ),
            "is_dented": self.is_dented,
            "dent_confidence": (
                None if self.dent_confidence is None
                else round(float(self.dent_confidence), 6)
            ),
        }


@dataclass
class FrameResult:
    aihub_union: list[FinalDetection]
    gt4_stable: list[FinalDetection]
    final_detections: list[FinalDetection]
    suppressed: list[tuple[FinalDetection, FinalDetection, float]]
    decision: str
    fps: float
    processing_ms: float
    recycle_raw_count: int
    trash_raw_count: int
    gt4_raw_count: int
    state_ms: float = 0.0
    state_count: int = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=BASE_DIR / "final_waste_sorter_v15_config.json"
    )
    parser.add_argument("--camera", type=int)
    parser.add_argument("--source", help="video path or numeric camera index")
    parser.add_argument("--test-mode", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--fullscreen", action="store_true")
    parser.add_argument("--windowed", action="store_true")
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--load-only", action="store_true")
    parser.add_argument(
        "--no-state", action="store_true",
        help="disable the multihead label/dent state model"
    )
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--max-seconds", type=float, default=0.0)
    parser.add_argument("--log-every", type=int, default=30)
    parser.add_argument("--logs-dir", type=Path, default=BASE_DIR / "logs")
    args = parser.parse_args()
    if args.fullscreen and args.windowed:
        parser.error("--fullscreen and --windowed cannot be used together")
    if args.max_frames < 0 or args.max_seconds < 0 or args.log_every < 1:
        parser.error("frame/time limits must be non-negative and log interval positive")
    if not args.config.is_file():
        parser.error(f"config does not exist: {args.config}")
    return args


def load_config(path: Path) -> dict[str, Any]:
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"cannot load config {path}: {exc}") from exc
    try:
        if config["version"] != "V15":
            raise RuntimeError(f"unexpected config version: {config['version']}")
        if config["model_names"]["gt4"] != GT4_NAMES:
            raise RuntimeError("GT4 class mapping mismatch")
        if config["model_names"]["recycle"] != AIHUB_RAW_NAMES:
            raise RuntimeError("AIHub recycle class mapping mismatch")
        if config["model_names"]["trash"] != AIHUB_RAW_NAMES:
            raise RuntimeError("AIHub trash class mapping mismatch")
        gt4 = config["gt4"]
        if set(gt4["thresholds"]) != set(GT4_NAMES):
            raise RuntimeError("GT4 threshold mapping mismatch")
        temporal = gt4["temporal"]
        if not 1 <= int(temporal["min_votes"]) <= int(temporal["window_size"]):
            raise RuntimeError("invalid GT4 temporal voting")
        if config["aihub"] != {"mode": "both", "ensemble": "union"}:
            raise RuntimeError("V15 requires V9 mode=both and ensemble=union")
        if config["decision"] != {
            "gt4": "GENERAL_TRASH", "aihub_union": "RECYCLABLE",
            "no_object": "READY"
        }:
            raise RuntimeError("V15 decision mapping mismatch")
        state_model = config["state_model"]
        if not isinstance(state_model["enabled"], bool):
            raise RuntimeError("state_model.enabled must be boolean")
        if not 0.0 <= float(state_model["confidence"]) <= 1.0:
            raise RuntimeError("invalid state_model.confidence")
        if state_model["label_classes"] != ["PET", "plastic"]:
            raise RuntimeError("state-model label classes mismatch")
        if state_model["dent_classes"] != ["can", "PET"]:
            raise RuntimeError("state-model dent classes mismatch")
        for key in ("conf", "iou", "cross_model_iou"):
            if not 0.0 <= float(config["inference"][key]) <= 1.0:
                raise RuntimeError(f"invalid inference.{key}")
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"invalid V15 config: {exc}") from exc
    return config


def resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else BASE_DIR / path


def unique_path(directory: Path, stem: str, suffix: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    candidate = directory / f"{stem}{suffix}"
    counter = 2
    while candidate.exists():
        candidate = directory / f"{stem}_{counter:02d}{suffix}"
        counter += 1
    return candidate


class StartupLog:
    def __init__(self, directory: Path) -> None:
        self.path = unique_path(directory, "v16_startup", ".log")
        self.stream = self.path.open("x", encoding="utf-8", buffering=1)

    def write(self, message: str) -> None:
        line = f"{datetime.now().astimezone().isoformat(timespec='seconds')} {message}"
        print(message)
        self.stream.write(line + "\n")

    def close(self) -> None:
        self.stream.close()


class GT4V23Detector:
    """Raw TensorRT adapter for the verified V2.3 output [1, 8, 8400]."""

    IMAGE_SIZE = 640

    def __init__(self, engine_path: Path) -> None:
        self.session = TensorRTSession(engine_path, (1, 3, 640, 640))
        if len(self.session.output_names) != 1:
            raise RuntimeError(f"GT4 expects one output: {self.session.output_names}")
        self.output_name = self.session.output_names[0]
        output_shape = tuple(self.session.host_outputs[self.output_name].shape)
        if output_shape != (1, 8, 8400):
            raise RuntimeError(f"GT4 V2.3 output mismatch: {output_shape}")

    @staticmethod
    def preprocess(frame: np.ndarray) -> tuple[np.ndarray, float, int, int]:
        height, width = frame.shape[:2]
        scale = min(640 / width, 640 / height)
        resized_width = int(round(width * scale))
        resized_height = int(round(height * scale))
        resized = cv2.resize(frame, (resized_width, resized_height))
        horizontal, vertical = 640 - resized_width, 640 - resized_height
        left, top = int(round(horizontal / 2 - 0.1)), int(round(vertical / 2 - 0.1))
        right = int(round(horizontal / 2 + 0.1))
        bottom = int(round(vertical / 2 + 0.1))
        padded = cv2.copyMakeBorder(
            resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        tensor = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
        return np.ascontiguousarray(tensor[None]), scale, left, top

    def infer_current(
        self, frame: np.ndarray, thresholds: dict[str, float]
    ) -> tuple[dict[str, tuple[float, np.ndarray]], np.ndarray]:
        tensor, scale, pad_left, pad_top = self.preprocess(frame)
        predictions = self.session.infer(tensor)[self.output_name][0]
        scores = predictions[4:8]
        maxima = scores.max(axis=1)
        current: dict[str, tuple[float, np.ndarray]] = {}
        frame_height, frame_width = frame.shape[:2]
        for class_id, name in enumerate(GT4_NAMES):
            confidence = float(maxima[class_id])
            if confidence < float(thresholds[name]):
                continue
            index = int(np.argmax(scores[class_id]))
            x_center, y_center, width, height = predictions[:4, index]
            box = np.asarray(
                [
                    (x_center - width / 2 - pad_left) / scale,
                    (y_center - height / 2 - pad_top) / scale,
                    (x_center + width / 2 - pad_left) / scale,
                    (y_center + height / 2 - pad_top) / scale,
                ],
                dtype=np.float32,
            )
            box[[0, 2]] = box[[0, 2]].clip(0, frame_width - 1)
            box[[1, 3]] = box[[1, 3]].clip(0, frame_height - 1)
            current[name] = confidence, box
        return current, maxima

    def warmup(self, count: int) -> None:
        tensor = np.zeros((1, 3, 640, 640), dtype=np.float32)
        for _ in range(count):
            self.session.infer(tensor)

    def close(self) -> None:
        self.session.close()


def convert_aihub_union(
    detections: Sequence[Detection], display_names: Sequence[str]
) -> list[FinalDetection]:
    converted: list[FinalDetection] = []
    for item in detections:
        if item.source not in ("recycle", "trash", "both"):
            raise RuntimeError(f"unexpected V9 UNION source: {item.source}")
        # recycle/trash/both remain source evidence only. Every object that
        # survives the V9 BOTH+UNION stage is recyclable by project semantics.
        # 'both' uses AIHUB_TRASH only as the existing duplicate-removal priority.
        source = "AIHUB_RECYCLE" if item.source == "recycle" else "AIHUB_TRASH"
        converted.append(
            FinalDetection(
                np.asarray(item.box, dtype=np.float32).copy(),
                float(item.score),
                display_names[item.class_id],
                source,
                "RECYCLABLE",
                "AIHUB_UNION",
                int(item.class_id),
                item.source,
                item.has_label,
                item.label_confidence,
                item.is_dented,
                item.dent_confidence,
            )
        )
    return converted


def convert_gt4(detections: Sequence[UnifiedDetection]) -> list[FinalDetection]:
    return [
        FinalDetection(
            np.asarray(item.box, dtype=np.float32).copy(),
            float(item.confidence),
            item.class_name,
            "GT4",
            "GENERAL_TRASH",
            "GT4_STABLE",
            int(item.class_id),
            "GT4",
        )
        for item in detections
    ]


def scalar_iou(left: np.ndarray, right: np.ndarray) -> float:
    x1, y1 = np.maximum(left[:2], right[:2])
    x2, y2 = np.minimum(left[2:], right[2:])
    intersection = max(0.0, float(x2 - x1)) * max(0.0, float(y2 - y1))
    left_area = max(0.0, float(left[2] - left[0])) * max(0.0, float(left[3] - left[1]))
    right_area = max(0.0, float(right[2] - right[0])) * max(0.0, float(right[3] - right[1]))
    union = left_area + right_area - intersection
    return intersection / union if union > 0.0 else 0.0


def merge_cross_source(
    detections: Iterable[FinalDetection], threshold: float
) -> tuple[list[FinalDetection], list[tuple[FinalDetection, FinalDetection, float]]]:
    ordered = sorted(
        detections, key=lambda item: (SOURCE_PRIORITY[item.source], -item.confidence)
    )
    kept: list[FinalDetection] = []
    suppressed: list[tuple[FinalDetection, FinalDetection, float]] = []
    for candidate in ordered:
        duplicate: tuple[FinalDetection, float] | None = None
        for winner in kept:
            if winner.source == candidate.source:
                continue
            overlap = scalar_iou(candidate.box, winner.box)
            if overlap >= threshold:
                duplicate = winner, overlap
                break
        if duplicate is None:
            kept.append(candidate)
        else:
            suppressed.append((candidate, duplicate[0], duplicate[1]))
    return kept, suppressed


def final_decision(detections: Iterable[FinalDetection]) -> str:
    categories = {item.category for item in detections}
    if {"GENERAL_TRASH", "RECYCLABLE"}.issubset(categories):
        return "MIXED"
    if "GENERAL_TRASH" in categories:
        return "GENERAL_TRASH"
    if "RECYCLABLE" in categories:
        return "RECYCLABLE"
    return "READY"


def draw_text(
    image: np.ndarray,
    text: str,
    position: tuple[int, int],
    scale: float = 0.50,
    color: tuple[int, int, int] = (245, 245, 245),
    thickness: int = 1,
) -> None:
    cv2.putText(
        image, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale, color,
        thickness, cv2.LINE_AA
    )


def rounded_rectangle(
    image: np.ndarray,
    top_left: tuple[int, int],
    bottom_right: tuple[int, int],
    color: tuple[int, int, int],
    radius: int = 12,
) -> None:
    x1, y1 = top_left
    x2, y2 = bottom_right
    radius = max(1, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))
    cv2.rectangle(image, (x1 + radius, y1), (x2 - radius, y2), color, -1)
    cv2.rectangle(image, (x1, y1 + radius), (x2, y2 - radius), color, -1)
    for center in (
        (x1 + radius, y1 + radius), (x2 - radius, y1 + radius),
        (x1 + radius, y2 - radius), (x2 - radius, y2 - radius),
    ):
        cv2.circle(image, center, radius, color, -1)


def translucent_panel(
    image: np.ndarray,
    top_left: tuple[int, int],
    bottom_right: tuple[int, int],
    alpha: float,
    radius: int = 12,
) -> None:
    overlay = image.copy()
    rounded_rectangle(overlay, top_left, bottom_right, (12, 14, 18), radius)
    cv2.addWeighted(overlay, alpha, image, 1.0 - alpha, 0, image)


def draw_interface(
    frame: np.ndarray,
    result: FrameResult,
    debug: bool,
    stage_text: str | None,
) -> np.ndarray:
    canvas = frame.copy()
    for item in result.final_detections:
        x1, y1, x2, y2 = np.asarray(item.box).round().astype(int)
        color = CATEGORY_COLORS[item.category]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3, cv2.LINE_AA)
        label = f"{item.class_name} {item.confidence:.2f}"
        if item.label_confidence is not None:
            label_state = (
                "REMOVE LABEL" if item.has_label is True
                else "LABEL REMOVED" if item.has_label is False
                else "CHECK LABEL"
            )
            label += f" | {label_state}"
        if debug:
            label += f" [{item.source}/{item.original_source}]"
            if item.dent_confidence is not None:
                dent_state = (
                    "DENTED" if item.is_dented is True
                    else "NORMAL" if item.is_dented is False
                    else "DENT?"
                )
                label += f" | {dent_state}"
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1
        )
        label_top = max(2, y1 - text_height - baseline - 9)
        label_right = min(canvas.shape[1] - 2, x1 + text_width + 13)
        rounded_rectangle(canvas, (x1, label_top), (label_right, y1), color, 5)
        draw_text(canvas, label, (x1 + 6, y1 - baseline - 3), 0.46, (255, 255, 255), 1)

    bar_height = 56
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (canvas.shape[1], bar_height), (10, 13, 18), -1)
    cv2.addWeighted(overlay, 0.82, canvas, 0.18, 0, canvas)
    cv2.line(canvas, (0, bar_height - 1), (canvas.shape[1], bar_height - 1), DECISION_COLORS[result.decision], 2)
    cv2.circle(canvas, (20, 27), 6, (70, 225, 105), -1, cv2.LINE_AA)
    draw_text(canvas, "LIVE", (33, 33), 0.52, (245, 245, 245), 2)
    draw_text(canvas, f"{result.fps:.1f} FPS", (92, 33), 0.48, (185, 195, 210), 1)
    title = stage_text or "AI WASTE SORTER"
    (title_width, _), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.54, 2)
    draw_text(
        canvas, title, (max(180, (canvas.shape[1] - title_width) // 2), 34),
        0.54, (245, 245, 245) if not stage_text else (70, 220, 255), 2
    )
    decision = result.decision
    (decision_width, decision_height), _ = cv2.getTextSize(decision, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
    pill_left = canvas.shape[1] - decision_width - 42
    rounded_rectangle(
        canvas, (pill_left, 10), (canvas.shape[1] - 12, 46),
        tuple(int(channel * 0.35) for channel in DECISION_COLORS[decision]), 14
    )
    draw_text(
        canvas, decision, (pill_left + 15, 29 + decision_height // 3), 0.58,
        DECISION_COLORS[decision], 2
    )

    general_count = sum(d.category == "GENERAL_TRASH" for d in result.final_detections)
    recycle_count = sum(d.category == "RECYCLABLE" for d in result.final_detections)
    panel_width, panel_height = 236, 126
    left = max(0, canvas.shape[1] - panel_width - 10)
    top = bar_height + 12
    translucent_panel(canvas, (left, top), (canvas.shape[1] - 10, top + panel_height), 0.68, 14)
    draw_text(canvas, "DETECTION SUMMARY", (left + 14, top + 25), 0.42, (170, 180, 195), 1)
    cv2.line(canvas, (left + 14, top + 35), (canvas.shape[1] - 24, top + 35), (75, 80, 90), 1)
    cv2.circle(canvas, (left + 20, top + 58), 5, CATEGORY_COLORS["GENERAL_TRASH"], -1)
    draw_text(canvas, "GENERAL", (left + 34, top + 63), 0.45)
    draw_text(canvas, str(general_count), (canvas.shape[1] - 38, top + 63), 0.50, CATEGORY_COLORS["GENERAL_TRASH"], 2)
    cv2.circle(canvas, (left + 20, top + 84), 5, CATEGORY_COLORS["RECYCLABLE"], -1)
    draw_text(canvas, "RECYCLABLE", (left + 34, top + 89), 0.45)
    draw_text(canvas, str(recycle_count), (canvas.shape[1] - 38, top + 89), 0.50, CATEGORY_COLORS["RECYCLABLE"], 2)
    draw_text(canvas, f"TOTAL OBJECTS  {len(result.final_detections)}", (left + 14, top + 114), 0.43, (215, 220, 230), 1)

    # Presentation-only action banner. This changes UI text only; detection,
    # state inference, final decision, and logging remain identical to V15.
    label_items = [
        item for item in result.final_detections
        if item.label_confidence is not None
    ]
    action_text = None
    action_color = None
    if any(item.has_label is True for item in label_items):
        action_text = "ACTION REQUIRED: REMOVE LABEL"
        action_color = (0, 190, 255)
    elif any(item.has_label is None for item in label_items):
        action_text = "CHECK LABEL BEFORE RECYCLING"
        action_color = DECISION_COLORS["READY"]
    elif label_items:
        action_text = "LABEL REMOVED - READY TO RECYCLE"
        action_color = CATEGORY_COLORS["RECYCLABLE"]

    if action_text is not None and action_color is not None:
        (action_width, action_height), _ = cv2.getTextSize(
            action_text, cv2.FONT_HERSHEY_SIMPLEX, 0.54, 2
        )
        action_left = max(12, (canvas.shape[1] - action_width) // 2 - 18)
        action_right = min(canvas.shape[1] - 12, action_left + action_width + 36)
        action_top = bar_height + 10
        action_bottom = action_top + 38
        rounded_rectangle(
            canvas, (action_left, action_top), (action_right, action_bottom),
            tuple(int(channel * 0.28) for channel in action_color), 13
        )
        draw_text(
            canvas, action_text,
            (action_left + 18, action_top + 25 + action_height // 6),
            0.54, action_color, 2
        )

    if debug:
        lines = [
            f"GT4 raw/stable: {result.gt4_raw_count}/{len(result.gt4_stable)}",
            f"AIHub recycle/trash/union: {result.recycle_raw_count}/{result.trash_raw_count}/{len(result.aihub_union)}",
            f"multihead: {result.state_count} crops / {result.state_ms:.1f} ms",
            f"suppressed: {len(result.suppressed)} | processing: {result.processing_ms:.1f} ms",
        ]
        debug_height = 112
        translucent_panel(
            canvas, (8, canvas.shape[0] - debug_height - 40),
            (min(canvas.shape[1] - 8, 560), canvas.shape[0] - 40), 0.68, 12
        )
        for index, line in enumerate(lines):
            draw_text(canvas, line, (20, canvas.shape[0] - 127 + index * 24), 0.45)

    footer_height = 30
    overlay = canvas.copy()
    cv2.rectangle(
        overlay, (0, canvas.shape[0] - footer_height),
        (canvas.shape[1], canvas.shape[0]), (10, 13, 18), -1
    )
    cv2.addWeighted(overlay, 0.68, canvas, 0.32, 0, canvas)
    controls = "D  DEBUG     F  FULLSCREEN     Q  EXIT"
    if stage_text:
        controls = "SPACE  SAVE & NEXT     " + controls
    draw_text(canvas, controls, (14, canvas.shape[0] - 9), 0.40, (190, 200, 215), 1)
    return canvas


class TestLogger:
    FIELDS = [
        "timestamp", "event", "frame", "stage_index", "stage", "fps", "processing_ms",
        "gt4_count", "recycle_count", "trash_count", "gt4_raw_count", "gt4_stable_count", "recycle_raw_count", "trash_raw_count",
        "aihub_union_count", "suppressed_count", "final_count", "final_decision",
        "state_count", "state_ms", "detections_json", "screenshot"
    ]

    def __init__(self, logs_dir: Path, enabled: bool) -> None:
        self.enabled = enabled
        self.path: Path | None = None
        self.stream: Any | None = None
        self.writer: csv.DictWriter | None = None
        self.index = 0
        self.screenshot_dir: Path | None = None
        if enabled:
            self.path = unique_path(logs_dir, "v16_final_test", ".csv")
            self.screenshot_dir = unique_path(logs_dir, "v16_screenshots", "")
            self.screenshot_dir.mkdir(parents=False, exist_ok=False)
            self.stream = self.path.open("x", encoding="utf-8-sig", newline="", buffering=1)
            self.writer = csv.DictWriter(self.stream, fieldnames=self.FIELDS)
            self.writer.writeheader()

    @property
    def complete(self) -> bool:
        return self.index >= len(TEST_STEPS)

    @property
    def stage_text(self) -> str | None:
        if not self.enabled:
            return None
        if self.complete:
            return "TEST COMPLETE"
        return f"TEST {self.index + 1}/{len(TEST_STEPS)}: {TEST_STEPS[self.index][1]}"

    def save(self, frame_id: int, image: np.ndarray, result: FrameResult) -> None:
        if not self.enabled or self.complete or self.writer is None or self.screenshot_dir is None:
            return
        slug, stage = TEST_STEPS[self.index]
        screenshot_name = f"test_{self.index + 1:02d}_{slug}.jpg"
        screenshot_path = self.screenshot_dir / screenshot_name
        if not cv2.imwrite(str(screenshot_path), image):
            raise RuntimeError(f"cannot save screenshot: {screenshot_path}")
        self.writer.writerow({
            "timestamp": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "event": "STAGE_SNAPSHOT",
            "frame": frame_id,
            "stage_index": self.index + 1,
            "stage": stage,
            "fps": f"{result.fps:.3f}",
            "processing_ms": f"{result.processing_ms:.3f}",
            "gt4_count": len(result.gt4_stable),
            "recycle_count": sum(
                item.source == "AIHUB_RECYCLE" for item in result.aihub_union
            ),
            "trash_count": sum(
                item.source == "AIHUB_TRASH" for item in result.aihub_union
            ),
            "gt4_raw_count": result.gt4_raw_count,
            "gt4_stable_count": len(result.gt4_stable),
            "recycle_raw_count": result.recycle_raw_count,
            "trash_raw_count": result.trash_raw_count,
            "aihub_union_count": len(result.aihub_union),
            "suppressed_count": len(result.suppressed),
            "final_count": len(result.final_detections),
            "final_decision": result.decision,
            "state_count": result.state_count,
            "state_ms": f"{result.state_ms:.3f}",
            "detections_json": json.dumps(
                [item.as_json() for item in result.final_detections], ensure_ascii=False
            ),
            "screenshot": str(screenshot_path),
        })
        self.index += 1

    def log_frame(self, frame_id: int, result: FrameResult) -> None:
        if not self.enabled or self.writer is None:
            return
        if self.complete:
            stage_index, stage = len(TEST_STEPS), "TEST COMPLETE"
        else:
            stage_index, stage = self.index + 1, TEST_STEPS[self.index][1]
        self.writer.writerow({
            "timestamp": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "event": "FRAME",
            "frame": frame_id,
            "stage_index": stage_index,
            "stage": stage,
            "fps": f"{result.fps:.3f}",
            "processing_ms": f"{result.processing_ms:.3f}",
            "gt4_count": len(result.gt4_stable),
            "recycle_count": sum(
                item.source == "AIHUB_RECYCLE" for item in result.aihub_union
            ),
            "trash_count": sum(
                item.source == "AIHUB_TRASH" for item in result.aihub_union
            ),
            "gt4_raw_count": result.gt4_raw_count,
            "gt4_stable_count": len(result.gt4_stable),
            "recycle_raw_count": result.recycle_raw_count,
            "trash_raw_count": result.trash_raw_count,
            "aihub_union_count": len(result.aihub_union),
            "suppressed_count": len(result.suppressed),
            "final_count": len(result.final_detections),
            "final_decision": result.decision,
            "state_count": result.state_count,
            "state_ms": f"{result.state_ms:.3f}",
            "detections_json": json.dumps(
                [item.as_json() for item in result.final_detections], ensure_ascii=False
            ),
            "screenshot": "",
        })

    def close(self) -> None:
        if self.stream is not None:
            self.stream.close()


def open_capture(config: dict[str, Any], args: argparse.Namespace) -> cv2.VideoCapture:
    camera = config["camera"]
    source_text = args.source if args.source is not None else str(
        camera["index"] if args.camera is None else args.camera
    )
    is_camera = source_text.isdigit()
    source: int | str = int(source_text) if is_camera else source_text
    capture = cv2.VideoCapture(source, cv2.CAP_V4L2) if is_camera else cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(f"cannot open capture source: {source_text}")
    if is_camera:
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*camera["fourcc"]))
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, int(camera["width"]))
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, int(camera["height"]))
        capture.set(cv2.CAP_PROP_FPS, int(camera["fps"]))
    return capture


def verify_paths(config: dict[str, Any]) -> dict[str, Path]:
    paths = {name: resolve_path(value) for name, value in config["models"].items()}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise RuntimeError(f"required files missing: {missing}")
    return paths


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    paths = verify_paths(config)
    startup = StartupLog(args.logs_dir)
    gt4_model: GT4V23Detector | None = None
    recycle_model: TensorRTDetector | None = None
    trash_model: TensorRTDetector | None = None
    state_model: TensorRTStateClassifier | None = None
    capture: cv2.VideoCapture | None = None
    test_logger: TestLogger | None = None
    try:
        startup.write(f"[V15] config={args.config}")
        startup.write(f"[GT4 mapping] {dict(enumerate(GT4_NAMES))}")
        raw_names, display_names, official_mapping = load_aihub_metadata(
            paths["manifest"], paths["class_map"]
        )
        startup.write(f"[AIHub raw mapping] {dict(enumerate(raw_names))}")
        startup.write(f"[AIHub V9 display mapping] {dict(enumerate(display_names))}")
        startup.write(f"[AIHub official evidence] {official_mapping}")
        startup.write("[AIHub operation] mode=both ensemble=union pipeline=V9")
        startup.write(f"[GT4 thresholds/temporal] {config['gt4']}")

        gt4_model = GT4V23Detector(paths["gt4"])
        recycle_model = TensorRTDetector(paths["recycle"], "recycle")
        trash_model = TensorRTDetector(paths["trash"], "trash")
        state_enabled = bool(config["state_model"]["enabled"]) and not args.no_state
        if state_enabled:
            state_model = TensorRTStateClassifier(
                paths["state"], float(config["state_model"]["confidence"])
            )
            startup.write(
                f"[State model] enabled confidence={config['state_model']['confidence']} "
                "label=PET/plastic dent=can/PET"
            )
        else:
            startup.write("[State model] disabled")
        warmup = int(config["inference"]["warmup"])
        gt4_model.warmup(warmup)
        zero_tensor = np.zeros((1, 3, 640, 640), dtype=np.float32)
        state_tensor = np.zeros((1, 3, 224, 224), dtype=np.float32)
        for _ in range(warmup):
            recycle_model.session.infer(zero_tensor)
            trash_model.session.infer(zero_tensor)
            if state_model is not None:
                state_model.session.infer(state_tensor)
        loaded_count = 4 if state_model is not None else 3
        startup.write(f"[Load/Warmup] {loaded_count} engines PASS warmup={warmup}")
        if args.load_only:
            startup.write("[Exit] load-only PASS")
            return 0

        capture = open_capture(config, args)
        ok, pending_frame = capture.read()
        if not ok:
            raise RuntimeError("capture opened but first frame read failed")
        startup.write(f"[Capture] PASS shape={pending_frame.shape}")

        display = config["display"]
        fullscreen = bool(display["fullscreen"])
        if args.fullscreen:
            fullscreen = True
        if args.windowed:
            fullscreen = False
        if not args.no_display:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW_NAME, int(display["width"]), int(display["height"]))
            if fullscreen:
                cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

        gt4 = config["gt4"]
        temporal = GT4TemporalFilter(GT4_NAMES, int(gt4["temporal"]["window_size"]))
        test_logger = TestLogger(args.logs_dir, args.test_mode)
        if test_logger.path is not None:
            startup.write(f"[Test log] {test_logger.path}")
        debug = bool(display["debug"]) or args.debug
        fps_window: deque[float] = deque(maxlen=30)
        processing_samples: list[float] = []
        decision_counts: Counter[str] = Counter()
        frames = 0
        started = time.perf_counter()
        exit_reason = "unknown"
        conf = float(config["inference"]["conf"])
        iou = float(config["inference"]["iou"])

        while True:
            if args.max_seconds and time.perf_counter() - started >= args.max_seconds:
                exit_reason = "max_seconds"
                break
            if pending_frame is not None:
                frame = pending_frame
                pending_frame = None
            else:
                ok, frame = capture.read()
                if not ok:
                    exit_reason = "capture_read_failed"
                    break
            frame_started = time.perf_counter()
            recycle_raw, recycle_parts = recycle_model.infer(
                frame, conf, conf, conf, conf, iou, False
            )
            trash_raw, trash_parts = trash_model.infer(
                frame, conf, conf, conf, conf, iou, False
            )
            v9_union_raw = fuse_detections(recycle_raw, trash_raw, "both", "union", iou)
            state_ms = 0.0
            state_count = 0
            if state_model is not None:
                state_targets = (
                    TensorRTStateClassifier.LABEL_CLASS_IDS
                    | TensorRTStateClassifier.DENT_CLASS_IDS
                )
                for item in v9_union_raw:
                    if item.class_id not in state_targets:
                        continue
                    state_ms += sum(state_model.apply(frame, item))
                    state_count += 1
            aihub_union = convert_aihub_union(v9_union_raw, CLASS_NAMES_ASCII)

            gt4_current, _ = gt4_model.infer_current(frame, gt4["thresholds"])
            stable_base = temporal.update(
                gt4_current,
                gt4["thresholds"],
                int(gt4["temporal"]["min_votes"]),
                float(gt4["temporal"]["hold_sec"]),
            )
            gt4_stable = convert_gt4(stable_base)
            final_detections, suppressed = merge_cross_source(
                [*gt4_stable, *aihub_union],
                float(config["inference"]["cross_model_iou"]),
            )
            decision = final_decision(final_detections)
            elapsed_ms = (time.perf_counter() - frame_started) * 1000.0
            processing_samples.append(elapsed_ms)
            fps_window.append(1000.0 / max(elapsed_ms, 1e-9))
            frames += 1
            decision_counts[decision] += 1
            result = FrameResult(
                aihub_union, gt4_stable, final_detections, suppressed, decision,
                statistics.fmean(fps_window), elapsed_ms, len(recycle_raw),
                len(trash_raw), len(gt4_current), state_ms, state_count
            )
            test_logger.log_frame(frames, result)
            view = draw_interface(frame, result, debug, test_logger.stage_text)

            key = -1
            if not args.no_display:
                cv2.imshow(WINDOW_NAME, view)
                key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                exit_reason = "user_quit"
                break
            if key in (ord("d"), ord("D")):
                debug = not debug
            if key in (ord("f"), ord("F")) and not args.no_display:
                fullscreen = not fullscreen
                cv2.setWindowProperty(
                    WINDOW_NAME, cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL
                )
                if not fullscreen:
                    cv2.resizeWindow(WINDOW_NAME, int(display["width"]), int(display["height"]))
            if key == 32 and test_logger.enabled and not test_logger.complete:
                test_logger.save(frames, view, result)
                temporal.reset()

            if frames == 1 or frames % args.log_every == 0:
                startup.write(
                    f"[Frame {frames}] decision={decision} final={len(final_detections)} "
                    f"GT4={len(gt4_current)}/{len(gt4_stable)} AIHub="
                    f"{len(recycle_raw)}/{len(trash_raw)}/{len(aihub_union)} "
                    f"suppressed={len(suppressed)} FPS={result.fps:.2f} "
                    f"state={state_count}/{state_ms:.1f}ms "
                    f"aihub_ms={sum(recycle_parts):.1f}+{sum(trash_parts):.1f}"
                )
            if args.max_frames and frames >= args.max_frames:
                exit_reason = "max_frames"
                break

        wall_elapsed = time.perf_counter() - started
        startup.write(
            f"[Summary] frames={frames} wall_fps={frames / wall_elapsed if wall_elapsed else 0.0:.3f} "
            f"processing_fps={1000.0 / statistics.fmean(processing_samples) if processing_samples else 0.0:.3f} "
            f"processing_fps_min={1000.0 / max(processing_samples) if processing_samples else 0.0:.3f} "
            f"processing_fps_max={1000.0 / min(processing_samples) if processing_samples else 0.0:.3f} "
            f"decisions={dict(decision_counts)} exit={exit_reason}"
        )
        if test_logger.enabled:
            startup.write(
                f"[Physical test] saved={test_logger.index}/{len(TEST_STEPS)} "
                f"complete={test_logger.complete} csv={test_logger.path}"
            )
        return 0 if frames else 2
    except Exception as exc:
        startup.write(f"[ERROR] {type(exc).__name__}: {exc}")
        raise
    finally:
        if test_logger is not None:
            test_logger.close()
        if capture is not None:
            capture.release()
        cv2.destroyAllWindows()
        if trash_model is not None:
            trash_model.close()
        if recycle_model is not None:
            recycle_model.close()
        if state_model is not None:
            state_model.close()
        if gt4_model is not None:
            gt4_model.close()
        startup.close()


if __name__ == "__main__":
    raise SystemExit(main())
