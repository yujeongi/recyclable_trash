#!/usr/bin/env python3
"""V12 camera sorter: V9 both/union + GeneralTrash4 V2.2 + guided tests."""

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
from typing import Any, Sequence

os.environ.setdefault("QT_X11_NO_MITSHM", "1")

import cv2
import numpy as np

from recycle_both_union import fuse_detections
from run_aihub_waste_tensorrt import (
    CLASS_NAMES_ASCII,
    COLORS as AIHUB_COLORS,
    Detection,
    TensorRTDetector,
)


BASE_DIR = Path(__file__).resolve().parent
WINDOW_NAME = "V12 Final Waste Sorter"
GT4_NAMES = ["mask", "toothbrush", "sponge", "disposable_razor"]
GT4_COLOR = (40, 70, 255)
TEST_STEPS = [
    ("empty", "EMPTY / BACKGROUND"),
    ("pet_bottle", "PET BOTTLE"),
    ("can_metal", "CAN / METAL"),
    ("paper", "PAPER"),
    ("mask", "MASK"),
    ("toothbrush", "TOOTHBRUSH"),
    ("sponge", "SPONGE"),
    ("disposable_razor", "DISPOSABLE RAZOR"),
    ("mask_pet_bottle", "MASK + PET BOTTLE"),
    ("mixed", "MIXED GENERAL + RECYCLABLE"),
]


@dataclass
class UnifiedDetection:
    box: np.ndarray
    confidence: float
    class_name: str
    source: str
    detector: str
    class_id: int

    def as_json(self) -> dict[str, Any]:
        return {
            "class_name": self.class_name,
            "confidence": float(self.confidence),
            "source": self.source,
            "detector": self.detector,
            "class_id": int(self.class_id),
            "box": [float(value) for value in self.box],
        }


@dataclass
class FrameSnapshot:
    aihub_union: list[UnifiedDetection]
    gt4: list[UnifiedDetection]
    fps: float
    recycle_raw_count: int = 0
    trash_raw_count: int = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-mode", action="store_true")
    parser.add_argument(
        "--aihub-only",
        action="store_true",
        help="run the V9 BOTH+UNION pipeline without loading or running GT4",
    )
    parser.add_argument(
        "--show-source",
        action="store_true",
        help="show recycle/trash raw counts and V9 UNION count",
    )
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument(
        "--source",
        help="optional video path or camera index; overrides --camera",
    )
    parser.add_argument(
        "--recycle-engine", type=Path, default=BASE_DIR / "engines/recycle_fp16.engine"
    )
    parser.add_argument(
        "--trash-engine", type=Path, default=BASE_DIR / "engines/trash_fp16.engine"
    )
    parser.add_argument(
        "--gt4-engine",
        type=Path,
        default=BASE_DIR / "engines/general_trash4_v22_fp16.engine",
    )
    parser.add_argument(
        "--gt4-config", type=Path, default=BASE_DIR / "v22_thresholds.json"
    )
    parser.add_argument(
        "--manifest", type=Path, default=BASE_DIR / "export_manifest.json"
    )
    parser.add_argument(
        "--class-map", type=Path, default=BASE_DIR / "class_map_ko.json"
    )
    parser.add_argument("--mode", choices=("recycle", "trash", "both"), default="both")
    parser.add_argument("--ensemble", choices=("union", "consensus"), default="union")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--camera-fps", type=int, default=30)
    parser.add_argument("--fourcc", default="MJPG")
    parser.add_argument("--display-width", type=int, default=1280)
    parser.add_argument("--display-height", type=int, default=720)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--log-every", type=int, default=30)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--max-seconds", type=float, default=0.0)
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--load-only", action="store_true")
    parser.add_argument(
        "--test-results-root", type=Path, default=BASE_DIR / "test_results"
    )
    args = parser.parse_args()
    for name in ("conf", "iou"):
        value = float(getattr(args, name))
        if not 0.0 <= value <= 1.0:
            parser.error(f"--{name.replace('_', '-')} must be between 0 and 1")
    if args.warmup < 0 or args.max_frames < 0 or args.max_seconds < 0:
        parser.error("warmup/frame/second limits must be non-negative")
    if args.log_every < 1 or args.width < 1 or args.height < 1 or args.camera_fps < 1:
        parser.error("log interval and camera dimensions/FPS must be positive")
    if len(args.fourcc) != 4:
        parser.error("--fourcc must have four characters")
    required = [
        args.recycle_engine,
        args.trash_engine,
        args.manifest,
        args.class_map,
    ]
    if not args.aihub_only:
        required.extend([args.gt4_engine, args.gt4_config])
    for path in required:
        if not path.is_file():
            parser.error(f"required file does not exist: {path}")
    return args


def load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"could not load JSON {path}: {exc}") from exc


def load_gt4_config(path: Path) -> dict[str, Any]:
    config = load_json(path)
    if not isinstance(config, dict):
        raise RuntimeError("GT4 config root must be an object")
    try:
        base_conf = float(config["base_conf"])
        thresholds = config["thresholds"]
        temporal = config["temporal"]
        window_size = int(temporal["window_size"])
        min_votes = int(temporal["min_votes"])
        hold_sec = float(temporal["hold_sec"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"invalid GT4 threshold config: {exc}") from exc
    if set(thresholds) != set(GT4_NAMES):
        raise RuntimeError(f"GT4 threshold classes mismatch: {sorted(thresholds)}")
    if not 0.01 <= base_conf <= 0.95:
        raise RuntimeError(f"invalid GT4 base_conf: {base_conf}")
    for name in GT4_NAMES:
        value = float(thresholds[name])
        if not base_conf <= value <= 0.99:
            raise RuntimeError(f"invalid GT4 threshold {name}: {value}")
        thresholds[name] = value
    if window_size < 1 or not 1 <= min_votes <= window_size or hold_sec < 0:
        raise RuntimeError("invalid GT4 temporal settings")
    config["base_conf"] = base_conf
    temporal.update(
        {"window_size": window_size, "min_votes": min_votes, "hold_sec": hold_sec}
    )
    return config


def load_aihub_metadata(
    manifest_path: Path, class_map_path: Path
) -> tuple[list[str], list[str], dict[str, str]]:
    manifest = load_json(manifest_path)
    if not isinstance(manifest, list):
        raise RuntimeError("AIHub export manifest must be a list")
    by_source = {str(item.get("source_pt", "")): item for item in manifest}
    try:
        recycle_names = list(by_source["recycle.pt"]["classes"])
        trash_names = list(by_source["trash.pt"]["classes"])
    except (KeyError, TypeError) as exc:
        raise RuntimeError(f"missing AIHub class metadata: {exc}") from exc
    expected = [f"c_{index}" for index in range(1, 10)]
    if recycle_names != expected or trash_names != expected:
        raise RuntimeError(
            f"AIHub raw names mismatch: recycle={recycle_names}, trash={trash_names}"
        )
    mapping_raw = load_json(class_map_path)
    if not isinstance(mapping_raw, dict):
        raise RuntimeError("AIHub class map must be an object")
    official_mapping: dict[str, str] = {}
    for index, raw_name in enumerate(expected):
        item = mapping_raw.get(str(index))
        if not isinstance(item, dict) or item.get("code") != raw_name:
            raise RuntimeError(f"class-map evidence mismatch for {raw_name}: {item}")
        official_mapping[raw_name] = str(item.get("name_ko", ""))
    v9_display_names = list(CLASS_NAMES_ASCII)
    if len(v9_display_names) != len(expected):
        raise RuntimeError(f"V9 display-name count mismatch: {v9_display_names}")
    return expected, v9_display_names, official_mapping


class GT4TemporalFilter:
    """Class-specific 3/5-style voting and last-valid bbox HOLD."""

    def __init__(self, names: Sequence[str], window_size: int) -> None:
        self.names = list(names)
        self.window_size = int(window_size)
        self.reset()

    def reset(self) -> None:
        self.histories = {
            name: deque(maxlen=self.window_size) for name in self.names
        }
        self.last_stable_time = {name: float("-inf") for name in self.names}
        self.last_box: dict[str, np.ndarray | None] = {
            name: None for name in self.names
        }
        self.last_confidence = {name: 0.0 for name in self.names}

    def update(
        self,
        current: dict[str, tuple[float, np.ndarray]],
        thresholds: dict[str, float],
        min_votes: int,
        hold_sec: float,
        now: float | None = None,
    ) -> list[UnifiedDetection]:
        timestamp = time.monotonic() if now is None else float(now)
        stable: list[UnifiedDetection] = []
        for name in self.names:
            confidence, box = current.get(name, (0.0, None))
            passed = float(confidence) if confidence >= thresholds[name] else 0.0
            self.histories[name].append(passed)
            if passed and box is not None:
                self.last_box[name] = np.asarray(box, dtype=np.float32).copy()
                self.last_confidence[name] = passed
            positives = [value for value in self.histories[name] if value > 0.0]
            currently_stable = len(positives) >= min_votes
            if currently_stable:
                self.last_stable_time[name] = timestamp
            held = timestamp - self.last_stable_time[name] <= hold_sec
            if (currently_stable or held) and self.last_box[name] is not None:
                shown_confidence = (
                    statistics.fmean(positives)
                    if positives
                    else self.last_confidence[name]
                )
                stable.append(
                    UnifiedDetection(
                        box=self.last_box[name].copy(),
                        confidence=float(shown_confidence),
                        class_name=name,
                        source="GT4",
                        detector="GT4_STABLE",
                        class_id=self.names.index(name),
                    )
                )
        return stable


def convert_v9_union(
    detections: Sequence[Detection], display_names: Sequence[str]
) -> list[UnifiedDetection]:
    """Expose V9 union detections without reinterpreting their source or meaning."""
    converted: list[UnifiedDetection] = []
    for item in detections:
        if not 0 <= item.class_id < len(display_names):
            raise RuntimeError(f"AIHub union class id out of range: {item.class_id}")
        if item.source not in ("recycle", "trash", "both"):
            raise RuntimeError(f"unexpected V9 union source: {item.source}")
        converted.append(
            UnifiedDetection(
                np.asarray(item.box, dtype=np.float32).copy(),
                float(item.score),
                display_names[item.class_id],
                item.source,
                "AIHUB_UNION",
                int(item.class_id),
            )
        )
    return converted


def detection_summary(detections: Sequence[UnifiedDetection]) -> str:
    if not detections:
        return "NONE"
    return "; ".join(
        f"{item.class_name}:{item.confidence:.3f}" for item in detections
    )


class GuidedTestSession:
    CSV_FIELDS = [
        "timestamp",
        "test_index",
        "test_name",
        "aihub_union",
        "gt4",
        "fps",
        "screenshot",
    ]

    def __init__(self, results_root: Path) -> None:
        self.results_root = results_root
        self.run_number = 0
        self.start_new_run()

    def _unique_destination(self) -> Path:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        candidate = self.results_root / stamp
        suffix = 2
        while candidate.exists():
            candidate = self.results_root / f"{stamp}_{suffix:02d}"
            suffix += 1
        return candidate

    def start_new_run(self) -> None:
        self.destination = self._unique_destination()
        self.destination.mkdir(parents=True, exist_ok=False)
        self.index = 0
        self.complete = False
        self.records: list[dict[str, Any]] = []
        self.started_at = datetime.now().astimezone().isoformat(timespec="seconds")
        self.run_number += 1
        self._write_results()
        print(
            f"[Test mode] TEST 1 / {len(TEST_STEPS)} "
            f"SHOW: {TEST_STEPS[0][1]} results={self.destination}"
        )

    @property
    def current_step(self) -> tuple[str, str]:
        return TEST_STEPS[self.index]

    def status_lines(self) -> list[str]:
        if self.complete:
            return [
                "V12 TEST COMPLETE",
                f"Results saved: {self.destination}",
                "SPACE = RESTART TEST",
                "Q / ESC = QUIT",
            ]
        return [
            f"TEST {self.index + 1} / {len(TEST_STEPS)}",
            f"SHOW: {self.current_step[1]}",
            "SPACE = SAVE RESULT & NEXT",
            "Q / ESC = QUIT",
        ]

    def _write_results(self) -> None:
        json_payload = {
            "session_started": self.started_at,
            "results_directory": str(self.destination),
            "test_complete": self.complete,
            "results": self.records,
        }
        (self.destination / "results.json").write_text(
            json.dumps(json_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        with (self.destination / "results.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=self.CSV_FIELDS)
            writer.writeheader()
            for record in self.records:
                writer.writerow(
                    {
                        "timestamp": record["timestamp"],
                        "test_index": record["test_index"],
                        "test_name": record["test_name"],
                        "aihub_union": detection_summary_json(record["aihub_union"]),
                        "gt4": detection_summary_json(record["gt4"]),
                        "fps": record["fps"],
                        "screenshot": record["screenshot"],
                    }
                )

    def save_and_next(self, screenshot: np.ndarray, snapshot: FrameSnapshot) -> str:
        if self.complete:
            raise RuntimeError("cannot save a result after test completion")
        slug, test_name = self.current_step
        test_index = self.index + 1
        screenshot_name = f"test_{test_index:02d}_{slug}.jpg"
        screenshot_path = self.destination / screenshot_name
        if not cv2.imwrite(str(screenshot_path), screenshot):
            raise RuntimeError(f"could not save screenshot: {screenshot_path}")
        record = {
            "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
            "test_index": test_index,
            "test_name": test_name,
            "aihub_union": [item.as_json() for item in snapshot.aihub_union],
            "gt4": [item.as_json() for item in snapshot.gt4],
            "fps": round(float(snapshot.fps), 3),
            "screenshot": screenshot_name,
        }
        self.records.append(record)
        if self.index == len(TEST_STEPS) - 1:
            self.complete = True
            event = "complete"
            print(f"[Test complete] results={self.destination}")
        else:
            self.index += 1
            event = "next"
            print(
                f"[Test saved] {test_index}/{len(TEST_STEPS)} {test_name} "
                f"-> TEST {self.index + 1}/{len(TEST_STEPS)} {self.current_step[1]}"
            )
        self._write_results()
        return event

    def restart(self) -> None:
        if not self.complete:
            raise RuntimeError("test can only restart from the completion screen")
        self.start_new_run()


def detection_summary_json(detections: Sequence[dict[str, Any]]) -> str:
    if not detections:
        return "NONE"
    return "; ".join(
        f"{item['class_name']}:{float(item['confidence']):.3f}" for item in detections
    )


def open_capture(args: argparse.Namespace) -> cv2.VideoCapture:
    source_text = str(args.camera) if args.source is None else args.source
    is_camera = source_text.isdigit()
    source: int | str = int(source_text) if is_camera else source_text
    capture = (
        cv2.VideoCapture(source, cv2.CAP_V4L2)
        if is_camera
        else cv2.VideoCapture(source)
    )
    if not capture.isOpened():
        raise RuntimeError(f"cannot open capture source {source_text}")
    if is_camera:
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*args.fourcc))
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        capture.set(cv2.CAP_PROP_FPS, args.camera_fps)
    actual_fourcc_value = int(capture.get(cv2.CAP_PROP_FOURCC))
    actual_fourcc = "".join(
        chr((actual_fourcc_value >> (8 * index)) & 0xFF) for index in range(4)
    )
    print(
        f"[Capture] source={source_text} "
        f"{capture.get(cv2.CAP_PROP_FRAME_WIDTH):.0f}x"
        f"{capture.get(cv2.CAP_PROP_FRAME_HEIGHT):.0f} "
        f"@{capture.get(cv2.CAP_PROP_FPS):.1f} fourcc={actual_fourcc!r}"
    )
    return capture


def draw_text(
    image: np.ndarray,
    text: str,
    position: tuple[int, int],
    scale: float = 0.58,
    color: tuple[int, int, int] = (255, 255, 255),
    thickness: int = 2,
) -> None:
    cv2.putText(
        image,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def draw_interface(
    frame: np.ndarray,
    snapshot: FrameSnapshot,
    session: GuidedTestSession | None,
    show_source: bool,
    aihub_only: bool,
) -> np.ndarray:
    canvas = frame.copy()
    for item in [*snapshot.aihub_union, *snapshot.gt4]:
        x1, y1, x2, y2 = np.asarray(item.box).round().astype(int)
        color = (
            AIHUB_COLORS[item.class_id]
            if item.detector == "AIHUB_UNION"
            else GT4_COLOR
        )
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        if item.detector == "AIHUB_UNION":
            label = f"AIHUB UNION | {item.class_name} | {item.confidence:.2f}"
            if show_source:
                label += f" | {item.source}"
        else:
            label = f"GT4 | {item.class_name} | {item.confidence:.2f} | STABLE"
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1
        )
        label_top = max(0, y1 - text_height - baseline - 7)
        cv2.rectangle(
            canvas,
            (x1, label_top),
            (min(canvas.shape[1] - 1, x1 + text_width + 8), y1),
            color,
            -1,
        )
        draw_text(
            canvas,
            label,
            (x1 + 4, max(text_height + 2, y1 - baseline - 3)),
            0.46,
            (20, 20, 20),
            1,
        )

    source_rows = 1 if show_source else 0
    panel_height = (232 if session is not None else 112) + source_rows * 24
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (canvas.shape[1], panel_height), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.84, canvas, 0.16, 0, canvas)
    y = 30
    if session is not None:
        lines = session.status_lines()
        headline_color = (0, 230, 255) if not session.complete else (50, 230, 80)
        draw_text(canvas, lines[0], (12, y), 0.78, headline_color, 2)
        y += 34
        draw_text(canvas, lines[1], (12, y), 0.72, (255, 255, 255), 2)
        y += 32
        draw_text(canvas, lines[2], (12, y), 0.58, (0, 230, 255), 2)
        y += 27
        draw_text(canvas, lines[3], (12, y), 0.52, (220, 220, 220), 1)
        y += 31
    draw_text(
        canvas,
        f"AIHUB UNION: {detection_summary(snapshot.aihub_union)}",
        (12, y),
        0.52,
    )
    y += 25
    draw_text(
        canvas,
        f"GT4: {'NOT LOADED (--aihub-only)' if aihub_only else detection_summary(snapshot.gt4)}",
        (12, y),
        0.50,
    )
    y += 25
    draw_text(canvas, f"FPS: {snapshot.fps:.2f}", (12, y), 0.54)
    if show_source:
        y += 24
        draw_text(
            canvas,
            f"SOURCE DEBUG: RECYCLE raw={snapshot.recycle_raw_count} | "
            f"TRASH raw={snapshot.trash_raw_count} | "
            f"UNION final={len(snapshot.aihub_union)}",
            (12, y),
            0.46,
        )
    if session is None:
        draw_text(canvas, "Q / ESC = QUIT", (canvas.shape[1] - 185, 28), 0.48)
    return canvas


def collect_gt4_current(
    result: Any, thresholds: dict[str, float]
) -> dict[str, tuple[float, np.ndarray]]:
    current: dict[str, tuple[float, np.ndarray]] = {}
    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        if not 0 <= class_id < len(GT4_NAMES):
            raise RuntimeError(f"GT4 class id out of range: {class_id}")
        name = GT4_NAMES[class_id]
        if confidence < thresholds[name]:
            continue
        previous = current.get(name)
        if previous is None or confidence > previous[0]:
            current[name] = (
                confidence,
                np.asarray(box.xyxy[0].cpu().tolist(), dtype=np.float32),
            )
    return current


def main() -> int:
    args = parse_args()
    gt4_config = None if args.aihub_only else load_gt4_config(args.gt4_config)
    raw_names, v9_display_names, official_mapping = load_aihub_metadata(
        args.manifest, args.class_map
    )
    print(f"[Recycle engine classes] {dict(enumerate(raw_names))}")
    print(f"[Trash engine classes] {dict(enumerate(raw_names))}")
    print(f"[V9 display names] {dict(enumerate(v9_display_names))}")
    print(
        f"[AIHub mapping evidence] manifest={args.manifest} class_map={args.class_map} "
        f"mapping={official_mapping} display=V9_CLASS_NAMES_ASCII"
    )
    print(
        f"[V9 operation] mode={args.mode} ensemble={args.ensemble} "
        f"conf={args.conf} iou={args.iou} preprocessing=V9_TensorRTDetector"
    )
    if args.aihub_only:
        print("[Mode] AIHUB_ONLY: GT4 will not be loaded or run")
    else:
        print(f"[GT4 names] {dict(enumerate(GT4_NAMES))}")
        print(f"[GT4 thresholds] path={args.gt4_config} values={gt4_config}")

    gt4_model: Any | None = None
    recycle_model: TensorRTDetector | None = None
    trash_model: TensorRTDetector | None = None
    capture: cv2.VideoCapture | None = None
    try:
        if not args.aihub_only:
            from ultralytics import YOLO

            gt4_model = YOLO(str(args.gt4_engine), task="detect")
            print(f"[GT4 engine registered] {args.gt4_engine}")
        recycle_model = TensorRTDetector(args.recycle_engine, "recycle")
        trash_model = TensorRTDetector(args.trash_engine, "trash")
        zero_tensor = np.zeros((1, 3, 640, 640), dtype=np.float32)
        for _ in range(args.warmup):
            recycle_model.session.infer(zero_tensor)
            trash_model.session.infer(zero_tensor)
            if gt4_model is not None and gt4_config is not None:
                zero_frame = np.zeros((args.height, args.width, 3), dtype=np.uint8)
                gt4_model.predict(
                    source=zero_frame,
                    imgsz=args.imgsz,
                    conf=gt4_config["base_conf"],
                    iou=args.iou,
                    verbose=False,
                )
        loaded = "recycle + trash" if args.aihub_only else "recycle + trash + GT4"
        print(f"[Load check] {loaded} PASS; warmup={args.warmup}")
        if args.load_only:
            return 0

        capture = open_capture(args)
        ok, first_frame = capture.read()
        if not ok:
            raise RuntimeError("camera opened but first frame read failed")
        print(f"[Capture read] PASS shape={first_frame.shape}")
        if not args.no_display:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW_NAME, args.display_width, args.display_height)

        temporal = (
            None
            if gt4_config is None
            else GT4TemporalFilter(GT4_NAMES, gt4_config["temporal"]["window_size"])
        )
        test_session = GuidedTestSession(args.test_results_root) if args.test_mode else None
        fps_window: deque[float] = deque(maxlen=30)
        processing_ms_samples: list[float] = []
        frames = 0
        aihub_boxes_total = 0
        gt4_boxes_total = 0
        gt4_stable_counts: Counter[str] = Counter()
        started = time.perf_counter()
        pending_frame: np.ndarray | None = first_frame
        exit_reason = "unknown"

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
                    exit_reason = "camera_read_failed"
                    break
            # Match V9's processing-FPS boundary: capture latency is excluded.
            frame_started = time.perf_counter()

            recycle_raw, recycle_parts = recycle_model.infer(
                frame,
                args.conf,
                args.conf,
                args.conf,
                args.conf,
                args.iou,
                False,
            )
            trash_raw, trash_parts = trash_model.infer(
                frame,
                args.conf,
                args.conf,
                args.conf,
                args.conf,
                args.iou,
                False,
            )
            v9_union = fuse_detections(
                recycle_raw, trash_raw, args.mode, args.ensemble, args.iou
            )
            aihub_union = convert_v9_union(v9_union, v9_display_names)

            gt4_stable: list[UnifiedDetection] = []
            if gt4_model is not None and gt4_config is not None and temporal is not None:
                gt4_result = gt4_model.predict(
                    source=frame,
                    imgsz=args.imgsz,
                    conf=gt4_config["base_conf"],
                    iou=args.iou,
                    verbose=False,
                )[0]
                current_gt4 = collect_gt4_current(
                    gt4_result, gt4_config["thresholds"]
                )
                gt4_stable = temporal.update(
                    current_gt4,
                    gt4_config["thresholds"],
                    gt4_config["temporal"]["min_votes"],
                    gt4_config["temporal"]["hold_sec"],
                )

            # The two result lists deliberately remain independent. GT4 never
            # deletes, relabels, or reprioritizes a V9 AIHub UNION detection.
            aihub_boxes_total += len(aihub_union)
            gt4_boxes_total += len(gt4_stable)
            gt4_stable_counts.update(item.class_name for item in gt4_stable)

            frame_elapsed = time.perf_counter() - frame_started
            instantaneous_fps = 1.0 / max(frame_elapsed, 1e-9)
            processing_ms_samples.append(frame_elapsed * 1000.0)
            fps_window.append(instantaneous_fps)
            fps = statistics.fmean(fps_window)
            snapshot = FrameSnapshot(
                aihub_union,
                gt4_stable,
                fps,
                len(recycle_raw),
                len(trash_raw),
            )
            view = draw_interface(
                frame,
                snapshot,
                test_session,
                args.show_source,
                args.aihub_only,
            )
            frames += 1

            key = -1
            if not args.no_display:
                cv2.imshow(WINDOW_NAME, view)
                key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                exit_reason = "user_quit"
                break
            if key == 32 and test_session is not None:
                if test_session.complete:
                    test_session.restart()
                else:
                    test_session.save_and_next(view, snapshot)
                if temporal is not None:
                    temporal.reset()

            if frames == 1 or frames % args.log_every == 0:
                print(
                    f"[Frame {frames}] AIHUB_UNION={detection_summary(aihub_union)} "
                    f"GT4={detection_summary(gt4_stable)} "
                    f"FPS={fps:.2f} recycle_raw={len(recycle_raw)} "
                    f"trash_raw={len(trash_raw)} union_final={len(v9_union)} "
                    f"aihub_ms={sum(recycle_parts):.1f}+{sum(trash_parts):.1f}"
                )
            if args.max_frames and frames >= args.max_frames:
                exit_reason = "max_frames"
                break

        elapsed = time.perf_counter() - started
        print(
            f"[Run summary] frames={frames} elapsed={elapsed:.3f}s "
            f"wall_FPS={frames / elapsed if elapsed else 0.0:.3f} "
            f"processing_FPS={1000.0 / statistics.fmean(processing_ms_samples) if processing_ms_samples else 0.0:.3f} "
            f"aihub_union_boxes={aihub_boxes_total} gt4_boxes={gt4_boxes_total} "
            f"gt4_stable_counts={dict(gt4_stable_counts)} "
            f"exit={exit_reason}"
        )
        if test_session is not None:
            print(
                f"[Test results] directory={test_session.destination} "
                f"saved={len(test_session.records)}/{len(TEST_STEPS)} "
                f"complete={test_session.complete}"
            )
        return 0 if frames else 2
    finally:
        if capture is not None:
            capture.release()
        cv2.destroyAllWindows()
        if trash_model is not None:
            trash_model.close()
        if recycle_model is not None:
            recycle_model.close()


if __name__ == "__main__":
    raise SystemExit(main())
