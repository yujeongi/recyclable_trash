#!/usr/bin/env python3
"""Internal-LAN web server for the V16 UI-only TensorRT waste sorter."""

from __future__ import annotations

import argparse
import json
import logging
import signal
import statistics
import threading
import time
from collections import deque
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlparse

import cv2
import numpy as np

from final_waste_sorter_v16 import (
    BASE_DIR,
    GT4_NAMES,
    FrameResult,
    GT4V23Detector,
    convert_aihub_union,
    convert_gt4,
    draw_interface,
    final_decision,
    load_config,
    merge_cross_source,
    open_capture,
    verify_paths,
)
from recycle_both_union import fuse_detections
from run_aihub_waste_tensorrt import (
    CLASS_NAMES_ASCII,
    TensorRTDetector,
    TensorRTStateClassifier,
)
from run_v12_final_camera import GT4TemporalFilter


WEB_DIR = BASE_DIR / "web_v16"
LOGGER = logging.getLogger("v16-web")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=BASE_DIR / "final_waste_sorter_v15_config.json"
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8088)
    parser.add_argument("--camera", type=int)
    parser.add_argument("--source", help="optional image/video path or camera index")
    parser.add_argument("--jpeg-quality", type=int, default=82)
    parser.add_argument("--debug-overlay", action="store_true")
    parser.add_argument("--no-state", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--logs-dir", type=Path, default=BASE_DIR / "logs")
    args = parser.parse_args()
    if not args.config.is_file():
        parser.error(f"config does not exist: {args.config}")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be in 1..65535")
    if not 40 <= args.jpeg_quality <= 100:
        parser.error("--jpeg-quality must be in 40..100")
    if args.max_frames < 0:
        parser.error("--max-frames must be non-negative")
    return args


def configure_logging(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    stream = logging.StreamHandler()
    stream.setFormatter(formatter)
    file_handler = logging.FileHandler(
        directory / "v16_web.log", encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    LOGGER.setLevel(logging.INFO)
    LOGGER.handlers.clear()
    LOGGER.addHandler(stream)
    LOGGER.addHandler(file_handler)


class InferenceService:
    """One camera/inference producer shared by every browser client."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.stop_event = threading.Event()
        self.condition = threading.Condition()
        self.latest_jpeg: bytes | None = None
        self.frame_sequence = 0
        self.thread: threading.Thread | None = None
        self.status: dict[str, Any] = {
            "service": "starting",
            "decision": "READY",
            "fps": 0.0,
            "processing_ms": 0.0,
            "frame_id": 0,
            "general_count": 0,
            "recyclable_count": 0,
            "state_count": 0,
            "state_ms": 0.0,
            "objects": [],
            "error": None,
            "updated_at": None,
        }

    def start(self) -> None:
        self.thread = threading.Thread(
            target=self._run, name="v16-inference", daemon=True
        )
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        with self.condition:
            self.condition.notify_all()
        if self.thread is not None:
            self.thread.join(timeout=10.0)

    def snapshot(self) -> dict[str, Any]:
        with self.condition:
            return json.loads(json.dumps(self.status, ensure_ascii=False))

    def wait_for_frame(
        self, previous_sequence: int, timeout: float = 5.0
    ) -> tuple[int, bytes | None]:
        with self.condition:
            self.condition.wait_for(
                lambda: self.frame_sequence != previous_sequence
                or self.stop_event.is_set(),
                timeout=timeout,
            )
            return self.frame_sequence, self.latest_jpeg

    def _publish(self, jpeg: bytes, status: dict[str, Any]) -> None:
        with self.condition:
            self.latest_jpeg = jpeg
            self.frame_sequence += 1
            self.status = status
            self.condition.notify_all()

    def _set_service_state(self, state: str, error: str | None = None) -> None:
        with self.condition:
            self.status["service"] = state
            self.status["error"] = error
            self.status["updated_at"] = datetime.now().astimezone().isoformat(
                timespec="milliseconds"
            )
            self.condition.notify_all()

    def _run(self) -> None:
        gt4_model: GT4V23Detector | None = None
        recycle_model: TensorRTDetector | None = None
        trash_model: TensorRTDetector | None = None
        state_model: TensorRTStateClassifier | None = None
        capture: cv2.VideoCapture | None = None
        try:
            config = load_config(self.args.config)
            paths = verify_paths(config)
            gt4_model = GT4V23Detector(paths["gt4"])
            recycle_model = TensorRTDetector(paths["recycle"], "recycle")
            trash_model = TensorRTDetector(paths["trash"], "trash")
            state_enabled = (
                bool(config["state_model"]["enabled"]) and not self.args.no_state
            )
            if state_enabled:
                state_model = TensorRTStateClassifier(
                    paths["state"], float(config["state_model"]["confidence"])
                )

            warmup = int(config["inference"]["warmup"])
            gt4_model.warmup(warmup)
            detector_tensor = np.zeros((1, 3, 640, 640), dtype=np.float32)
            state_tensor = np.zeros((1, 3, 224, 224), dtype=np.float32)
            for _ in range(warmup):
                recycle_model.session.infer(detector_tensor)
                trash_model.session.infer(detector_tensor)
                if state_model is not None:
                    state_model.session.infer(state_tensor)

            capture_args = SimpleNamespace(
                source=self.args.source,
                camera=(
                    int(config["camera"]["index"])
                    if self.args.camera is None else self.args.camera
                ),
            )
            capture = open_capture(config, capture_args)
            temporal = GT4TemporalFilter(
                GT4_NAMES, int(config["gt4"]["temporal"]["window_size"])
            )
            conf = float(config["inference"]["conf"])
            iou = float(config["inference"]["iou"])
            cross_iou = float(config["inference"]["cross_model_iou"])
            fps_window: deque[float] = deque(maxlen=30)
            frame_id = 0
            self._set_service_state("running")
            LOGGER.info(
                "inference ready: camera=%s state=%s warmup=%d",
                capture_args.source if capture_args.source is not None else capture_args.camera,
                state_model is not None,
                warmup,
            )

            while not self.stop_event.is_set():
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError("camera/video frame read failed")
                started = time.perf_counter()
                recycle_raw, _ = recycle_model.infer(
                    frame, conf, conf, conf, conf, iou, False
                )
                trash_raw, _ = trash_model.infer(
                    frame, conf, conf, conf, conf, iou, False
                )
                union_raw = fuse_detections(
                    recycle_raw, trash_raw, "both", "union", iou
                )

                state_ms = 0.0
                state_count = 0
                if state_model is not None:
                    targets = (
                        TensorRTStateClassifier.LABEL_CLASS_IDS
                        | TensorRTStateClassifier.DENT_CLASS_IDS
                    )
                    for item in union_raw:
                        if item.class_id not in targets:
                            continue
                        state_ms += sum(state_model.apply(frame, item))
                        state_count += 1
                aihub_union = convert_aihub_union(union_raw, CLASS_NAMES_ASCII)

                gt4_config = config["gt4"]
                gt4_current, _ = gt4_model.infer_current(
                    frame, gt4_config["thresholds"]
                )
                gt4_base = temporal.update(
                    gt4_current,
                    gt4_config["thresholds"],
                    int(gt4_config["temporal"]["min_votes"]),
                    float(gt4_config["temporal"]["hold_sec"]),
                )
                gt4_stable = convert_gt4(gt4_base)
                final_detections, suppressed = merge_cross_source(
                    [*gt4_stable, *aihub_union], cross_iou
                )
                decision = final_decision(final_detections)
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                fps_window.append(1000.0 / max(elapsed_ms, 1e-9))
                fps = statistics.fmean(fps_window)
                frame_id += 1
                result = FrameResult(
                    aihub_union,
                    gt4_stable,
                    final_detections,
                    suppressed,
                    decision,
                    fps,
                    elapsed_ms,
                    len(recycle_raw),
                    len(trash_raw),
                    len(gt4_current),
                    state_ms,
                    state_count,
                )
                view = draw_interface(
                    frame, result, self.args.debug_overlay, stage_text=None
                )
                encoded_ok, encoded = cv2.imencode(
                    ".jpg",
                    view,
                    [cv2.IMWRITE_JPEG_QUALITY, self.args.jpeg_quality],
                )
                if not encoded_ok:
                    raise RuntimeError("JPEG encoding failed")
                general_count = sum(
                    item.category == "GENERAL_TRASH" for item in final_detections
                )
                recyclable_count = sum(
                    item.category == "RECYCLABLE" for item in final_detections
                )
                self._publish(
                    encoded.tobytes(),
                    {
                        "service": "running",
                        "decision": decision,
                        "fps": round(fps, 3),
                        "processing_ms": round(elapsed_ms, 3),
                        "frame_id": frame_id,
                        "general_count": general_count,
                        "recyclable_count": recyclable_count,
                        "state_count": state_count,
                        "state_ms": round(state_ms, 3),
                        "objects": [item.as_json() for item in final_detections],
                        "error": None,
                        "updated_at": datetime.now().astimezone().isoformat(
                            timespec="milliseconds"
                        ),
                    },
                )
                if frame_id == 1 or frame_id % 300 == 0:
                    LOGGER.info(
                        "frame=%d decision=%s objects=%d fps=%.2f state=%d/%.1fms",
                        frame_id,
                        decision,
                        len(final_detections),
                        fps,
                        state_count,
                        state_ms,
                    )
                if self.args.max_frames and frame_id >= self.args.max_frames:
                    self._set_service_state("complete")
                    break
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            LOGGER.exception("inference service failed")
            self._set_service_state("error", message)
        finally:
            if capture is not None:
                capture.release()
            if state_model is not None:
                state_model.close()
            if trash_model is not None:
                trash_model.close()
            if recycle_model is not None:
                recycle_model.close()
            if gt4_model is not None:
                gt4_model.close()
            LOGGER.info("inference service stopped")


class V15HTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], service: InferenceService) -> None:
        super().__init__(address, V15RequestHandler)
        self.service = service


class V15RequestHandler(BaseHTTPRequestHandler):
    server: V15HTTPServer

    def log_message(self, format_string: str, *args: Any) -> None:
        LOGGER.info("http %s - %s", self.client_address[0], format_string % args)

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler contract
        path = urlparse(self.path).path
        if path == "/":
            self._send_file(WEB_DIR / "index.html", "text/html; charset=utf-8")
        elif path == "/style.css":
            self._send_file(WEB_DIR / "style.css", "text/css; charset=utf-8")
        elif path == "/app.js":
            self._send_file(WEB_DIR / "app.js", "text/javascript; charset=utf-8")
        elif path == "/api/status":
            self._send_json(self.server.service.snapshot())
        elif path == "/healthz":
            status = self.server.service.snapshot()
            code = (
                HTTPStatus.OK
                if status["service"] in ("starting", "running", "complete")
                else HTTPStatus.SERVICE_UNAVAILABLE
            )
            self._send_json(
                {"ok": code == HTTPStatus.OK, "service": status["service"]}, code
            )
        elif path == "/stream.mjpg":
            self._send_stream()
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def _send_file(self, path: Path, content_type: str) -> None:
        if not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        payload = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def _send_json(
        self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_stream(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.end_headers()
        sequence = -1
        try:
            while not self.server.service.stop_event.is_set():
                next_sequence, jpeg = self.server.service.wait_for_frame(sequence)
                if jpeg is None or next_sequence == sequence:
                    continue
                sequence = next_sequence
                self.wfile.write(b"--frame\r\n")
                self.wfile.write(b"Content-Type: image/jpeg\r\n")
                self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode())
                self.wfile.write(jpeg)
                self.wfile.write(b"\r\n")
        except (BrokenPipeError, ConnectionResetError):
            return


def main() -> int:
    args = parse_args()
    configure_logging(args.logs_dir)
    for required in (WEB_DIR / "index.html", WEB_DIR / "style.css", WEB_DIR / "app.js"):
        if not required.is_file():
            raise FileNotFoundError(required)
    service = InferenceService(args)
    server = V15HTTPServer((args.host, args.port), service)
    service.start()

    def request_shutdown(_signum: int, _frame: Any) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, request_shutdown)
    signal.signal(signal.SIGTERM, request_shutdown)
    LOGGER.info("web UI listening on http://%s:%d", args.host, args.port)
    try:
        server.serve_forever(poll_interval=0.5)
    finally:
        server.server_close()
        service.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
