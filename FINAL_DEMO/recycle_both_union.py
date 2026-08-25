"""Fusion helpers for recycle+trash TensorRT detector union/consensus."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from run_aihub_waste_tensorrt import Detection, box_iou


def clone_detection(item: Detection, source: str | None = None) -> Detection:
    """Clone detector-owned fields so fusion never mutates raw results."""
    return Detection(
        box=np.asarray(item.box, dtype=np.float32).copy(),
        score=float(item.score),
        class_id=int(item.class_id),
        source=item.source if source is None else source,
    )


def _source_label(sources: set[str]) -> str:
    has_recycle = "recycle" in sources or "both" in sources
    has_trash = "trash" in sources or "both" in sources
    if has_recycle and has_trash:
        return "both"
    if has_recycle:
        return "recycle"
    if has_trash:
        return "trash"
    raise RuntimeError(f"invalid detector sources: {sources}")


def union_detections(
    recycle: Sequence[Detection],
    trash: Sequence[Detection],
    iou_threshold: float,
) -> list[Detection]:
    """Class-aware NMS union; standalone detections from either model survive."""
    combined = [*recycle, *trash]
    kept: list[Detection] = []
    for class_id in range(9):
        candidates = sorted(
            (item for item in combined if item.class_id == class_id),
            key=lambda item: item.score,
            reverse=True,
        )
        while candidates:
            best = candidates.pop(0)
            sources = {best.source}
            survivors: list[Detection] = []
            if candidates:
                overlaps = box_iou(best.box, np.stack([item.box for item in candidates]))
                for item, overlap in zip(candidates, overlaps):
                    if float(overlap) >= iou_threshold:
                        sources.add(item.source)
                    else:
                        survivors.append(item)
            kept.append(clone_detection(best, _source_label(sources)))
            candidates = survivors
    return sorted(kept, key=lambda item: item.score, reverse=True)


def consensus_detections(
    recycle: Sequence[Detection],
    trash: Sequence[Detection],
    iou_threshold: float,
) -> list[Detection]:
    """Diagnostic consensus; only cross-model same-class overlaps survive."""
    pairs: list[tuple[float, float, int, int, Detection, Detection]] = []
    for recycle_index, left in enumerate(recycle):
        matching = [
            (trash_index, right)
            for trash_index, right in enumerate(trash)
            if right.class_id == left.class_id
        ]
        if not matching:
            continue
        overlaps = box_iou(left.box, np.stack([right.box for _, right in matching]))
        for (trash_index, right), overlap in zip(matching, overlaps):
            if float(overlap) >= iou_threshold:
                pairs.append((
                    max(left.score, right.score),
                    float(overlap),
                    recycle_index,
                    trash_index,
                    left,
                    right,
                ))
    pairs.sort(key=lambda item: (item[0], item[1]), reverse=True)
    used_recycle: set[int] = set()
    used_trash: set[int] = set()
    kept: list[Detection] = []
    for _, _, recycle_index, trash_index, left, right in pairs:
        if recycle_index in used_recycle or trash_index in used_trash:
            continue
        used_recycle.add(recycle_index)
        used_trash.add(trash_index)
        kept.append(clone_detection(left if left.score >= right.score else right, "both"))
    return sorted(kept, key=lambda item: item.score, reverse=True)


def fuse_detections(
    recycle: Sequence[Detection],
    trash: Sequence[Detection],
    mode: str,
    ensemble: str,
    iou_threshold: float,
) -> list[Detection]:
    if mode == "recycle":
        return [clone_detection(item, "recycle") for item in recycle]
    if mode == "trash":
        return [clone_detection(item, "trash") for item in trash]
    if mode != "both":
        raise ValueError(f"unsupported mode: {mode}")
    if ensemble == "union":
        return union_detections(recycle, trash, iou_threshold)
    if ensemble == "consensus":
        return consensus_detections(recycle, trash, iou_threshold)
    raise ValueError(f"unsupported ensemble: {ensemble}")
