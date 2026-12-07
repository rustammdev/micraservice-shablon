# SPDX-License-Identifier: AGPL-3.0-only
"""The YOLO detector. The one module in this service that touches ultralytics."""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence

import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO

from app.detection import PersonDetections, resolve_device

__all__ = ["PersonDetector"]

_LOGGER = logging.getLogger(__name__)
_PERSON_CLASS_ID = 0


class PersonDetector:
    """YOLO wrapper restricted to the COCO ``person`` class.

    A ``*-pose`` checkpoint additionally yields keypoints, which is what lets the
    pipeline tell someone working at a desk from someone standing beside it.
    """

    def __init__(
        self,
        *,
        model: str,
        device: str,
        confidence: float,
        iou: float,
        image_size: int,
        half_precision: bool,
    ) -> None:
        self._model_name = model
        self._confidence = confidence
        self._iou = iou
        self._image_size = image_size
        self.device = resolve_device(device)
        # fp16 on Apple Silicon too. Measured 2026-12-02 on an M5 Pro over three
        # room cameras at 1600 px: 17 ms a frame against 33 ms at fp32, the same
        # people found, boxes within 2.2 px and keypoints within 1.2 px.
        accelerated = self.device.startswith("cuda") or self.device == "mps"
        self._quantize = 16 if half_precision and accelerated else None
        self._model = YOLO(model)
        self._model.to(self.device)
        # Instances are cached and shared across pipeline runs; YOLO predict is
        # stateful enough that concurrent calls must be serialised.
        self._infer_lock = threading.Lock()
        _LOGGER.info("Loaded %s on %s (fp%s)", model, self.device, self._quantize or 32)

    @property
    def provides_pose(self) -> bool:
        return "pose" in self._model_name

    def detect(self, image: np.ndarray) -> PersonDetections:
        with self._infer_lock:
            result = self._model.predict(image, **self._arguments())[0]
        return _read(result)

    def detect_many(self, images: Sequence[np.ndarray]) -> list[PersonDetections]:
        """``detect`` over several frames, in fewer passes: the same answers, sooner.

        Frames go through the model together when they are the same shape, and
        cameras rarely are - handed a mixed list, ultralytics pads every frame
        out to a square, which is both slower and a different input. So each
        frame is brought to the model's size here first, by the same resize the
        single path would have done, and the boxes are scaled back afterwards.
        Frames of one aspect ratio then share a pass whatever their resolution.

        Measured 2026-12-02 on an M5 Pro over twelve frames from 2560x1440 and
        3200x1800 cameras: boxes, scores and keypoints equal to ``detect``'s to
        the hundredth of a pixel, 13.5 ms a frame in passes of four against 18.
        """
        fitted = [_fitted(image, self._image_size) for image in images]
        groups: dict[tuple[int, int], list[int]] = {}
        for index, (small, _, _) in enumerate(fitted):
            groups.setdefault(small.shape[:2], []).append(index)
        found: list[PersonDetections | None] = [None] * len(fitted)
        with self._infer_lock:
            for members in groups.values():
                results = self._model.predict([fitted[index][0] for index in members], **self._arguments())
                for index, result in zip(members, results, strict=True):
                    found[index] = _scaled(_read(result), fitted[index][1], fitted[index][2])
        return [one for one in found if one is not None]

    def _arguments(self) -> dict[str, object]:
        return {
            "classes": [_PERSON_CLASS_ID],
            "conf": self._confidence,
            "iou": self._iou,
            "imgsz": self._image_size,
            "quantize": self._quantize,
            "verbose": False,
        }


def _read(result) -> PersonDetections:
    detections = sv.Detections.from_ultralytics(result)

    keypoints = confidence = None
    if result.keypoints is not None and result.keypoints.xy is not None:
        keypoints = result.keypoints.xy.cpu().numpy()
        if result.keypoints.conf is not None:
            confidence = result.keypoints.conf.cpu().numpy()
        else:
            confidence = np.ones(keypoints.shape[:2])
    return PersonDetections(detections, keypoints, confidence)


def _fitted(image: np.ndarray, size: int) -> tuple[np.ndarray, float, float]:
    """The frame at the size the model takes it, and what to multiply by to get back."""
    height, width = image.shape[:2]
    ratio = min(size / height, size / width)
    new_width, new_height = round(width * ratio), round(height * ratio)
    if (new_width, new_height) == (width, height):
        return image, 1.0, 1.0
    small = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    return small, width / new_width, height / new_height


def _scaled(found: PersonDetections, across: float, down: float) -> PersonDetections:
    if across == 1.0 and down == 1.0:
        return found
    detections = found.detections
    detections.xyxy = (detections.xyxy * np.array([across, down, across, down])).astype(detections.xyxy.dtype)
    keypoints = found.keypoints
    if keypoints is not None:
        keypoints = (keypoints * np.array([across, down])).astype(keypoints.dtype)
    return PersonDetections(detections, keypoints, found.keypoint_confidence)
