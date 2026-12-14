"""Abstracao minima para camera USB, webcam integrada, arquivo ou RTSP."""
from __future__ import annotations

import os
import time
from pathlib import Path

import cv2


def camera_source(value: str) -> int | str:
    """Converte ``0``/``1`` em indice de camera; preserva URL e caminho."""
    text = str(value).strip()
    return int(text) if text.isdigit() else text


class CameraStream:
    def __init__(self, source: str | int, width: int | None = None, height: int | None = None,
                 fps: float | None = None):
        self.source = camera_source(source) if isinstance(source, str) else source
        backend = cv2.CAP_DSHOW if os.name == "nt" and isinstance(self.source, int) else cv2.CAP_ANY
        self.capture = cv2.VideoCapture(self.source, backend)
        if not self.capture.isOpened():
            raise RuntimeError(f"nao foi possivel abrir camera: {source}")
        if width:
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if fps:
            self.capture.set(cv2.CAP_PROP_FPS, fps)

    @property
    def reported_fps(self) -> float:
        value = float(self.capture.get(cv2.CAP_PROP_FPS) or 0.)
        return value if 1.0 <= value <= 240.0 else 0.0

    def read(self) -> tuple[float, object] | None:
        ok, frame = self.capture.read()
        return (time.monotonic(), frame) if ok else None

    def close(self) -> None:
        self.capture.release()

    def __enter__(self) -> "CameraStream":
        return self

    def __exit__(self, *_args) -> None:
        self.close()
