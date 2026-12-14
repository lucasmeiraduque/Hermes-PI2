"""Segmentação das superfícies em um quadro BGR, em memória."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

CLASSES = ("sidewalk", "road", "crosswalk", "ramp")
ALLOWED = frozenset((1, 3, 4))
DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "models" / "surface_yolo11s_joao_balanced.pt"


@dataclass(frozen=True)
class Superficies:
    labels: np.ndarray  # 0 desconhecido; 1 calçada, 2 via, 3 faixa, 4 rampa
    timestamp_s: float
    obstaculos: tuple = ()  # detecções separadas; labels de João permanecem intactos


class Segmentador:
    def __init__(self, weights: Path = DEFAULT_WEIGHTS, device: str = "cpu", conf: float = .25, imgsz: int = 640):
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        if self.model.task != "segment" or [self.model.names[i] for i in range(4)] != list(CLASSES) or len(self.model.names) != 4:
            raise ValueError("checkpoint incompatível com as quatro superfícies esperadas")
        self.device, self.conf, self.imgsz = device, conf, imgsz

    def predict(self, frame_bgr: np.ndarray, timestamp_s: float) -> Superficies:
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("quadro BGR inválido")
        height, width = frame_bgr.shape[:2]
        result = self.model.predict(frame_bgr, device=self.device, conf=self.conf, imgsz=self.imgsz,
                                    retina_masks=True, verbose=False)[0]
        labels = np.zeros((height, width), dtype=np.uint8)
        confidence = np.full((height, width), -1., dtype=np.float32)
        if result.masks is not None and result.boxes is not None:
            for mask, cls, score in zip(result.masks.data, result.boxes.cls, result.boxes.conf):
                class_id = int(cls.item())
                if class_id not in range(4):
                    continue
                pixels = mask.detach().cpu().numpy()
                if pixels.shape != labels.shape:
                    pixels = cv2.resize(pixels.astype(np.float32), (width, height), interpolation=cv2.INTER_NEAREST)
                value = float(score.item())
                active = (pixels > .5) & (value > confidence)
                labels[active], confidence[active] = class_id + 1, value
        return Superficies(labels, timestamp_s)


class VisaoComObstaculos:
    """Combina João com o detector de obstáculos sem modificar suas máscaras."""

    def __init__(self, weights: Path = DEFAULT_WEIGHTS, device: str = 'cpu', *,
                 segmentador=None, detector=None):
        from hermes_obstaculos import DetectorObstaculos
        self.segmentador = segmentador if segmentador is not None else Segmentador(weights, device)
        self.detector = detector if detector is not None else DetectorObstaculos(device)

    def predict(self, frame_bgr: np.ndarray, timestamp_s: float) -> Superficies:
        superficies = self.segmentador.predict(frame_bgr, timestamp_s)
        return Superficies(superficies.labels, superficies.timestamp_s,
                           tuple(self.detector.predict(frame_bgr)))


def alvo_central(superficies: Superficies, permitted: tuple[str, ...] = ("sidewalk", "crosswalk", "ramp")) -> float | None:
    """Sugere x normalizado no interior de uma região conectada à base do quadro.

    Sem calibração da câmera, essa medida é apenas uma sugestão visual para
    simulação; não representa folga física nem comando de direção.
    """
    labels = superficies.labels
    if labels.ndim != 2 or not labels.size:
        return None
    ids = [CLASSES.index(name) + 1 for name in permitted if name in CLASSES and name != "road"]
    mask = np.isin(labels, ids).astype(np.uint8)
    height, width = mask.shape
    if height < 8 or width < 8 or not mask.any():
        return None
    count, components, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    bottom = components[max(0, int(height * .88)):height, int(width * .3):max(int(width * .7), 1)]
    candidates = [i for i in range(1, count) if np.any(bottom == i) and stats[i, cv2.CC_STAT_AREA] >= mask.size * .01]
    if not candidates:
        return None
    selected = max(candidates, key=lambda i: stats[i, cv2.CC_STAT_AREA])
    y = min(height - 1, int(height * .75))
    row = (components[y] == selected).astype(np.uint8)
    if not row.any():
        return None
    clearance = cv2.distanceTransform((components == selected).astype(np.uint8), cv2.DIST_L2, 5)[y]
    score = clearance - .15 * np.abs(np.arange(width) - width / 2)
    score[row == 0] = -np.inf
    return float(np.argmax(score) / max(width - 1, 1))
