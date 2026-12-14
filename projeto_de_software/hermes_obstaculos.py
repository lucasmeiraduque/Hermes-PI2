"""Obstáculos do Hermes e COCO, agrupados sem alterar as superfícies João.

Implementa o modo joao_obstacles do repositório hermes-visao-comp (c89b1ef).
As coordenadas são pixels da imagem de entrada. Sem contorno, a caixa é apenas
uma aproximação; não mede distância nem garante que o caminho está livre.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
HERMES_WEIGHTS = ROOT / 'models' / 'hermes_obstaculos.pt'
COCO_WEIGHTS = ROOT / 'models' / 'yolo11m-seg.pt'
HERMES_CLASSES = frozenset({'Obstacle', 'Pedestrian', 'Person', 'Vehicle', 'Animal',
                            'Pole', 'Pothole', 'Road-barrier', 'Stairs', 'Tree',
                            'bench', 'fire-hydrant'})
COCO_CLASSES = frozenset({'person', 'car', 'truck', 'bus', 'motorcycle', 'bicycle',
                          'train', 'bench', 'chair', 'couch', 'dining table',
                          'potted plant', 'fire hydrant', 'parking meter', 'stop sign',
                          'suitcase', 'backpack', 'handbag', 'umbrella', 'bird', 'cat',
                          'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe'})


@dataclass(frozen=True)
class Obstaculo:
    box: tuple[float, float, float, float]
    confidence: float
    source: str
    original_name: str
    polygon: tuple[tuple[float, float], ...] = ()


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0., x2 - x1) * max(0., y2 - y1)
    union = max(0., a[2] - a[0]) * max(0., a[3] - a[1]) + max(0., b[2] - b[0]) * max(0., b[3] - b[1]) - intersection
    return intersection / union if union else 0.


def remover_duplicatas(items, threshold=.65):
    kept = []
    for item in sorted(items, key=lambda x: x.confidence, reverse=True):
        if not any(iou(item.box, other.box) >= threshold for other in kept):
            kept.append(item)
    return kept


class DetectorObstaculos:
    def __init__(self, device='cpu', hermes_weights=HERMES_WEIGHTS, coco_weights=COCO_WEIGHTS):
        from ultralytics import YOLO
        for path in (hermes_weights, coco_weights):
            if not Path(path).is_file():
                raise FileNotFoundError(f'Peso de obstáculos não encontrado: {path}')
        self.device = device
        self.hermes, self.coco = YOLO(str(hermes_weights)), YOLO(str(coco_weights))

    def _predict(self, model, frame, allowed, confidence, source):
        ids = [int(i) for i, name in model.names.items() if name in allowed]
        if not ids:
            return []
        result = model.predict(source=frame, conf=confidence, imgsz=640, device=self.device,
                               classes=ids, agnostic_nms=False, verbose=False)[0]
        polygons = result.masks.xy if result.masks is not None else None
        items = []
        for index, box in enumerate(result.boxes):
            name = str(result.names[int(box.cls[0].item())])
            score = float(box.conf[0].item())
            if name not in allowed or score < confidence:
                continue
            points = ()
            if polygons is not None and index < len(polygons) and len(polygons[index]) >= 3:
                points = tuple(tuple(float(v) for v in point) for point in polygons[index])
            items.append(Obstaculo(tuple(float(x) for x in box.xyxy[0].tolist()), score, source, name, points))
        return items

    def predict(self, frame):
        return remover_duplicatas(self._predict(self.hermes, frame, HERMES_CLASSES, .4, 'hermes_obstacle') +
                                  self._predict(self.coco, frame, COCO_CLASSES, .35, 'coco'))


def desenhar_obstaculos(frame: np.ndarray, obstaculos) -> np.ndarray:
    """Mostra a classe genérica sobre a imagem sem modificar a máscara original."""
    out = frame.copy()
    h, w = out.shape[:2]
    for item in obstaculos:
        x1, y1, x2, y2 = (int(round(v)) for v in item.box)
        if len(item.polygon) >= 3:
            cv2.polylines(out, [np.asarray(item.polygon, dtype=np.int32)], True, (60, 80, 255), 2)
        else:
            cv2.rectangle(out, (x1, y1), (x2, y2), (60, 80, 255), 2)
        cv2.putText(out, f'OBSTACULO {item.confidence:.0%}', (max(0, x1), min(h - 5, max(18, y1 - 5))),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, (60, 80, 255), 2, cv2.LINE_AA)
    return out
