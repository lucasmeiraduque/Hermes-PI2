"""Visualizador offline: vídeo em velocidade normal e inferência em paralelo.

Teclas: espaço pausa/continua, A/D volta/avança 5 s, Q sai.
O GPS é SIMULADO no ponto informado; nenhuma saída controla motores.
"""
from __future__ import annotations

import argparse
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from coordenador import Coordenador, Posicao
from hermes_nav import Planejador
from hermes_visao import DEFAULT_WEIGHTS, Segmentador, VisaoComObstaculos
from hermes_obstaculos import desenhar_obstaculos

ROOT = Path(__file__).resolve().parent
COLORS = {1: (90, 220, 70), 2: (255, 120, 80), 3: (40, 220, 250), 4: (200, 80, 250)}


def draw(frame, result, video_s, paused):
    shown = frame.copy()
    if result and abs(video_s - result[0]) <= .75:
        _, seen, decision = result
        labels = seen.labels
        color = np.zeros_like(shown)
        for cls, bgr in COLORS.items():
            color[labels == cls] = bgr
        mask = labels != 0
        shown[mask] = cv2.addWeighted(shown, .55, color, .45, 0)[mask]
        if decision.alvo_x is not None:
            x = int(decision.alvo_x * (shown.shape[1] - 1))
            cv2.line(shown, (x, int(shown.shape[0] * .7)), (x, shown.shape[0] - 1), (0, 255, 255), 3)
        shown = desenhar_obstaculos(shown, seen.obstaculos)
        edge = decision.aresta or ("?", "?")
        status = f"{decision.acao} | aresta {edge[0]} > {edge[1]} | x={decision.alvo_x if decision.alvo_x is not None else '-'}"
    else:
        status = "Analisando quadro..." if not result else "Aguardando deteccao atualizada..."
    cv2.rectangle(shown, (0, 0), (shown.shape[1], 83), (15, 15, 15), -1)
    cv2.putText(shown, f"GPS SIMULADO | t={video_s:.1f}s | {'PAUSADO' if paused else 'VIDEO NORMAL'}",
                (14, 24), cv2.FONT_HERSHEY_SIMPLEX, .63, (255, 255, 255), 2)
    cv2.putText(shown, status[:110], (14, 51), cv2.FONT_HERSHEY_SIMPLEX, .58, (255, 255, 255), 1)
    cv2.putText(shown, "Sem comando aos motores | Espaco pausa | A/D busca | Q sai",
                (14, 74), cv2.FONT_HERSHEY_SIMPLEX, .46, (205, 205, 205), 1)
    return shown


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--lat", type=float, required=True)
    parser.add_argument("--lon", type=float, required=True)
    parser.add_argument("--precisao", type=float, default=1.)
    parser.add_argument("--destino", default="28")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--somente-superficies", action="store_true", help="usa apenas o modelo João original")
    parser.add_argument("--grafo", type=Path, default=ROOT / "dados" / "hermes_grafo.json")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    args = parser.parse_args(argv)

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        parser.error(f"vídeo ilegível: {args.video}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.
    if not math.isfinite(fps) or fps <= 0:
        fps = 30.
    planner = Planejador.de_arquivo(args.grafo)
    route = planner.rota_de_gps(args.lat, args.lon, args.destino)
    coordinator = Coordenador(planner, route)
    segmenter = (Segmentador if args.somente_superficies else VisaoComObstaculos)(args.weights, args.device)
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="visao-demo")
    future = None
    latest = None
    paused = True
    frame = None
    frame_index = -1
    next_frame_at = time.monotonic()
    window = "Hermes - integracao offline (GPS SIMULADO)"
    try:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        while True:
            now = time.monotonic()
            if frame is None or (not paused and now >= next_frame_at):
                ok, new_frame = capture.read()
                if not ok:
                    paused = True
                    if frame is None:
                        break
                else:
                    frame_index = int(capture.get(cv2.CAP_PROP_POS_FRAMES)) - 1
                    height, width = new_frame.shape[:2]
                    scale = min(1., 1280 / max(height, width))
                    frame = cv2.resize(new_frame, (round(width * scale), round(height * scale))) if scale < 1 else new_frame
                    next_frame_at = now + 1 / fps
            if frame is None:
                continue
            video_s = max(0., frame_index / fps)
            if future is not None and future.done():
                latest = future.result()
                future = None
            if future is None and (latest is None or abs(video_s - latest[0]) > .2):
                snapshot = frame.copy()
                def analyze(image=snapshot, seconds=video_s):
                    seen = segmenter.predict(image, seconds)
                    pos = Posicao(args.lat, args.lon, args.precisao, seconds)
                    return seconds, seen, coordinator.atualizar(pos, seen)
                future = executor.submit(analyze)
            cv2.imshow(window, draw(frame, latest, video_s, paused))
            key = cv2.waitKey(10) & 0xFF
            if key == ord("q") or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == 32:
                paused = not paused
                next_frame_at = time.monotonic()
            if key in (ord("a"), ord("d")):
                frame_index = max(0, frame_index + (-5 if key == ord("a") else 5) * round(fps))
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                frame = None
                latest = None
                next_frame_at = time.monotonic()
            if not paused and time.monotonic() > next_frame_at + 1 / fps:
                skip = int((time.monotonic() - next_frame_at) * fps)
                if skip:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, capture.get(cv2.CAP_PROP_POS_FRAMES) + skip)
    finally:
        capture.release()
        executor.shutdown(wait=False, cancel_futures=True)
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
