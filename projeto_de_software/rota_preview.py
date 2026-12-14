"""Replay visual de uma rota do grafo usando videos nomeados origem-destino.

Exemplo:
  python rota_preview.py --origem 1 --destino 11 --videos-dir "...\\luis"

O relogio de exibicao usa o FPS do arquivo. A inferencia roda em paralelo para
nao deixar o video mais lento; a ultima mascara disponivel e sobreposta.
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from hermes_nav import Planejador
from hermes_visao import DEFAULT_WEIGHTS, Segmentador, VisaoComObstaculos, alvo_central
from hermes_obstaculos import desenhar_obstaculos

ROOT = Path(__file__).resolve().parent
WINDOW = "Hermes - replay de rota"
COLORS = {1: (90, 220, 70), 2: (255, 120, 80), 3: (40, 220, 250), 4: (200, 80, 250)}


def _nome_video(pasta: Path, a: int, b: int) -> tuple[Path | None, bool]:
    """Retorna video e se ele esta no sentido inverso."""
    for x, y, inverso in ((a, b, False), (b, a, True)):
        for ext in (".mp4", ".MP4", ".avi", ".mov", ".mkv"):
            candidato = pasta / f"{x}-{y}{ext}"
            if candidato.is_file():
                return candidato, inverso
    return None, False


def _mapa(planner: Planejador, route_nodes: list[int], atual: int, proximo: int | None,
          size: tuple[int, int] = (360, 230)) -> np.ndarray:
    """Desenha uma miniatura do grafo e destaca a rota atual."""
    w, h = size
    out = np.full((h, w, 3), (28, 31, 35), dtype=np.uint8)
    coords = [(d["lon"], d["lat"]) for _, d in planner.grafo.nodes(data=True)]
    minx, maxx = min(x for x, _ in coords), max(x for x, _ in coords)
    miny, maxy = min(y for _, y in coords), max(y for _, y in coords)
    padx, pady = 24, 24

    def xy(n):
        d = planner.grafo.nodes[n]
        x = padx + (d["lon"] - minx) / max(maxx - minx, 1e-12) * (w - 2 * padx)
        y = h - pady - (d["lat"] - miny) / max(maxy - miny, 1e-12) * (h - 2 * pady)
        return round(x), round(y)

    route_edges = {frozenset((route_nodes[i], route_nodes[i + 1])) for i in range(len(route_nodes) - 1)}
    for a, b in planner.grafo.edges:
        cv2.line(out, xy(a), xy(b), (72, 78, 86), 2)
        if frozenset((a, b)) in route_edges:
            cv2.line(out, xy(a), xy(b), (45, 190, 75), 4)
    for n in planner.grafo.nodes:
        col = (0, 220, 255) if n == atual else (255, 255, 255)
        if n == proximo:
            col = (0, 140, 255)
        cv2.circle(out, xy(n), 5 if n in (atual, proximo) else 3, col, -1)
        if n in (atual, proximo):
            x, y = xy(n)
            cv2.putText(out, str(n), (x + 6, y - 5), cv2.FONT_HERSHEY_SIMPLEX, .45, col, 1)
    cv2.rectangle(out, (0, 0), (w - 1, h - 1), (180, 180, 180), 1)
    cv2.putText(out, "MAPA / GRAFO", (10, 18), cv2.FONT_HERSHEY_SIMPLEX, .48, (230, 230, 230), 1)
    return out


def _compor(frame: np.ndarray | None, mapa: np.ndarray, titulo: str, status: str,
            instrucao: str, paused: bool) -> np.ndarray:
    if frame is None:
        shown = np.full((540, 960, 3), (20, 22, 25), dtype=np.uint8)
        cv2.putText(shown, "SEM IMAGEM DE CAMERA", (35, 270), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (180, 180, 180), 2)
    else:
        shown = frame.copy()
    h, w = shown.shape[:2]
    bar_h = 92
    cv2.rectangle(shown, (0, 0), (w, bar_h), (12, 14, 17), -1)
    # Todos os textos sao ASCII: a fonte padrao do OpenCV nao renderiza acentos.
    cv2.putText(shown, titulo[:125], (14, 25), cv2.FONT_HERSHEY_SIMPLEX, .62, (255, 255, 255), 2)
    cv2.putText(shown, status[:125], (14, 51), cv2.FONT_HERSHEY_SIMPLEX, .56, (0, 220, 255), 1)
    cv2.putText(shown, instrucao[:125], (14, 76), cv2.FONT_HERSHEY_SIMPLEX, .50, (230, 230, 230), 1)
    footer = "PAUSADO - ESPACO CONTINUA | Q ENCERRA" if paused else "ESPACO PAUSA | Q ENCERRA"
    cv2.putText(shown, footer, (14, h - 14), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 220, 255) if paused else (200, 200, 200), 1)
    mh, mw = mapa.shape[:2]
    scale = min((w - 20) / mw, (h - bar_h - 20) / mh, 1.0)
    mini = cv2.resize(mapa, (round(mw * scale), round(mh * scale)))
    x, y = w - mini.shape[1] - 10, 98
    if y + mini.shape[0] > h - 8:
        y = max(bar_h + 4, h - mini.shape[0] - 8)
    shown[y:y + mini.shape[0], x:x + mini.shape[1]] = mini
    return shown


def _sobrepor(frame: np.ndarray, labels: np.ndarray, alvo_x: float | None = None, obstaculos=()) -> np.ndarray:
    """Aplica mascaras e a linha amarela de centralidade."""
    out = frame.copy()
    color = np.zeros_like(out)
    for cls, bgr in COLORS.items():
        color[labels == cls] = bgr
    active = labels != 0
    out[active] = cv2.addWeighted(out, .55, color, .45, 0)[active]
    if alvo_x is not None:
        x = int(max(0., min(1., alvo_x)) * (out.shape[1] - 1))
        cv2.line(out, (x, int(out.shape[0] * .68)), (x, out.shape[0] - 1), (0, 255, 255), 4)
        cv2.putText(out, "DIRECAO", (max(4, x - 30), int(out.shape[0] * .66)),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 255), 2)
    return desenhar_obstaculos(out, obstaculos)


def _instrucao(passo, proximo: int, primeiro: bool) -> str:
    if passo.angulo_giro is not None:
        direcao = "DIREITA" if passo.angulo_giro > 0 else "ESQUERDA"
        return f"GIRE {abs(passo.angulo_giro):.0f} GRAUS PARA A {direcao} E SIGA PARA O NO {proximo}"
    if primeiro:
        return f"SIGA NO RUMO {passo.rumo_saida or 0:.0f} GRAUS PARA O NO {proximo}"
    return f"SIGA PARA O NO {proximo}"


def _inferir(segmenter, image: np.ndarray, timestamp: float):
    seen = segmenter.predict(image, timestamp)
    return seen, alvo_central(seen)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origem", required=True, help="id do no de origem")
    parser.add_argument("--destino", required=True, help="id do no de destino")
    parser.add_argument("--videos-dir", type=Path, required=True, help="pasta com videos N-M.mp4")
    parser.add_argument("--grafo", type=Path, default=ROOT / "dados" / "hermes_grafo.json")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--somente-superficies", action="store_true", help="usa apenas o modelo João original")
    parser.add_argument("--velocidade-mps", type=float, default=1.0, help="velocidade dos trechos sem video")
    args = parser.parse_args(argv)
    if args.velocidade_mps <= 0:
        parser.error("--velocidade-mps deve ser positiva")
    if not args.videos_dir.is_dir():
        parser.error(f"pasta de videos nao existe: {args.videos_dir}")

    planner = Planejador.de_arquivo(args.grafo)
    route = planner.rota(args.origem, args.destino)
    nodes = route.nos
    segmenter = (Segmentador if args.somente_superficies else VisaoComObstaculos)(args.weights, args.device)
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rota-visao")
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    paused = False
    blank = None
    try:
        for i in range(len(nodes) - 1):
            a, b = nodes[i], nodes[i + 1]
            passo = route.passos[i]
            video, inverso = _nome_video(args.videos_dir, a, b)
            edge_dist = planner.grafo.edges[a, b]["distancia_m"]
            instrucao = _instrucao(passo, b, i == 0)
            mapa = _mapa(planner, nodes, a, b)
            capture = cv2.VideoCapture(str(video)) if video else None
            if capture is not None and not capture.isOpened():
                capture.release()
                capture = None
            started = time.monotonic()
            duration = edge_dist / args.velocidade_mps
            fps = capture.get(cv2.CAP_PROP_FPS) if capture is not None else 30.
            if not fps or fps < 1 or fps > 240:
                fps = 30.
            next_frame_at = time.monotonic()
            frame = None
            latest = None
            inference_error = None
            future: Future | None = None
            end_of_video = False
            while True:
                now = time.monotonic()
                if future is not None and future.done():
                    try:
                        latest = future.result()
                        inference_error = None
                    except Exception as exc:
                        latest = None
                        inference_error = str(exc)
                    future = None
                if capture is not None and not paused and not end_of_video and now >= next_frame_at:
                    ok, frame = capture.read()
                    if not ok:
                        end_of_video = True
                    else:
                        next_frame_at += 1.0 / fps
                        if next_frame_at < now - 0.25:
                            next_frame_at = now
                        if future is None:
                            video_time = max(0., (capture.get(cv2.CAP_PROP_POS_FRAMES) - 1) / fps)
                            future = executor.submit(_inferir, segmenter, frame.copy(), video_time)
                if capture is not None and end_of_video:
                    break
                if capture is None:
                    elapsed = time.monotonic() - started
                    if elapsed >= duration and not paused:
                        break
                    remaining = max(0., duration - elapsed)
                    status = f"TRECHO SEM VIDEO -> EM MOVIMENTO | {edge_dist:.1f} M | RESTANTE {remaining:.1f} S"
                    shown = _compor(blank, mapa, f"NO {a} -> NO {b}", status, instrucao, paused)
                else:
                    view = frame
                    video_time = max(0., (capture.get(cv2.CAP_PROP_POS_FRAMES) - 1) / fps)
                    if view is not None and latest is not None and abs(video_time - latest[0].timestamp_s) <= .75:
                        seen, target = latest
                        view = _sobrepor(view, seen.labels, target, seen.obstaculos)
                    status = f"ARESTA {a} -> {b} | VIDEO: {video.name}{' (SENTIDO INVERSO)' if inverso else ''}"
                    if inference_error:
                        status = f"ERRO DE INFERENCIA: {inference_error}"
                    shown = _compor(view, mapa, f"NO {a} -> NO {b}", status, instrucao, paused)
                cv2.imshow(WINDOW, shown)
                delay = 20
                if capture is not None and not paused:
                    delay = max(1, min(20, round(max(0., next_frame_at - time.monotonic()) * 1000)))
                key = cv2.waitKey(delay) & 0xFF
                if key == ord("q") or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    return 0
                if key == 32:
                    paused = not paused
                    if paused:
                        pause_started = time.monotonic()
                    else:
                        pause_time = time.monotonic() - pause_started
                        started += pause_time
                        next_frame_at += pause_time
                if capture is None and paused:
                    continue
            if capture is not None:
                capture.release()
            arrival = _compor(blank, _mapa(planner, nodes, b, nodes[i + 2] if i + 2 < len(nodes) else None),
                              f"CHEGOU AO NO {b}", "POSICAO DO VERTICE CONFIRMADA; PREPARANDO PROXIMO TRECHO",
                              "ROTA CONTINUA", paused)
            cv2.imshow(WINDOW, arrival)
            if cv2.waitKey(450) & 0xFF == ord("q"):
                return 0
        final = _compor(blank, _mapa(planner, nodes, nodes[-1], None), f"DESTINO {nodes[-1]} ALCANCADO",
                        "ROTA CONCLUIDA", "ROBO CHEGOU AO DESTINO", paused)
        cv2.imshow(WINDOW, final)
        while cv2.waitKey(100) & 0xFF != ord("q"):
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        executor.shutdown(wait=False, cancel_futures=True)
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
