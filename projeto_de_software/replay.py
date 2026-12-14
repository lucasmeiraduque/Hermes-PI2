"""Reproduz decisões offline com uma foto ou um vídeo e um log GPS CSV.

Exemplos:
  python replay.py --image foto.jpg --lat -19.85845 --lon -43.91843 --precisao 1 --destino 28
  python replay.py --video percurso.mp4 --gps-csv percurso.csv --destino 28

CSV: timestamp_s,lat,lon,precisao_m (um instante do vídeo por linha).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2

from coordenador import Coordenador, Posicao
from hermes_nav import Planejador
from hermes_visao import DEFAULT_WEIGHTS, Segmentador, VisaoComObstaculos

ROOT = Path(__file__).resolve().parent


def events(args):
    if args.image:
        frame = cv2.imread(str(args.image))
        if frame is None:
            raise ValueError(f"imagem ilegível: {args.image}")
        yield Posicao(args.lat, args.lon, args.precisao, 0.), frame
        return
    with args.gps_csv.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("log GPS vazio")
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise ValueError(f"vídeo ilegível: {args.video}")
    try:
        for row in rows:
            t = float(row["timestamp_s"])
            capture.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"não foi possível ler vídeo em {t:.2f}s")
            yield Posicao(float(row["lat"]), float(row["lon"]), float(row["precisao_m"]), t), frame
    finally:
        capture.release()


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--video", type=Path)
    parser.add_argument("--gps-csv", type=Path)
    parser.add_argument("--lat", type=float)
    parser.add_argument("--lon", type=float)
    parser.add_argument("--precisao", type=float)
    parser.add_argument("--destino", required=True)
    parser.add_argument("--grafo", type=Path, default=ROOT / "dados" / "hermes_grafo.json")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--somente-superficies", action="store_true", help="usa apenas o modelo João original")
    parser.add_argument("--output", type=Path, help="JSON Lines opcional de decisões")
    args = parser.parse_args(argv)
    if args.video and not args.gps_csv:
        parser.error("--video exige --gps-csv")
    if args.image and any(v is None for v in (args.lat, args.lon, args.precisao)):
        parser.error("--image exige --lat, --lon e --precisao")
    planner = Planejador.de_arquivo(args.grafo)
    segmenter = (Segmentador if args.somente_superficies else VisaoComObstaculos)(args.weights, args.device)
    coordinator = None
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
    output = args.output.open("w", encoding="utf-8") if args.output else None
    try:
        for pos, frame in events(args):
            if coordinator is None:
                route = planner.rota_de_gps(pos.lat, pos.lon, args.destino)
                coordinator = Coordenador(planner, route)
                if route.aviso:
                    print(json.dumps({"aviso": route.aviso}, ensure_ascii=False))
            seen = segmenter.predict(frame, pos.timestamp_s)
            decision = coordinator.atualizar(pos, seen)
            record = {"timestamp_s": pos.timestamp_s, "acao": decision.acao,
                      "motivo": decision.motivo, "aresta": decision.aresta,
                      "distancia_aresta_m": decision.distancia_aresta_m,
                      "distancia_proximo_no_m": decision.distancia_proximo_no_m,
                      "margem_localizacao_m": decision.margem_localizacao_m,
                      "alvo_x": decision.alvo_x,
                      "obstaculos": [{"box": item.box, "confidence": item.confidence,
                                      "source": item.source, "original_name": item.original_name,
                                      "polygon": item.polygon} for item in seen.obstaculos]}
            line = json.dumps(record, ensure_ascii=False)
            print(line)
            if output:
                output.write(line + "\n")
    finally:
        if output:
            output.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
