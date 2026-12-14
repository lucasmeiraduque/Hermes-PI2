"""Execucao offline/ao-vivo com camera externa e GPS NMEA serial.

Exemplo Windows (camera USB indice 0 e GPS em COM3):
  python ao_vivo.py --camera 0 --gps-port COM3 --origem 1 --destino 11 --device 0

O programa somente exibe e registra decisoes. Nenhum atuador ou motor e
acionado nesta etapa.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import cv2

from camera_stream import CameraStream
from coordenador import Coordenador, Posicao
from gps_serial import GPSFix, SerialGPS
from hermes_nav import Planejador
from hermes_visao import DEFAULT_WEIGHTS, Segmentador, VisaoComObstaculos
from rota_preview import _compor, _inferir, _mapa, _sobrepor

ROOT = Path(__file__).resolve().parent
WINDOW = "Hermes - camera e GPS ao vivo"


def _registro(decisao, fix: GPSFix | None, timestamp: float, seen=None) -> dict:
    return {
        "timestamp_s": timestamp,
        "gps": None if fix is None else {"lat": fix.lat, "lon": fix.lon,
                                           "precisao_m": fix.precisao_m,
                                           "timestamp_s": fix.timestamp_s,
                                           "origem": fix.origem},
        "acao": None if decisao is None else decisao.acao,
        "motivo": None if decisao is None else decisao.motivo,
        "aresta": None if decisao is None else decisao.aresta,
        "alvo_x": None if decisao is None else decisao.alvo_x,
        "obstaculos": [] if seen is None else [
            {"box": item.box, "confidence": item.confidence, "source": item.source,
             "original_name": item.original_name, "polygon": item.polygon}
            for item in seen.obstaculos],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", default="0", help="indice USB (0, 1...), caminho ou URL RTSP")
    parser.add_argument("--gps-port", help="porta serial do GPS, por exemplo COM3 ou /dev/ttyUSB0")
    parser.add_argument("--gps-baudrate", type=int, default=9600)
    parser.add_argument("--origem", required=True)
    parser.add_argument("--destino", required=True)
    parser.add_argument("--grafo", type=Path, default=ROOT / "dados" / "hermes_grafo.json")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--somente-superficies", action="store_true", help="usa apenas o modelo João original")
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--output", type=Path, help="JSONL opcional para auditoria")
    args = parser.parse_args(argv)

    planner = Planejador.de_arquivo(args.grafo)
    route = planner.rota(args.origem, args.destino)
    coordinator = Coordenador(planner, route)
    camera = CameraStream(args.camera, args.width, args.height)
    gps = SerialGPS(args.gps_port, args.gps_baudrate) if args.gps_port else None
    segmenter = (Segmentador if args.somente_superficies else VisaoComObstaculos)(args.weights, args.device)
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="camera-visao")
    output = args.output.open("w", encoding="utf-8") if args.output else None
    future: Future | None = None
    latest = None
    decision = None
    paused = False
    try:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        while True:
            if gps is not None:
                gps.poll()
            packet = camera.read()
            if packet is None:
                break
            frame_timestamp, frame = packet
            if future is not None and future.done():
                try:
                    seen, target = future.result()
                    latest = (seen, target)
                    fix = gps.latest if gps is not None else None
                    if fix is not None:
                        pos = Posicao(fix.lat, fix.lon, fix.precisao_m, fix.timestamp_s)
                        decision = coordinator.atualizar(pos, seen)
                        if output:
                            output.write(json.dumps(_registro(decision, fix, seen.timestamp_s, seen), ensure_ascii=False) + "\n")
                            output.flush()
                except Exception as exc:
                    decision = None
                    latest = None
                    inference_error = str(exc)
                else:
                    inference_error = ""
                future = None
            if future is None and not paused:
                future = executor.submit(_inferir, segmenter, frame.copy(), frame_timestamp)

            view = frame
            if latest is not None and abs(frame_timestamp - latest[0].timestamp_s) <= .75:
                seen, target = latest
                view = _sobrepor(view, seen.labels, target, seen.obstaculos)
            fix = gps.latest if gps is not None else None
            if gps is None:
                status = "GPS NAO CONFIGURADO - use --gps-port"
            elif fix is None:
                status = "AGUARDANDO FIX GPS"
            elif decision is None:
                status = f"GPS OK {fix.lat:.6f},{fix.lon:.6f} +/- {fix.precisao_m:.1f} M | ANALISANDO"
            else:
                status = f"{decision.acao} | {decision.motivo}"
            if 'inference_error' in locals() and inference_error:
                status = f"ERRO DE INFERENCIA: {inference_error}"
            current = coordinator.rota.nos[coordinator.indice]
            nxt = coordinator.rota.nos[coordinator.indice + 1] if coordinator.indice + 1 < len(coordinator.rota.nos) else None
            mapa = _mapa(planner, coordinator.rota.nos, current, nxt)
            shown = _compor(view, mapa, f"NO {current} -> NO {nxt if nxt is not None else current}",
                            status, "CAMERA EXTERNA | GPS SERIAL | ESPACO PAUSA | C CONFIRMA | Q SAI", paused)
            cv2.imshow(WINDOW, shown)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == 32:
                paused = not paused
            if key == ord("c") and decision is not None and decision.acao == "CONFIRMAR_NO" and decision.aresta:
                coordinator.confirmar_no(decision.aresta[1])
                decision = None
    finally:
        camera.close()
        if gps is not None:
            gps.close()
        executor.shutdown(wait=False, cancel_futures=True)
        if output:
            output.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
