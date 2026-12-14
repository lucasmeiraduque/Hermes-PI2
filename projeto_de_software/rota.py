"""Calcula uma rota no grafo do campus pela linha de comando.

Exemplos:
    python rota.py 1 28
    python rota.py "EAE" "biblioteca"
    python rota.py 35 26 --bloquear 30-31
    python rota.py --gps -19.858412 -43.918428 28
    python rota.py 1 28 --comparar
    python rota.py 1 28 --geojson rota.geojson
    python rota.py --listar
"""
import argparse
import json
import sys
from pathlib import Path

from hermes_nav import NoDesconhecido, Planejador, SemCaminho

GRAFO_PADRAO = Path(__file__).parent / "dados" / "hermes_grafo.json"


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Planejador de rotas do Hermes")
    ap.add_argument("origem", nargs="?", help="id ou parte do nome do nó de origem")
    ap.add_argument("destino", nargs="?", help="id ou parte do nome do nó de destino")
    ap.add_argument("--grafo", default=GRAFO_PADRAO, help="arquivo JSON do grafo")
    ap.add_argument("--gps", nargs=2, type=float, metavar=("LAT", "LON"),
                    help="usa a posição GPS como origem (o 1º argumento vira o destino)")
    ap.add_argument("--algoritmo", choices=["astar", "dijkstra"], default="astar")
    ap.add_argument("--bloquear", action="append", default=[], metavar="A-B",
                    help="marca o trecho A-B como bloqueado (pode repetir)")
    ap.add_argument("--comparar", action="store_true", help="roda A* e Dijkstra e compara")
    ap.add_argument("--geojson", metavar="ARQ", help="salva a rota em GeoJSON")
    ap.add_argument("--listar", action="store_true", help="lista os nós disponíveis")
    args = ap.parse_args()

    p = Planejador.de_arquivo(args.grafo)

    if args.listar:
        for n, d in sorted(p.grafo.nodes(data=True)):
            print(f"{n:>3}  {d.get('tipo', ''):<15} {d['nome']}")
        return 0

    try:
        for trecho in args.bloquear:
            a, b = (int(x) for x in trecho.split("-"))
            p.bloquear(a, b)

        if args.gps:
            destino = args.origem
            if destino is None:
                ap.error("informe o destino depois de --gps LAT LON")
            rota = p.rota_de_gps(args.gps[0], args.gps[1], destino, args.algoritmo)
        else:
            if args.origem is None or args.destino is None:
                ap.error("informe origem e destino (ou use --listar)")
            rota = p.rota(args.origem, args.destino, args.algoritmo)
    except (NoDesconhecido, SemCaminho, KeyError, ValueError) as e:
        print(f"Erro: {e}", file=sys.stderr)
        return 1

    print(rota.resumo())

    if args.comparar:
        outro = "dijkstra" if args.algoritmo == "astar" else "astar"
        r2 = p.rota(rota.origem, rota.destino, outro)
        print(f"\n{rota.algoritmo}: {rota.distancia_m:.1f} m, {rota.nos_explorados} nós explorados")
        print(f"{r2.algoritmo}: {r2.distancia_m:.1f} m, {r2.nos_explorados} nós explorados")

    if args.geojson:
        Path(args.geojson).write_text(json.dumps(rota.para_geojson(), ensure_ascii=False, indent=2),
                                      encoding="utf-8")
        print(f"\nGeoJSON salvo em {args.geojson} (abra em geojson.io para ver no mapa)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
