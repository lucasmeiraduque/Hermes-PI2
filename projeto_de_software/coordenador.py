"""Coordenação offline entre rota, posição aproximada e segmentação."""
from __future__ import annotations

import math
from dataclasses import dataclass

from hermes_nav import Planejador, Rota, SemCaminho
from hermes_nav.geo import haversine
from hermes_visao import Superficies, alvo_central

RAIO_CHEGADA_M = 1.5
ERRO_MAPA_M = 1.0
LIMITE_ERRO_GPS_M = 8.0


@dataclass(frozen=True)
class Posicao:
    lat: float
    lon: float
    precisao_m: float
    timestamp_s: float


@dataclass(frozen=True)
class Decisao:
    acao: str  # GUIAR (simulação), PARAR, CONFIRMAR_NO, CONCLUIDO, REPLANEJAR
    motivo: str
    aresta: tuple[int, int] | None
    distancia_aresta_m: float | None = None
    distancia_proximo_no_m: float | None = None
    margem_localizacao_m: float | None = None
    alvo_x: float | None = None


def distancia_segmento_m(pos: Posicao, start, end) -> float:
    """Distância GPS ao segmento em projeção local, limitada às extremidades."""
    lat0 = math.radians(pos.lat)
    scale = 111_195.0
    ax, ay = (start.lon - pos.lon) * scale * math.cos(lat0), (start.lat - pos.lat) * scale
    bx, by = (end.lon - pos.lon) * scale * math.cos(lat0), (end.lat - pos.lat) * scale
    dx, dy = bx - ax, by - ay
    t = max(0., min(1., -(ax * dx + ay * dy) / (dx * dx + dy * dy))) if dx * dx + dy * dy > 1e-9 else 0.
    return math.hypot(ax + t * dx, ay + t * dy)


class Coordenador:
    """Gera decisões auditáveis; não possui interface com atuadores."""

    def __init__(self, planejador: Planejador, rota: Rota, max_age_s: float = 1.0):
        if not rota.passos:
            raise ValueError("rota vazia")
        self.planejador, self.rota, self.max_age_s = planejador, rota, max_age_s
        self.indice = 0
        self.chegadas_consecutivas = 0
        self.bloqueios_consecutivos = 0

    def confirmar_no(self, no_id: int) -> None:
        if self.indice + 1 >= len(self.rota.passos) or self.rota.passos[self.indice + 1].no != no_id:
            raise ValueError("confirmação não corresponde ao próximo nó")
        self.indice += 1
        self.chegadas_consecutivas = 0

    def atualizar(self, pos: Posicao, visao: Superficies, bloqueio: bool = False) -> Decisao:
        if self.indice >= len(self.rota.passos) - 1:
            return Decisao("CONCLUIDO", "destino confirmado", None)
        anterior, proximo = self.rota.passos[self.indice:self.indice + 2]
        aresta = (anterior.no, proximo.no)

        def parar(motivo, lateral=None, dist=None, margem=None):
            self.chegadas_consecutivas = 0
            return Decisao("PARAR", motivo, aresta, lateral, dist, margem)

        if not all(math.isfinite(v) for v in (pos.lat, pos.lon, pos.precisao_m, pos.timestamp_s, visao.timestamp_s)) or pos.precisao_m < 0:
            return parar("posição ou horário inválido")
        if abs(pos.timestamp_s - visao.timestamp_s) > self.max_age_s:
            return parar("posição e quadro sem sincronização")
        if pos.precisao_m > LIMITE_ERRO_GPS_M:
            return parar("GPS impreciso")
        lateral = distancia_segmento_m(pos, anterior, proximo)
        margem = RAIO_CHEGADA_M + pos.precisao_m + ERRO_MAPA_M
        dist = haversine(pos.lat, pos.lon, proximo.lat, proximo.lon)
        if lateral > margem:
            return parar("posição fora do corredor provável", lateral, dist, margem)

        if bloqueio:
            self.bloqueios_consecutivos += 1
            self.chegadas_consecutivas = 0
            if self.bloqueios_consecutivos >= 3:
                try:
                    nova = self.planejador.replanejar(anterior.no, self.rota.destino, aresta)
                except SemCaminho:
                    return Decisao("PARAR", "aresta bloqueada; não há rota alternativa", aresta, lateral, dist, margem)
                self.rota, self.indice, self.bloqueios_consecutivos = nova, 0, 0
                return Decisao("REPLANEJAR", "bloqueio persistente; nova rota calculada", aresta, lateral, dist, margem)
            return Decisao("PARAR", "bloqueio observado; aguardando confirmação", aresta, lateral, dist, margem)
        self.bloqueios_consecutivos = 0

        permitted = tuple(self.planejador.grafo.edges[aresta]["superficies_permitidas"])
        alvo = alvo_central(visao, permitted)
        if alvo is None:
            return parar("sem superfície permitida conectada à base do quadro", lateral, dist, margem)

        if dist <= RAIO_CHEGADA_M and pos.precisao_m <= RAIO_CHEGADA_M:
            self.chegadas_consecutivas += 1
            if self.chegadas_consecutivas >= 2:
                edge_length = self.planejador.grafo.edges[aresta]["distancia_m"]
                if proximo.referencia or proximo.tipo == "faixa_pedestre" or edge_length <= 2 * RAIO_CHEGADA_M:
                    return Decisao("CONFIRMAR_NO", "marco visual ou nó próximo exige confirmação", aresta, lateral, dist, margem, alvo)
                self.confirmar_no(proximo.no)
                return Decisao("CONCLUIDO" if self.indice == len(self.rota.passos) - 1 else "GUIAR",
                               "nó alcançado por duas posições consistentes; simulação", aresta, lateral, dist, margem, alvo)
        else:
            self.chegadas_consecutivas = 0
        return Decisao("GUIAR", "trajetória visual sugerida na aresta da rota", aresta, lateral, dist, margem, alvo)
