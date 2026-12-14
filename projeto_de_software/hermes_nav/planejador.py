"""Planejamento de rotas do Hermes sobre o grafo do campus.

Uso básico:
    from hermes_nav import Planejador
    p = Planejador.de_arquivo("dados/hermes_grafo.json")
    rota = p.rota(1, 28)          # por id
    rota = p.rota("EAE", "Biblioteca")  # por trecho do nome
    print(rota.resumo())
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx

from .geo import diferenca_angular, haversine, manobra, rumo

# Distância máxima (m) entre a posição GPS e o nó mais próximo para
# considerarmos que o robô está "em cima" do grafo.
TOLERANCIA_INICIO_M = 1.5


class SemCaminho(Exception):
    """Não existe caminho entre origem e destino com os trechos liberados."""


class NoDesconhecido(Exception):
    """O id ou nome informado não corresponde a nenhum nó ativo."""


@dataclass
class Passo:
    no: int
    nome: str
    tipo: str
    lat: float
    lon: float
    distancia_acumulada_m: float
    referencia: str = ""
    instrucao: str = ""          # o que fazer AO CHEGAR neste nó
    angulo_giro: float | None = None   # quanto girar neste nó: + direita, - esquerda
    rumo_saida: float | None = None    # direção do próximo trecho (0 = norte, 90 = leste)


@dataclass
class Rota:
    origem: int
    destino: int
    passos: list[Passo]
    algoritmo: str
    nos_explorados: int
    aviso: str = ""

    @property
    def nos(self) -> list[int]:
        return [p.no for p in self.passos]

    @property
    def distancia_m(self) -> float:
        return self.passos[-1].distancia_acumulada_m if self.passos else 0.0

    def resumo(self) -> str:
        linhas = [
            f"Rota {self.origem} → {self.destino}: {self.distancia_m:.1f} m, "
            f"{len(self.passos)} nós ({self.algoritmo}, {self.nos_explorados} nós explorados)"
        ]
        if self.aviso:
            linhas.append(f"AVISO: {self.aviso}")
        linhas.append(f"  {'':1} {'nó':>3}  {'dist.':>9}  {'nome':<40}  {'giro':>6}  {'rumo':>5}  instrução")
        for p in self.passos:
            marca = "◆" if p.tipo == "decisao" else "·"
            giro = f"{p.angulo_giro:+.0f}°" if p.angulo_giro is not None else ""
            rumo_txt = f"{p.rumo_saida:.0f}°" if p.rumo_saida is not None else ""
            linhas.append(
                f"  {marca} {p.no:>3}  {p.distancia_acumulada_m:7.1f} m  {p.nome:<40.40}  "
                f"{giro:>6}  {rumo_txt:>5}  {p.instrucao}"
            )
        linhas.append("  giro: + = direita, - = esquerda · rumo: direção do próximo trecho (0° norte, 90° leste)")
        return "\n".join(linhas)

    def para_geojson(self) -> dict:
        """Rota como GeoJSON (abre em geojson.io para conferir no mapa)."""
        coords = [[p.lon, p.lat] for p in self.passos]
        feats = [{
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": coords},
            "properties": {"origem": self.origem, "destino": self.destino,
                           "distancia_m": round(self.distancia_m, 1), "stroke": "#00c853",
                           "stroke-width": 5},
        }]
        for p in self.passos:
            feats.append({
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [p.lon, p.lat]},
                "properties": {"id": p.no, "nome": p.nome, "tipo": p.tipo,
                               "instrucao": p.instrucao,
                               "angulo_giro": None if p.angulo_giro is None else round(p.angulo_giro, 1),
                               "rumo_saida": None if p.rumo_saida is None else round(p.rumo_saida, 1)},
            })
        return {"type": "FeatureCollection", "features": feats}


@dataclass
class Planejador:
    grafo: nx.Graph
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------ carga
    @classmethod
    def de_arquivo(cls, caminho: str | Path) -> "Planejador":
        with open(caminho, encoding="utf-8") as f:
            return cls.de_dict(json.load(f))

    @classmethod
    def de_dict(cls, dados: dict) -> "Planejador":
        g = nx.Graph()
        for n in dados["nodes"]:
            if n.get("ativo", True) is False:
                continue  # nós desativados (ex.: 43, garagem) ficam fora
            g.add_node(n["id"], **n)
        for e in dados["edges"]:
            a, b = e["a"], e["b"]
            if a not in g or b not in g:
                continue
            na, nb = g.nodes[a], g.nodes[b]
            # recalcula a distância a partir das coordenadas: assim, mover
            # um nó no editor nunca deixa o peso da aresta desatualizado
            dist = haversine(na["lat"], na["lon"], nb["lat"], nb["lon"])
            g.add_edge(a, b, distancia_m=dist, bloqueada=bool(e.get("bloqueada", False)),
                       superficies_permitidas=tuple(e.get("superficies_permitidas", ("sidewalk", "crosswalk", "ramp"))))
        return cls(grafo=g, meta=dados.get("meta", {}))

    # ------------------------------------------------------------ busca de nós
    def resolver(self, ref: int | str) -> int:
        """Aceita id (int ou '28') ou um trecho do nome ('biblioteca')."""
        if isinstance(ref, int) or (isinstance(ref, str) and ref.strip().isdigit()):
            i = int(ref)
            if i in self.grafo:
                return i
            raise NoDesconhecido(f"Nó {i} não existe ou está desativado")
        termo = _normalizar(str(ref))
        achados = [n for n, d in self.grafo.nodes(data=True) if termo in _normalizar(d["nome"])]
        if not achados:
            raise NoDesconhecido(f"Nenhum nó com '{ref}' no nome")
        if len(achados) > 1:
            # prioriza destinos, depois o nome mais curto (mais específico)
            achados.sort(key=lambda n: (self.grafo.nodes[n]["tipo"] != "destino",
                                        len(self.grafo.nodes[n]["nome"])))
            exatos = [n for n in achados if _normalizar(self.grafo.nodes[n]["nome"]) == termo]
            if exatos:
                return exatos[0]
        return achados[0]

    def no_mais_proximo(self, lat: float, lon: float) -> tuple[int, float]:
        """Nó ativo mais próximo de uma coordenada GPS e a distância até ele."""
        melhor = min(self.grafo.nodes,
                     key=lambda n: haversine(lat, lon, self.grafo.nodes[n]["lat"],
                                             self.grafo.nodes[n]["lon"]))
        d = self.grafo.nodes[melhor]
        return melhor, haversine(lat, lon, d["lat"], d["lon"])

    # ------------------------------------------------------------ rotas
    def rota(self, origem: int | str, destino: int | str, algoritmo: str = "astar") -> Rota:
        o, d = self.resolver(origem), self.resolver(destino)
        return self._rota_ids(o, d, algoritmo)

    def rota_de_gps(self, lat: float, lon: float, destino: int | str,
                    algoritmo: str = "astar") -> Rota:
        """Começa no nó mais próximo da posição atual do robô."""
        o, dist = self.no_mais_proximo(lat, lon)
        r = self._rota_ids(o, self.resolver(destino), algoritmo)
        if dist > TOLERANCIA_INICIO_M:
            r.aviso = (f"O robô está a {dist:.0f} m do nó mais próximo ({o}); "
                       f"leve-o até a calçada antes de iniciar.")
        return r

    def _rota_ids(self, o: int, d: int, algoritmo: str) -> Rota:
        livre = self._subgrafo_livre()
        alvo = self.grafo.nodes[d]
        explorados: set[int] = set()

        def peso(u, v, attrs):
            explorados.add(u)
            return attrs["distancia_m"]

        def heuristica(u, _v):
            n = self.grafo.nodes[u]
            return haversine(n["lat"], n["lon"], alvo["lat"], alvo["lon"])

        try:
            if algoritmo == "astar":
                caminho = nx.astar_path(livre, o, d, heuristic=heuristica, weight=peso)
            elif algoritmo == "dijkstra":
                caminho = nx.dijkstra_path(livre, o, d, weight=peso)
            else:
                raise ValueError("algoritmo deve ser 'astar' ou 'dijkstra'")
        except nx.NetworkXNoPath:
            raise SemCaminho(f"Não há caminho entre {o} e {d} com os trechos liberados") from None
        except nx.NodeNotFound as e:
            raise SemCaminho(str(e)) from None

        return Rota(origem=o, destino=d, passos=self._montar_passos(caminho),
                    algoritmo="A*" if algoritmo == "astar" else "Dijkstra",
                    nos_explorados=len(explorados) or 1)

    def _montar_passos(self, caminho: list[int]) -> list[Passo]:
        g = self.grafo
        passos, acumulado = [], 0.0
        for i, n in enumerate(caminho):
            d = g.nodes[n]
            if i > 0:
                acumulado += g.edges[caminho[i - 1], n]["distancia_m"]
            p = Passo(no=n, nome=d["nome"], tipo=d.get("tipo", ""), lat=d["lat"], lon=d["lon"],
                      distancia_acumulada_m=acumulado, referencia=d.get("referencia", ""))
            if i < len(caminho) - 1:
                c = g.nodes[caminho[i + 1]]
                p.rumo_saida = rumo(d["lat"], d["lon"], c["lat"], c["lon"])
            if len(caminho) == 1:
                p.instrucao = "já está no destino"
            elif i == 0:
                p.instrucao = f"início, siga no rumo {p.rumo_saida:.0f}°"
            elif i == len(caminho) - 1:
                p.instrucao = "chegou ao destino"
            else:
                a = g.nodes[caminho[i - 1]]
                r_in = rumo(a["lat"], a["lon"], d["lat"], d["lon"])
                p.angulo_giro = diferenca_angular(r_in, p.rumo_saida)
                p.instrucao = manobra(p.angulo_giro)
            passos.append(p)
        return passos

    # ------------------------------------------------------------ bloqueios
    def bloquear(self, a: int, b: int) -> None:
        """Marca o trecho a–b como bloqueado (ex.: obra detectada pela câmera)."""
        if not self.grafo.has_edge(a, b):
            raise KeyError(f"Não existe trecho {a}–{b}")
        self.grafo.edges[a, b]["bloqueada"] = True

    def liberar(self, a: int, b: int) -> None:
        self.grafo.edges[a, b]["bloqueada"] = False

    def replanejar(self, atual: int | str, destino: int | str, bloqueio: tuple[int, int] | None = None) -> Rota:
        """Bloqueia o trecho informado (se houver) e calcula nova rota a partir do nó atual."""
        if bloqueio:
            self.bloquear(*bloqueio)
        return self.rota(atual, destino)

    def _subgrafo_livre(self) -> nx.Graph:
        return nx.subgraph_view(self.grafo,
                                filter_edge=lambda u, v: not self.grafo.edges[u, v]["bloqueada"])


def _normalizar(s: str) -> str:
    import unicodedata
    return unicodedata.normalize("NFD", s.lower()).encode("ascii", "ignore").decode().strip()
