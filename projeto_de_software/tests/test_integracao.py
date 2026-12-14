import unittest
from pathlib import Path

import numpy as np

from coordenador import Coordenador, Posicao, distancia_segmento_m
from hermes_nav import Planejador
from hermes_nav.planejador import TOLERANCIA_INICIO_M
from hermes_visao import Superficies, alvo_central

ROOT = Path(__file__).resolve().parents[1]


def frame(label=1, timestamp=0.):
    labels = np.zeros((80, 120), dtype=np.uint8)
    labels[30:, 20:100] = label
    return Superficies(labels, timestamp)


class IntegracaoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.planner = Planejador.de_arquivo(ROOT / "dados" / "hermes_grafo.json")

    def test_grafo_e_tolerancia_atualizados(self):
        self.assertEqual(self.planner.grafo.number_of_nodes(), 40)
        self.assertEqual(self.planner.grafo.number_of_edges(), 41)
        self.assertEqual(TOLERANCIA_INICIO_M, 1.5)
        n = self.planner.grafo.nodes[1]
        self.assertTrue(self.planner.rota_de_gps(n["lat"] + .00002, n["lon"], 28).aviso)

    def test_astar_e_dijkstra_mantem_rota_valida(self):
        astar = self.planner.rota(1, 28, "astar")
        dijkstra = self.planner.rota(1, 28, "dijkstra")
        self.assertEqual((astar.origem, astar.destino), (1, 28))
        self.assertAlmostEqual(astar.distancia_m, dijkstra.distancia_m)

    def test_centralizacao_e_via_proibida(self):
        self.assertAlmostEqual(alvo_central(frame()), .5, delta=.1)
        self.assertIsNone(alvo_central(frame(2)))
        self.assertIsNotNone(alvo_central(frame(3)))

    def test_corredor_permite_erro_medido_mas_nao_uma_via(self):
        route = self.planner.rota(1, 28)
        c = Coordenador(self.planner, route)
        start = route.passos[0]
        near = Posicao(start.lat, start.lon, 2.0, 0.)
        d = c.atualizar(near, frame())
        self.assertEqual(d.acao, "GUIAR")
        self.assertEqual(d.aresta, (route.nos[0], route.nos[1]))
        self.assertEqual(c.atualizar(near, frame(2)).acao, "PARAR")
        self.assertEqual(c.atualizar(near, frame(timestamp=3.)).acao, "PARAR")
        self.assertEqual(c.atualizar(Posicao(start.lat, start.lon, 9., 0.), frame()).acao, "PARAR")

    def test_nos_muito_proximos_pedem_confirmacao(self):
        c = Coordenador(self.planner, self.planner.rota(23, 1))
        end = c.rota.passos[1]
        pos = Posicao(end.lat, end.lon, .5, 0.)
        self.assertEqual(c.atualizar(pos, frame()).acao, "GUIAR")
        self.assertEqual(c.atualizar(pos, frame()).acao, "CONFIRMAR_NO")
        self.assertEqual(c.indice, 0)
        c.confirmar_no(1)
        self.assertEqual(c.atualizar(pos, frame()).acao, "CONCLUIDO")

    def test_bloqueio_persistente_replaneja(self):
        data = {"nodes": [
            {"id": 1, "nome": "A", "lat": 0., "lon": 0., "tipo": "destino"},
            {"id": 2, "nome": "B", "lat": 0., "lon": .00001, "tipo": "decisao"},
            {"id": 3, "nome": "C", "lat": .00002, "lon": .00001, "tipo": "destino"},
            {"id": 4, "nome": "D", "lat": .00002, "lon": 0., "tipo": "decisao"}],
            "edges": [{"a": 1, "b": 2}, {"a": 2, "b": 3}, {"a": 1, "b": 4}, {"a": 4, "b": 3}]}
        p = Planejador.de_dict(data)
        c = Coordenador(p, p.rota(1, 3))
        first = c.rota.passos[0]
        pos = Posicao(first.lat, first.lon, .5, 0.)
        blocked = (c.rota.nos[0], c.rota.nos[1])
        self.assertEqual(c.atualizar(pos, frame(), True).acao, "PARAR")
        self.assertEqual(c.atualizar(pos, frame(), True).acao, "PARAR")
        self.assertEqual(c.atualizar(pos, frame(), True).acao, "REPLANEJAR")
        self.assertTrue(p.grafo.edges[blocked]["bloqueada"])
        self.assertNotEqual(c.rota.nos[1], blocked[1])


if __name__ == "__main__":
    unittest.main()
