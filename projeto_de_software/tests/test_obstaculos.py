import unittest
from unittest.mock import Mock

import numpy as np

from hermes_obstaculos import Obstaculo, remover_duplicatas
from hermes_visao import Superficies, VisaoComObstaculos
from rota_preview import _inferir, _sobrepor


class ObstaculosTests(unittest.TestCase):
    def test_superficies_do_joao_nao_sao_modificadas(self):
        labels = np.ones((80, 120), dtype=np.uint8)
        original = labels.copy()
        obs = Obstaculo((20., 30., 50., 70.), .9, 'coco', 'person')
        segmentador = Mock()
        segmentador.predict.return_value = Superficies(labels, 10.)
        detector = Mock()
        detector.predict.return_value = [obs]
        combinado = VisaoComObstaculos(segmentador=segmentador, detector=detector)
        result, target = _inferir(combinado, np.zeros((80, 120, 3), np.uint8), 10.)
        np.testing.assert_array_equal(result.labels, original)
        self.assertEqual(result.obstaculos, (obs,))
        self.assertIsNotNone(target)
        view = _sobrepor(np.zeros((80, 120, 3), np.uint8), result.labels, target, result.obstaculos)
        self.assertTrue(np.any(view[:, :, 2] > 0))
        np.testing.assert_array_equal(result.labels, original)

    def test_deduplicacao_mantem_maior_confianca_e_objeto_distinto(self):
        a = Obstaculo((0, 0, 10, 10), .9, 'coco', 'person')
        b = Obstaculo((0, 0, 10, 10), .7, 'hermes_obstacle', 'Pedestrian')
        c = Obstaculo((20, 20, 30, 30), .6, 'coco', 'car')
        self.assertEqual(remover_duplicatas([b, c, a]), [a, c])


if __name__ == '__main__':
    unittest.main()
