"""Funções geográficas usadas pelo planejador."""
import math

RAIO_TERRA_M = 6_371_000


def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Distância em metros entre duas coordenadas (lat/lon em graus)."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * RAIO_TERRA_M * math.asin(math.sqrt(h))


def rumo(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Direção de 1 para 2 em graus, 0 = norte, 90 = leste (sentido horário)."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    x = math.sin(dl) * math.cos(p2)
    y = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(x, y)) + 360) % 360


def diferenca_angular(rumo_entrada: float, rumo_saida: float) -> float:
    """Quanto o robô precisa girar, de -180 a 180. Positivo = direita."""
    return (rumo_saida - rumo_entrada + 180) % 360 - 180


def manobra(angulo: float) -> str:
    """Traduz o ângulo de giro em uma instrução simples."""
    a = abs(angulo)
    if a < 20:
        return "siga em frente"
    lado = "direita" if angulo > 0 else "esquerda"
    if a < 60:
        return f"leve à {lado}"
    if a < 135:
        return f"vire à {lado}"
    return "retorne"
