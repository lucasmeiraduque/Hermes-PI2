"""Entrada de GPS NMEA por porta serial.

O modulo nao depende de um fabricante especifico. Ele aceita GGA (preferido,
pois traz HDOP) e RMC, mantendo o ultimo fix valido recebido.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class GPSFix:
    lat: float
    lon: float
    precisao_m: float
    timestamp_s: float
    qualidade: int = 1
    satelites: int = 0
    origem: str = "NMEA"


def _coordenada(valor: str, hemisferio: str, graus: int) -> float | None:
    try:
        if not valor or hemisferio not in ("N", "S", "E", "W"):
            return None
        numero = float(valor)
        resultado = int(numero // 100) if graus == 2 else int(numero // 100)
        minutos = numero - resultado * 100
        saida = resultado + minutos / 60.0
        return -saida if hemisferio in ("S", "W") else saida
    except (TypeError, ValueError):
        return None


def _checksum_ok(line: str) -> bool:
    if "*" not in line:
        return True
    body, supplied = line[1:].split("*", 1) if line.startswith("$") else line.split("*", 1)
    try:
        expected = int(supplied[:2], 16)
    except ValueError:
        return False
    value = 0
    for char in body:
        value ^= ord(char)
    return value == expected


def parse_nmea(line: str, received_at: float | None = None,
               default_precision_m: float = 7.0, hdop_to_m: float = 5.0) -> GPSFix | None:
    """Converte uma linha NMEA GGA/RMC em um fix; retorna None se invalida."""
    line = line.strip()
    if not line or not _checksum_ok(line):
        return None
    if line.startswith("$"):
        line = line[1:]
    body = line.split("*", 1)[0]
    fields = body.split(",")
    kind = fields[0][-3:].upper() if fields else ""
    try:
        if kind == "GGA":
            if len(fields) < 9 or int(fields[6] or 0) <= 0:
                return None
            lat = _coordenada(fields[2], fields[3], 2)
            lon = _coordenada(fields[4], fields[5], 3)
            if lat is None or lon is None:
                return None
            hdop = float(fields[8]) if fields[8] else default_precision_m / hdop_to_m
            precision = max(.5, hdop * hdop_to_m) if math.isfinite(hdop) else default_precision_m
            return GPSFix(lat, lon, precision, received_at if received_at is not None else time.monotonic(),
                          int(fields[6]), int(fields[7] or 0), "GGA")
        if kind == "RMC":
            if len(fields) < 7 or fields[2].upper() != "A":
                return None
            lat = _coordenada(fields[3], fields[4], 2)
            lon = _coordenada(fields[5], fields[6], 3)
            if lat is None or lon is None:
                return None
            return GPSFix(lat, lon, default_precision_m,
                          received_at if received_at is not None else time.monotonic(), 1, 0, "RMC")
    except (TypeError, ValueError, IndexError):
        return None
    return None


class SerialGPS:
    """Leitor nao bloqueante para receptores GPS que expõem NMEA na serial."""

    def __init__(self, port: str, baudrate: int = 9600, timeout_s: float = .02):
        try:
            import serial
        except ImportError as exc:
            raise RuntimeError("GPS serial requer pyserial; instale requirements.txt") from exc
        self.port = port
        self._serial = serial.Serial(port, baudrate=baudrate, timeout=timeout_s)
        self._latest: GPSFix | None = None

    @property
    def latest(self) -> GPSFix | None:
        return self._latest

    def poll(self, max_lines: int = 50) -> GPSFix | None:
        """Drena linhas disponiveis e retorna o ultimo fix valido."""
        for _ in range(max_lines):
            if getattr(self._serial, "in_waiting", 0) <= 0:
                break
            raw = self._serial.readline()
            if not raw:
                break
            try:
                line = raw.decode("ascii", errors="ignore")
            except AttributeError:
                line = str(raw)
            fix = parse_nmea(line, time.monotonic())
            if fix is not None:
                self._latest = fix
        return self._latest

    def close(self) -> None:
        self._serial.close()

    def __enter__(self) -> "SerialGPS":
        return self

    def __exit__(self, *_args) -> None:
        self.close()
