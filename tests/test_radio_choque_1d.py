"""Tests de src/radio_choque_1d.py."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import radio_choque_1d as rc  # noqa: E402

R0 = 0.40123  # posición del escalón, a propósito fuera de los centros de celda


def escalon(radio, anchura_escalon):
    """Escalón suavizado de densidad 6 (dentro) a 1 (fuera), centrado en R0."""
    return 1.0 + 2.5 * (1.0 - np.tanh((radio - R0) / anchura_escalon))


@pytest.mark.parametrize("celdas_de_ancho", [2, 4])
def test_localizador_en_escalon_suavizado(celdas_de_ancho):
    dx = 1.0 / 256
    radio = (np.arange(256) + 0.5) * dx
    densidad = escalon(radio, celdas_de_ancho * dx)
    r = rc.radio_choque_umbral(radio, densidad, densidad_ambiente=1.0)
    assert abs(r - R0) < 0.01 * dx


def test_localizador_con_celdas_de_anchura_distinta():
    # [0, 0.3] con celdas de 1/128 y [0.3, 1] con celdas de 1/256 (como en AMR)
    bordes = np.concatenate([np.linspace(0, 0.3, 39), np.linspace(0.3, 1, 180)[1:]])
    radio = 0.5 * (bordes[:-1] + bordes[1:])
    dx_fino = 0.7 / 179
    densidad = escalon(radio, 2 * dx_fino)
    r = rc.radio_choque_umbral(radio, densidad, densidad_ambiente=1.0)
    assert abs(r - R0) < 0.01 * dx_fino


def test_localizador_elige_el_cruce_mas_exterior():
    # Un pico interior en 0.2 que también cruza el umbral, y el escalón en R0
    dx = 1.0 / 256
    radio = (np.arange(256) + 0.5) * dx
    densidad = escalon(radio, 2 * dx) + 5.0 * np.exp(-((radio - 0.2) / 0.01) ** 2)
    densidad[radio < 0.15] = 0.5  # parte central casi vacía, como en Sedov
    r = rc.radio_choque_umbral(radio, densidad, densidad_ambiente=1.0)
    assert r > 0.3


def test_ajuste_potencia():
    t = np.linspace(0.002, 0.01, 9)
    exponente, error, coeficiente = rc.ajuste_potencia(t, 1.03 * t**0.4)
    assert exponente == pytest.approx(0.4)
    assert coeficiente == pytest.approx(1.03)
    assert error < 1e-6  # datos perfectos: solo queda el redondeo (~1e-9)
