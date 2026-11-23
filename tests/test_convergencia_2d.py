"""Tests de src/convergencia_2d.py."""

import sys
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

import convergencia_2d as c2  # noqa: E402


def test_l1_relativo_volumen_error_proporcional():
    # Si Castro = exacta · (1 + 0.03) en todas partes, el L1 relativo vale 0.03
    s = np.linspace(0.01, 1.0, 100)
    volumen = s**2
    exacta = 1 + s
    assert c2.l1_relativo_volumen(exacta * 1.03, exacta, volumen, s, r_choque=0.4) == pytest.approx(0.03)


def test_l1_relativo_volumen_ignora_celdas_fuera_de_la_esfera():
    s = np.array([0.1, 0.2, 0.6, 0.9])
    volumen = np.ones(4)
    exacta = np.ones(4)
    castro = np.array([1.1, 1.1, 50.0, 50.0])  # error enorme solo fuera de s <= 1.25 · 0.4
    assert c2.l1_relativo_volumen(castro, exacta, volumen, s, r_choque=0.4) == pytest.approx(0.1)


def test_l1_relativo_volumen_no_depende_del_trozo_de_esfera():
    # Multiplicar todos los volúmenes por un factor (media esfera, octante...) no cambia nada
    s = np.linspace(0.01, 0.5, 50)
    exacta = np.exp(-s)
    castro = exacta + 0.01 * np.sin(20 * s)
    volumen = 4 * np.pi * s**2
    assert (c2.l1_relativo_volumen(castro, exacta, volumen, s, 0.3)
            == pytest.approx(c2.l1_relativo_volumen(castro, exacta, volumen / 8, s, 0.3)))


def test_promedio_celda_rz_de_s_cuadrado():
    # <r² + z²> con peso r en [ri, rd] × [zi, zd], calculado a mano:
    #   ∫ r³ dr / ∫ r dr = (rd⁴ - ri⁴) / (2 (rd² - ri²)),   <z²> = (zd³ - zi³) / (3 dz)
    r = np.array([0.01, 0.2, 0.37])
    z = np.array([0.3, 0.05, 0.11])
    dr = dz = np.full(3, 0.02)
    ri, rd, zi, zd = r - dr / 2, r + dr / 2, z - dz / 2, z + dz / 2
    esperado = (rd**4 - ri**4) / (2 * (rd**2 - ri**2)) + (zd**3 - zi**3) / (3 * dz)
    promedio = c2.promedio_celda_rz(lambda s: s**2, r, z, dr, dz, n_sub=8)
    assert np.allclose(promedio, esperado, rtol=1e-3)


def test_energia_explosion_2d_es_el_doble_de_media_esfera():
    p_ambient, gamma, volumen = 1e-5, 1.4, np.pi * 0.25 * 0.5
    ambiente = p_ambient / (gamma - 1) * volumen
    assert c2.energia_explosion_2d(0.5 + ambiente, p_ambient, gamma, volumen) == pytest.approx(1.0)
