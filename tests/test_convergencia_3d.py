"""Tests de src/convergencia_3d.py (sin Castro)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import convergencia_3d as c3  # noqa: E402


def test_subpuntos_cubren_el_cubo_por_igual():
    a, b, c = c3.desplazamientos_subpuntos(4)
    assert len(a) == 64
    assert np.allclose([a.mean(), b.mean(), c.mean()], 0.0)
    assert a.min() == pytest.approx(-0.375) and a.max() == pytest.approx(0.375)


def test_promedio_celda_3d_de_s_cuadrado():
    # <x² + y² + z²> en un cubo de lado h centrado en (x0, y0, z0) = x0² + y0² + z0² + 3·h²/12
    x = np.array([0.01, 0.1, -0.07])
    y = np.array([0.02, -0.05, 0.12])
    z = np.array([0.0, 0.03, 0.2])
    lado = np.full(3, 0.02)
    esperado = x**2 + y**2 + z**2 + 3 * lado**2 / 12
    # Con el punto medio y n subpuntos por lado, el error de h²/12 es h²/(12 n²) por eje
    promedio = c3.promedio_celda_3d(lambda s: s**2, x, y, z, lado, n_sub=8)
    assert np.allclose(promedio, esperado, atol=3 * lado[0] ** 2 / (12 * 64) * 1.01)


def test_exacta_promediada_3d_lejos_del_choque_es_el_ambiente():
    # Celdas muy por delante del choque: densidad 1 y velocidad 0
    celdas = {"x": np.array([0.22, 0.0]), "y": np.array([0.0, 0.23]), "z": np.array([0.0, 0.0]),
              "dx": np.full(2, 1 / 128)}
    celdas["s"] = np.sqrt(celdas["x"] ** 2 + celdas["y"] ** 2 + celdas["z"] ** 2)
    exacta = c3.exacta_promediada_3d(celdas, 0.01, 1.0, r_max=0.3)
    assert np.allclose(exacta["densidad"], 1.0)
    assert np.allclose(exacta["velocidad"], 0.0)


@pytest.mark.parametrize("pendiente", [0.5, 1.0])
def test_triangulo_de_pendiente_tiene_la_pendiente_en_log_log(pendiente):
    x, y = c3.vertices_triangulo_pendiente(2e-3, 0.1, 1.5, pendiente)
    # cateto horizontal (mismo y), cateto vertical (mismo x)
    assert y[0] == y[1] and x[1] == x[2]
    assert x[1] == pytest.approx(3e-3)
    # hipotenusa: pendiente en log-log
    assert np.log(y[2] / y[0]) / np.log(x[2] / x[0]) == pytest.approx(pendiente)


def test_triangulos_de_la_figura_en_la_zona_fina():
    for _, x0 in c3.TRIANGULOS_PENDIENTE:
        assert x0 * c3.FACTOR_TRIANGULO <= c3.DX_ZONA_FINA
