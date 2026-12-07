"""Tests de src/espacio_tiempo_1d.py (sin Castro)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import espacio_tiempo_1d as et  # noqa: E402


def test_bordes_desde_centros_son_puntos_medios():
    bordes = et.bordes_desde_centros([0.0, 0.001, 0.002, 0.004])
    np.testing.assert_allclose(bordes, [0.0, 0.0005, 0.0015, 0.003, 0.004])


def test_bordes_no_salen_del_rango_de_tiempos():
    tiempos = np.linspace(0, 0.01, 101)
    bordes = et.bordes_desde_centros(tiempos)
    assert len(bordes) == len(tiempos) + 1
    assert bordes[0] == 0.0 and bordes[-1] == 0.01
    assert np.all(np.diff(bordes) > 0)
