"""Tests de src/corte_densidad_3d.py con arrays sintéticos (sin Castro)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import corte_densidad_3d as cd  # noqa: E402


def test_capa_central_par_promedia_las_dos_capas_del_medio():
    # El valor de cada celda es su índice k en z: con 4 capas, el plano central
    # está entre k = 1 y k = 2, y la media es 1.5
    cubo = np.broadcast_to(np.arange(4.0), (3, 3, 4))
    np.testing.assert_allclose(cd.capa_central(cubo), np.full((3, 3), 1.5))


def test_capa_central_impar_toma_la_del_medio():
    cubo = np.broadcast_to(np.arange(5.0), (2, 2, 5))
    np.testing.assert_allclose(cd.capa_central(cubo), np.full((2, 2), 2.0))


def test_capa_central_conserva_x_e_y():
    cubo = np.random.default_rng(0).random((3, 5, 2))
    corte = cd.capa_central(cubo)
    assert corte.shape == (3, 5)
    np.testing.assert_allclose(corte, 0.5 * (cubo[:, :, 0] + cubo[:, :, 1]))
