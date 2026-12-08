"""Tests de src/arranque_t0_1d.py (sin Castro)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import arranque_t0_1d as at  # noqa: E402
from deposito_energia import radio_modelo  # noqa: E402


@pytest.mark.parametrize("t0", [1.4e-4, 8.1e-4])
def test_t0_efectivo_recupera_el_t0_de_la_exacta(t0):
    t = np.array([1e-4, 1e-3, 1e-2])
    radio = radio_modelo(t, t0, 0.998)           # R_exacto(t + t0)
    np.testing.assert_allclose(at.t0_efectivo(radio, t, 0.998), t0, rtol=1e-6)


def test_t0_efectivo_es_cero_para_la_explosion_puntual():
    t = np.array([1e-4, 1e-3, 1e-2])
    np.testing.assert_allclose(at.t0_efectivo(radio_modelo(t, 0.0, 1.0), t, 1.0), 0.0,
                               atol=1e-12)


def test_choque_formado_segun_la_densidad_maxima():
    assert not at.choque_formado(np.ones(10))                # t = 0: densidad uniforme
    assert not at.choque_formado(np.array([0.5, 1.0, 1.9, 1.0]))
    assert at.choque_formado(np.array([0.1, 2.0, 1.0]))


def test_casos_arranque():
    casos = at.casos_arranque()
    assert [c["caso"] for c in casos] == ["1d_sph_n1024_L0_rinit_0p03_fino",
                                          "1d_sph_n1024_L0_rinit_0p06_fino"]
    assert casos[1]["cambios"] == ["problem.r_init=0.06", "amr.plot_per=0.0001"]
