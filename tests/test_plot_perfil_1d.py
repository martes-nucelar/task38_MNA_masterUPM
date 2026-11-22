"""Tests de src/plot_perfil_1d.py."""

import sys
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

import plot_perfil_1d as pp  # noqa: E402

PLOTFILE = RAIZ / "runs" / "prueba_1d_sph" / "sedov_1d_sph_plt00130"


def test_radio_del_choque_perfil_sintetico():
    # Perfil inventado con el máximo en r = 0.3 (valor 5)
    radio = np.array([0.1, 0.2, 0.3, 0.4])
    densidad = np.array([0.5, 2.0, 5.0, 1.0])
    r_choque, densidad_max = pp.radio_del_choque(radio, densidad)
    assert r_choque == 0.3
    assert densidad_max == 5.0


# Los plotfiles no están en Git: si no existe, el test se salta
@pytest.mark.skipif(not PLOTFILE.exists(), reason="plotfile de prueba no disponible")
def test_plotfile_real():
    ds = pp.abrir_plotfile(PLOTFILE)
    perfiles = pp.extraer_perfiles(ds)

    # Tiempo final de la prueba
    assert pp.tiempo_simulacion(ds) == pytest.approx(0.01)

    # Radios estrictamente crecientes: no hay celdas repetidas
    assert np.all(np.diff(perfiles["radio"]) > 0)

    # Las celdas cubren el dominio [0, 1] exactamente una vez
    assert perfiles["anchura"].sum() == pytest.approx(1.0)

    # Entre 32 (solo nivel 0) y 256 (todo al nivel 3) celdas
    assert 32 <= len(perfiles["radio"]) <= 256

    assert np.all(perfiles["densidad"] > 0)

    r_choque, _ = pp.radio_del_choque(perfiles["radio"], perfiles["densidad"])
    assert 0 < r_choque < 1
