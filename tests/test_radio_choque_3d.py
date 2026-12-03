"""Tests de src/radio_choque_3d.py con una malla 3D sintética (sin Castro)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import radio_choque_3d as rc3  # noqa: E402

R0 = 0.15123


def celdas_sinteticas(n=64, semiancho=0.25, deformacion=0.0):
    """Cubo centrado en la explosión con un escalón 6 → 1 en s = R0·(1 + deformacion·(x/s)²)."""
    dx = 2 * semiancho / n
    centros = -semiancho + (np.arange(n) + 0.5) * dx
    x, y, z = (a.ravel() for a in np.meshgrid(centros, centros, centros, indexing="ij"))
    s = np.sqrt(x**2 + y**2 + z**2)
    radio_local = R0 * (1 + deformacion * (x / s) ** 2)
    densidad = 1 + 2.5 * (1 - np.tanh((s - radio_local) / (2 * dx)))
    lado = np.full_like(x, dx)
    return {"x": x, "y": y, "z": z, "dx": lado, "dy": lado, "dz": lado, "s": s,
            "densidad": densidad}, dx


def test_cortes():
    celdas, dx = celdas_sinteticas(n=16)
    eje = rc3.corte(celdas, "eje")
    diagonal = rc3.corte(celdas, "diagonal")
    assert len(eje) == 8 and len(diagonal) == 8  # la mitad positiva de 16 celdas
    assert np.allclose(celdas["y"][eje], dx / 2) and np.all(celdas["x"][eje] > 0)
    assert np.allclose(celdas["x"][diagonal], celdas["z"][diagonal])
    assert np.all(np.diff(celdas["s"][diagonal]) > 0)


def test_escalon_esferico_mismo_radio_en_las_dos_direcciones():
    celdas, dx = celdas_sinteticas()
    radios = rc3.radios_por_direccion(celdas, densidad_ambiente=1.0)
    assert radios["eje"] == pytest.approx(R0, abs=0.05 * dx)
    assert radios["diagonal"] == pytest.approx(R0, abs=0.05 * dx)


def test_escalon_deformado_se_detecta():
    # 6 % más lejos a lo largo de x; en la diagonal (x/s)² = 1/3 → 2 %
    celdas, dx = celdas_sinteticas(deformacion=0.06)
    radios = rc3.radios_por_direccion(celdas, densidad_ambiente=1.0)
    assert radios["eje"] == pytest.approx(1.06 * R0, abs=0.05 * dx)
    assert radios["diagonal"] == pytest.approx(1.02 * R0, abs=0.05 * dx)
