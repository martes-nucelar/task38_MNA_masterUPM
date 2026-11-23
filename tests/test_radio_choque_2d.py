"""Tests de src/radio_choque_2d.py con una malla RZ sintética (sin Castro)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import radio_choque_2d as rc2  # noqa: E402

R0 = 0.30123  # radio del escalón esférico sintético


def celdas_sinteticas(n=128, lado=0.5, deformacion=0.0):
    """Malla RZ uniforme con un escalón de densidad 6 → 1 en s = R0·(1 + deformacion·cos²θ)."""
    dx = lado / n
    centros = (np.arange(n) + 0.5) * dx
    r, z = np.meshgrid(centros, centros, indexing="ij")
    r, z = r.ravel(), z.ravel()
    s = np.sqrt(r**2 + z**2)
    radio_local = R0 * (1 + deformacion * (z / s) ** 2)  # cos θ = z/s (θ medido desde el eje)
    densidad = 1 + 2.5 * (1 - np.tanh((s - radio_local) / (2 * dx)))
    return {"r": r, "z": z, "dr": np.full_like(r, dx), "dz": np.full_like(r, dx),
            "s": s, "densidad": densidad}, dx


def test_cortes_tienen_las_celdas_correctas():
    celdas, dx = celdas_sinteticas(n=32)
    for direccion in rc2.DIRECCIONES:
        assert len(rc2.corte(celdas, direccion)) == 32
    eje = rc2.corte(celdas, "eje")
    assert np.allclose(celdas["r"][eje], dx / 2)
    assert np.all(np.diff(celdas["s"][eje]) > 0)  # ordenadas hacia fuera
    diagonal = rc2.corte(celdas, "diagonal")
    assert np.allclose(celdas["r"][diagonal], celdas["z"][diagonal])


def test_escalon_esferico_da_el_mismo_radio_en_las_tres_direcciones():
    celdas, dx = celdas_sinteticas()
    radios = rc2.radios_por_direccion(celdas, densidad_ambiente=1.0)
    for direccion in rc2.DIRECCIONES:
        # El eje y el ecuador están a dx/2 del corte ideal: s = sqrt(R² + (dx/2)²) ≈ R
        assert radios[direccion] == pytest.approx(R0, abs=0.05 * dx)


def test_escalon_deformado_se_detecta():
    # Choque un 4 % más lejos en el eje (θ = 0) que en el ecuador
    celdas, dx = celdas_sinteticas(deformacion=0.04)
    radios = rc2.radios_por_direccion(celdas, densidad_ambiente=1.0)
    assert radios["eje"] == pytest.approx(1.04 * R0, abs=0.05 * dx)
    assert radios["ecuador"] == pytest.approx(R0, abs=0.05 * dx)
    assert radios["diagonal"] == pytest.approx(1.02 * R0, abs=0.05 * dx)
