"""Tests de src/sedov_exacta.py (gamma = 1.4, E = 1, rho0 = 1, esférica)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import sedov_exacta as se  # noqa: E402

GAMMA = 1.4
E = 1.0
RHO0 = 1.0
GEOMETRIA = "esferica"
T = 0.01


def test_radio_escala_como_t_elevado_a_dos_quintos():
    t1, t2 = 0.01, 0.04
    r1 = se.radio_choque(t1, E, RHO0, GAMMA, GEOMETRIA)
    r2 = se.radio_choque(t2, E, RHO0, GAMMA, GEOMETRIA)
    assert r2 / r1 == pytest.approx((t2 / t1) ** 0.4, rel=1e-12)


def test_saltos_rankine_hugoniot_detras_del_choque():
    radio = se.radio_choque(T, E, RHO0, GAMMA, GEOMETRIA)
    velocidad_choque = 0.4 * radio / T  # D = dR/dt

    # Un punto justo detrás del choque. Al ser el radio máximo pedido, la
    # malla interna de ExactPack termina justo ahí (sin interpolar a través del salto).
    r = np.array([radio * (1 - 1e-6)])
    sol = se.solucion_exacta(r, T, E, RHO0, GAMMA, GEOMETRIA)

    assert sol["densidad"][0] == pytest.approx(6 * RHO0, rel=1e-3)
    assert sol["velocidad"][0] == pytest.approx(2 * velocidad_choque / (GAMMA + 1), rel=1e-3)
    assert sol["presion"][0] == pytest.approx(
        2 * RHO0 * velocidad_choque**2 / (GAMMA + 1), rel=1e-3)


def test_delante_del_choque_gas_en_reposo():
    radio = se.radio_choque(T, E, RHO0, GAMMA, GEOMETRIA)
    r = np.linspace(1.01 * radio, 2 * radio, 50)
    sol = se.solucion_exacta(r, T, E, RHO0, GAMMA, GEOMETRIA)
    assert np.allclose(sol["densidad"], RHO0)
    assert np.allclose(sol["velocidad"], 0.0)


def test_energia_total_igual_a_E():
    radio = se.radio_choque(T, E, RHO0, GAMMA, GEOMETRIA)
    # Detrás del choque (delante p = 0 y u = 0: no hay energía)
    r = np.linspace(0, radio * (1 - 1e-9), 20001)[1:]
    sol = se.solucion_exacta(r, T, E, RHO0, GAMMA, GEOMETRIA)

    energia_cinetica = 0.5 * sol["densidad"] * sol["velocidad"] ** 2
    energia_interna = sol["presion"] / (GAMMA - 1)
    # Volumen de una capa esférica: dV = 4 pi r^2 dr
    energia_total = np.trapezoid((energia_cinetica + energia_interna) * 4 * np.pi * r**2, r)

    assert energia_total == pytest.approx(E, rel=0.01)


def test_geometria_desconocida_da_error():
    with pytest.raises(ValueError):
        se.radio_choque(T, E, RHO0, GAMMA, "toroidal")
