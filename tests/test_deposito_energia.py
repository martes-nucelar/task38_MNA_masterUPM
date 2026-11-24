"""Tests de src/deposito_energia.py (sin Castro)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import deposito_energia as de  # noqa: E402
import ejecutar_casos as ec  # noqa: E402
from sedov_exacta import radio_choque  # noqa: E402

T = np.linspace(0.001, 0.01, 10)  # tiempos de los plotfiles


def test_casos_y_comandos():
    casos = de.casos_deposito()
    assert len(casos) == 12
    nombres = {c["caso"] for c in casos}
    assert "1d_sph_n256_L0" in nombres                # r_init = 0.01: el run ya hecho
    assert "2d_rz_n64_L0_rinit_celda" in nombres
    assert "1d_sph_n1024_L0_rinit_0p03" in nombres
    celda_1d = next(c for c in casos if c["caso"] == "1d_sph_n1024_L0_rinit_celda")
    assert celda_1d["r_init"] == 1 / 1024
    comando = ec.construir_comando(64, 0, 2, cambios=["problem.r_init=0.0078125"])
    assert [c for c in comando if c.startswith("problem.r_init=")] == ["problem.r_init=0.0078125"]
    assert "castro.riemann_solver=0" in comando        # mismas opciones numéricas


def test_r_deposito():
    # Si E_real = 0.824 con r_init = 0.01, la zona con energía tiene radio 0.009375 (1D n32)
    assert de.r_deposito(0.9375**3, 0.01) == pytest.approx(0.009375)


def test_t0_predicho_cumple_R_de_t0_igual_a_r_dep():
    # Por definición, la explosión puntual llega a r_dep en t0
    for energia in (0.8, 1.0, 1.05):
        t0 = de.t0_predicho(0.03, energia)
        assert float(radio_choque(t0, energia, 1.0, 1.4, "esferica")) == pytest.approx(0.03)
    assert de.xi0() == pytest.approx(1.0328, abs=1e-4)


def test_modelo_con_t0_cero_es_la_exacta():
    assert np.allclose(de.radio_modelo(T, 0.0, 1.0), radio_choque(T, 1.0, 1.0, 1.4, "esferica"))


def datos_sinteticos(t0, delta, ruido=2e-4, semilla=1):
    rng = np.random.default_rng(semilla)
    return de.radio_modelo(T, t0, 1.0, delta) + ruido * rng.standard_normal(len(T))


def test_ajuste_recupera_t0():
    resultado = de.ajustar_t0(T, datos_sinteticos(t0=1.4e-4, delta=0.002), 1.0)
    assert resultado["estable"]
    assert resultado["t0_2"] == pytest.approx(1.4e-4, rel=0.15)
    assert resultado["delta_2"] == pytest.approx(0.002, abs=5e-4)


def test_ajuste_no_estable_si_solo_hay_adelanto_constante():
    # t0 = 0 y un adelanto constante (como el del esquema numérico): el modelo
    # de un solo parámetro se inventa un t0 > 0, pero el criterio (modelo t0 + delta) lo descarta.
    resultado = de.ajustar_t0(T, datos_sinteticos(t0=0.0, delta=0.006), 1.0)
    assert resultado["t0_1"] > 1e-4
    assert not resultado["estable"]


def test_ajuste_no_estable_si_t0_es_demasiado_pequeno():
    # t0 = 9e-6 (r_init = 0.01): por debajo de lo que se puede medir con este ruido
    resultado = de.ajustar_t0(T, datos_sinteticos(t0=9e-6, delta=0.006), 1.0)
    assert not resultado["estable"]
