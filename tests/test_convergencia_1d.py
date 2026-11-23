"""Tests de src/convergencia_1d.py."""

import sys
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

import convergencia_1d as cv  # noqa: E402

RUNS = RAIZ / "runs"


@pytest.mark.parametrize("p", [1.0, 1.7])
def test_orden_observado_serie_sintetica(p):
    dx = 1.0 / np.array([32, 64, 128, 256, 512, 1024])
    l1 = 3.5 * dx**p  # L1 = C dx^p
    assert np.allclose(cv.orden_observado(dx, l1), p)


def test_energia_explosion_resta_el_ambiente():
    p_ambient, gamma, volumen = 1e-5, 1.4, 4 / 3 * np.pi
    energia_ambiente = p_ambient / (gamma - 1) * volumen
    assert cv.energia_explosion(1.0 + energia_ambiente, p_ambient, gamma, volumen) == pytest.approx(1.0)


def test_l1_relativo():
    dr = np.array([0.1, 0.2, 0.3, 0.4])
    q = np.array([1.0, -2.0, 3.0, 0.5])
    assert cv.l1_relativo(2 * q, q, dr) == pytest.approx(1.0)


def test_fraccion_l1_cerca_del_choque():
    # 10 celdas de anchura 0.1; error 1 en todas y 3 extra en la celda del choque (r = 0.55)
    radio = np.arange(10) * 0.1 + 0.05
    anchura = np.full(10, 0.1)
    exacta = np.zeros(10)
    castro = np.ones(10)
    castro[5] = 4.0
    # Banda |r - 0.55| < 0.055: solo la celda 5. Aporta 0.4 de un total de 1.3
    fraccion = cv.fraccion_l1_cerca_del_choque(radio, castro, exacta, anchura, 0.55)
    assert fraccion == pytest.approx(0.4 / 1.3)


def test_leer_parametro_inputs(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.write_text("# comentario\nproblem.p_ambient = 1.e-5   # presión\n"
                      "eos.eos_gamma = 1.4\nproblem.p_ambient_otro = 7\n")
    assert cv.leer_parametro_inputs(inputs, "problem.p_ambient") == 1e-5
    assert cv.leer_parametro_inputs(inputs, "eos.eos_gamma") == 1.4
    with pytest.raises(KeyError):
        cv.leer_parametro_inputs(inputs, "problem.no_existe")


def test_energias_grid_diag(tmp_path):
    fichero = tmp_path / "grid_diag.out"
    fichero.write_text(
        "#   COLUMN 1     2       3       4\n"
        "#   TIMESTEP     TIME     KIN. ENERGY     GAS ENERGY\n"
        "   0   0.0   0.0   1.25\n"
        "   1   0.1   0.3   1.25\n"
        "   2   0.2   0.4   1.26\n")
    assert cv.energias_grid_diag(fichero) == (1.25, 1.26)


def energia_depositada_a_mano(dx, r_init=0.01, nsub=10, energia=1.0):
    """Energía que Castro deposita según problem_initialize_state_data.H:50-74.

    Subceldas de anchura ds = dx/nsub con centros en (k + 1/2)·ds; reciben
    energía las que tienen el centro en r <= r_init. La esfera rellena tiene
    radio m·ds, con m el número de esas subceldas.
    """
    ds = dx / nsub
    m = int(np.floor(r_init / ds - 0.5)) + 1
    return energia * (m * ds / r_init) ** 3


@pytest.mark.skipif(not (RUNS / "1d_sph_n1024_L0").exists(), reason="faltan los runs 1D")
@pytest.mark.parametrize("nombre, dx_inicial", [
    ("1d_sph_n32_L0", 1 / 32), ("1d_sph_n128_L0", 1 / 128), ("1d_sph_n1024_L0", 1 / 1024),
    ("1d_sph_n32_L3", 1 / 256),
])
def test_energia_real_de_los_runs(nombre, dx_inicial):
    carpeta = RUNS / nombre
    e_inicial, e_final = cv.energias_grid_diag(carpeta / "grid_diag.out")
    p_ambient = cv.leer_parametro_inputs(carpeta / "inputs.1d.sph", "problem.p_ambient")
    e_explosion = cv.energia_explosion(e_inicial, p_ambient, 1.4)

    # Coincide con la cuenta a mano del depósito de energía
    assert e_explosion == pytest.approx(energia_depositada_a_mano(dx_inicial), rel=1e-8)
    # Y se conserva durante la simulación
    assert abs(e_final - e_inicial) / e_inicial < 1e-10
