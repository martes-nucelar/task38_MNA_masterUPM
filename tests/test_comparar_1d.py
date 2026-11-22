"""Tests de src/comparar_1d.py."""

import sys
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

import comparar_1d as c1d  # noqa: E402

PLOTFILE = RAIZ / "runs" / "prueba_1d_sph" / "sedov_1d_sph_plt00130"


def celdas_sinteticas():
    """Celdas que cubren [0, 1] con anchuras distintas, como en una malla AMR.

    [0, 0.5] con celdas de 0.125 y [0.5, 1] con celdas de 0.03125.
    """
    bordes = np.concatenate([np.linspace(0, 0.5, 5), np.linspace(0.5, 1, 17)[1:]])
    anchura = np.diff(bordes)
    radio = bordes[:-1] + anchura / 2
    return radio, anchura


def test_a_l1_cero_si_castro_es_la_exacta_promediada():
    radio, anchura = celdas_sinteticas()
    t = 0.05  # R ≈ 0.31: el choque cae dentro del dominio
    falso_castro = c1d.exacta_promediada(radio, anchura, t)
    exacta = c1d.exacta_promediada(radio, anchura, t)
    for var in c1d.VARIABLES:
        assert c1d.error_l1(falso_castro[var], exacta[var], anchura) == pytest.approx(0, abs=1e-12)


def test_b_l1_de_un_desplazamiento_constante_es_c():
    radio, anchura = celdas_sinteticas()
    assert anchura.sum() == pytest.approx(1.0)  # las celdas cubren [0, 1]
    q = np.sin(3 * radio) + radio**2  # una función cualquiera
    c = 0.37
    assert c1d.error_l1(q + c, q, anchura) == pytest.approx(c)


def test_c_media_simple_de_funcion_lineal_es_valor_en_el_centro():
    radio, anchura = celdas_sinteticas()

    def lineal(r):
        return 2.0 * r + 1.0

    promedio = c1d.promedio_en_celdas(lineal, radio, anchura, peso_volumen=False)
    assert np.allclose(promedio, lineal(radio), rtol=1e-12)


def test_d_promedio_de_volumen():
    radio, anchura = celdas_sinteticas()

    # Una constante tiene promedio igual a la constante
    promedio = c1d.promedio_en_celdas(lambda r: np.full_like(r, 4.0), radio, anchura)
    assert np.allclose(promedio, 4.0)

    # f(r) = r con peso r²: ∫ r³ dr / ∫ r² dr = (3/4)(b⁴ - a⁴)/(b³ - a³)
    # La regla del punto medio no es exacta para r³: su error baja como 1/n².
    # Con 20 puntos, en la celda que empieza en r = 0 el error relativo es ~6e-4;
    # con 200 puntos baja a ~6e-6, así que aquí usamos 200.
    a = radio - anchura / 2
    b = radio + anchura / 2
    esperado = 0.75 * (b**4 - a**4) / (b**3 - a**3)
    promedio = c1d.promedio_en_celdas(lambda r: r, radio, anchura, n_puntos=200)
    assert np.allclose(promedio, esperado, rtol=1e-4)


@pytest.mark.skipif(not PLOTFILE.exists(), reason="plotfile de prueba no disponible")
def test_plotfile_real():
    res = c1d.comparar(PLOTFILE)
    for var in c1d.VARIABLES:
        error = res["errores_l1"][var]
        assert np.isfinite(error) and error > 0
    # El choque de Castro, a menos de 2 celdas FINAS del exacto
    assert abs(res["r_castro"] - res["r_exacto"]) < 2 * res["anchura_fina"]
