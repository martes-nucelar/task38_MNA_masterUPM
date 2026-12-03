"""Tests de src/radio_choque_3d.py con una malla 3D sintética (sin Castro)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import radio_choque_3d as rc3  # noqa: E402
from convergencia_3d import promedio_celda_3d  # noqa: E402
from radio_choque_1d import radio_choque_umbral  # noqa: E402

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


def escalon_brusco_promediado(celdas, radio, n_sub=8):
    """Escalón 6 → 1 en s = radio, promediado en cada cubo (como la exacta promediada)."""
    escalon = lambda s: np.where(s < radio, 6.0, 1.0)  # noqa: E731
    densidad = escalon(celdas["s"])
    # Solo las celdas que el escalón puede cortar necesitan el promedio
    cerca = np.abs(celdas["s"] - radio) < celdas["dx"]
    densidad[cerca] = promedio_celda_3d(escalon, celdas["x"][cerca], celdas["y"][cerca],
                                        celdas["z"][cerca], celdas["dx"][cerca], n_sub)
    return densidad


def test_cono_elige_las_celdas_cercanas_a_cada_direccion():
    celdas, dx = celdas_sinteticas(n=32)
    posiciones = np.stack([celdas["x"], celdas["y"], celdas["z"]], axis=1)
    for familia, numero in (("eje", 6), ("diagonal", 8)):
        mascara = rc3.en_cono(celdas, familia, np.radians(10), s_min=0.05, s_max=0.2)
        assert mascara.any()
        # cada celda elegida está a menos de 10° de alguna dirección de la familia
        cosenos = posiciones[mascara] @ rc3.DIRECCIONES[familia].T / celdas["s"][mascara, None]
        assert np.all(cosenos.max(axis=1) > np.cos(np.radians(10)))
        assert np.all((celdas["s"][mascara] >= 0.05) & (celdas["s"][mascara] <= 0.2))
        assert len(rc3.DIRECCIONES[familia]) == numero
        assert np.allclose(np.linalg.norm(rc3.DIRECCIONES[familia], axis=1), 1.0)
    # el cono del eje y el de la diagonal no se solapan (están a 54.7° entre sí)
    assert not np.any(rc3.en_cono(celdas, "eje", np.radians(10))
                      & rc3.en_cono(celdas, "diagonal", np.radians(10)))


def test_perfil_cono_media_ponderada_por_volumen():
    # Tres celdas en el mismo anillo, con volúmenes 1, 1 y 8 (lados 1, 1, 2)
    lado = np.array([1.0, 1.0, 2.0])
    celdas = {"s": np.array([10.1, 10.3, 10.5]), "dx": lado, "dy": lado, "dz": lado}
    s_medio, q_medio = rc3.perfil_cono(celdas, np.ones(3, bool), np.array([1.0, 2.0, 3.0]), 1.0)
    assert s_medio == pytest.approx([(10.1 + 10.3 + 8 * 10.5) / 10])
    assert q_medio == pytest.approx([(1 + 2 + 8 * 3) / 10])


def test_escalon_esferico_mismo_radio_en_las_dos_direcciones():
    celdas, dx = celdas_sinteticas()
    radios = rc3.radios_por_direccion(celdas, densidad_ambiente=1.0, r_referencia=R0)
    assert radios["eje"] == pytest.approx(R0, abs=0.1 * dx)
    assert radios["diagonal"] == pytest.approx(R0, abs=0.1 * dx)


def test_escalon_deformado_se_detecta():
    # 6 % más lejos a lo largo de x; en la diagonal (x/s)² = 1/3 → 2 %.
    # El cono de ejes mezcla x (+6 %) con y, z (sin cambio): de media +2 %
    # (en la zona del choque las tres familias de semiejes pesan igual).
    celdas, dx = celdas_sinteticas(deformacion=0.06)
    radios = rc3.radios_por_direccion(celdas, densidad_ambiente=1.0, r_referencia=R0)
    assert radios["diagonal"] == pytest.approx(1.02 * R0, abs=0.15 * dx)
    # el eje x por separado sí ve el 6 %
    mascara = rc3.en_cono(celdas, "eje", rc3.ANGULO_CONO, 0.5 * R0, 2 * R0) & (celdas["x"] > 0)
    mascara &= np.abs(celdas["x"]) > 0.9 * celdas["s"]
    s_medio, q_medio = rc3.perfil_cono(celdas, mascara, celdas["densidad"], dx)
    assert radio_choque_umbral(s_medio, q_medio, 1.0) == pytest.approx(1.06 * R0, abs=0.15 * dx)


def _radios_al_mover_el_escalon(celdas, dx):
    """Mueve un escalón brusco a pasos pequeños; devuelve los radios verdaderos y medidos."""
    radios_verdaderos = 0.15 + np.linspace(0, 2 * np.sqrt(3) * dx, 15)
    medidos = {"eje": [], "diagonal": [], "fila_diagonal": []}
    fila = np.where((np.abs(celdas["x"] - celdas["y"]) < 1e-12)
                    & (np.abs(celdas["x"] - celdas["z"]) < 1e-12) & (celdas["x"] > 0))[0]
    fila = fila[np.argsort(celdas["s"][fila])]
    for radio in radios_verdaderos:
        densidad = escalon_brusco_promediado(celdas, radio)
        for familia, valor in rc3.radios_por_direccion(celdas, 1.0, radio, densidad).items():
            medidos[familia].append(valor)
        # método antiguo: solo la fila de celdas con x = y = z
        medidos["fila_diagonal"].append(radio_choque_umbral(celdas["s"][fila], densidad[fila], 1.0))
    return radios_verdaderos, {k: np.array(v) for k, v in medidos.items()}


def sigue_sin_saltos(medidos, paso_real):
    """True si cada paso medido está entre 0.3 y 2 veces el paso real."""
    pasos = np.diff(medidos)
    return bool(np.all((pasos > 0.3 * paso_real) & (pasos < 2 * paso_real)))


@pytest.fixture(scope="module")
def escalon_en_movimiento():
    celdas, dx = celdas_sinteticas(n=64)
    return dx, *_radios_al_mover_el_escalon(celdas, dx)


def test_conos_siguen_al_escalon_sin_saltos(escalon_en_movimiento):
    # El escalón avanza 2·√3·dx en 14 pasos de 0.25 dx. Si la medida fuera a
    # saltos de √3·dx (como la fila de la diagonal) habría pasos casi nulos
    # seguidos de saltos de varias veces el paso real.
    dx, verdaderos, medidos = escalon_en_movimiento
    paso = np.diff(verdaderos)[0]
    for familia in ("eje", "diagonal"):
        error = (medidos[familia] - verdaderos) / dx
        assert np.max(np.abs(error)) < 0.2, familia
        # cada paso medido se parece al paso real: ni se queda quieto ni salta
        assert sigue_sin_saltos(medidos[familia], paso), familia


def test_fila_de_la_diagonal_va_a_saltos(escalon_en_movimiento):
    # Documenta el fallo que motivó los conos: con la fila x = y = z el error
    # llega a ~0.4 dx y hay pasos casi nulos seguidos de saltos grandes.
    dx, verdaderos, medidos = escalon_en_movimiento
    error = (medidos["fila_diagonal"] - verdaderos) / dx
    assert np.max(np.abs(error)) > 0.3
    assert not sigue_sin_saltos(medidos["fila_diagonal"], np.diff(verdaderos)[0])
