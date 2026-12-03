"""Tests de src/promedio_radial.py con mallas RZ sintéticas (sin Castro)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import promedio_radial as pr  # noqa: E402

LADO = 0.5  # dominio [0, 0.5]² como en el inputs 2D


def malla_rz(n):
    """Centros (r, z), anchura dx y volumen de una malla RZ uniforme n × n."""
    dx = LADO / n
    centros = (np.arange(n) + 0.5) * dx
    r, z = np.meshgrid(centros, centros, indexing="ij")
    r, z = r.ravel(), z.ravel()
    volumen = pr.volumen_celda_rz(r, dx, dx)
    return r, z, np.sqrt(r**2 + z**2), volumen, dx


def bins_completos(perfil, dx):
    """Bins cuya cáscara esférica está entera dentro del dominio (s <= 0.5)."""
    return (perfil["s_centro"] + dx / 2 <= LADO) & (perfil["n_celdas"] > 0)


def test_volumen_rz_suma_el_volumen_del_dominio():
    r, z, s, volumen, dx = malla_rz(64)
    assert volumen.sum() == pytest.approx(np.pi * LADO**2 * LADO)


def test_media_reproduce_un_campo_esferico():
    r, z, s, volumen, dx = malla_rz(128)
    perfil = pr.perfil_radial(s, 1 + s**2, volumen, dx)
    ok = bins_completos(perfil, dx)
    # Comparando en el s medio de cada bin, el error es de orden dx² (f'' = 2)
    error = np.abs(perfil["media"][ok] - (1 + perfil["s_medio"][ok] ** 2))
    assert error.max() < dx**2


def test_campo_constante_dispersion_cero():
    r, z, s, volumen, dx = malla_rz(64)
    perfil = pr.perfil_radial(s, np.full_like(s, 3.0), volumen, dx)
    ok = bins_completos(perfil, dx)
    assert np.allclose(perfil["media"][ok], 3.0)
    assert np.allclose(perfil["dispersion"][ok], 0.0, atol=1e-12)


def campo_suave(s):
    """Escalón suave en s = 0.3, de anchura 0.05 (|f'| máximo = 20)."""
    return np.tanh((s - 0.3) / 0.05)


def dispersion_maxima(n, campo, s_min=0.1, s_max=LADO):
    """Dispersión máxima en los bins completos con s_min < s < s_max."""
    r, z, s, volumen, dx = malla_rz(n)
    perfil = pr.perfil_radial(s, campo(r, z, s), volumen, dx)
    ok = (bins_completos(perfil, dx) & (perfil["s_centro"] > s_min)
          & (perfil["s_centro"] < s_max))
    return perfil["dispersion"][ok].max(), dx


def test_campo_esferico_dispersion_pequena_y_baja_con_dx():
    esferico = lambda r, z, s: campo_suave(s)
    disp_64, dx_64 = dispersion_maxima(64, esferico)
    disp_128, _ = dispersion_maxima(128, esferico)
    assert disp_64 < 20 * dx_64           # menor que |f'|max · dx
    assert 1.6 < disp_64 / disp_128 < 2.4  # baja a la mitad al dividir dx por 2


# ---------- 3D cartesiano: cubo [-0.25, 0.25]³ con la explosión en el centro ----------

SEMIANCHO_3D = 0.25


def malla_3d(n):
    """Centros (x, y, z) relativos al centro, radio s y volumen de una malla cúbica n³."""
    dx = 2 * SEMIANCHO_3D / n
    centros = -SEMIANCHO_3D + (np.arange(n) + 0.5) * dx
    x, y, z = (a.ravel() for a in np.meshgrid(centros, centros, centros, indexing="ij"))
    return x, y, z, np.sqrt(x**2 + y**2 + z**2), np.full(x.size, dx**3), dx


def bins_completos_3d(perfil, dx):
    """Bins cuya cáscara esférica está entera dentro del cubo (s <= semiancho)."""
    return (perfil["s_centro"] + dx / 2 <= SEMIANCHO_3D) & (perfil["n_celdas"] > 0)


def test_3d_media_reproduce_un_campo_esferico():
    x, y, z, s, volumen, dx = malla_3d(64)
    perfil = pr.perfil_radial(s, 1 + s**2, volumen, dx)
    ok = bins_completos_3d(perfil, dx)
    error = np.abs(perfil["media"][ok] - (1 + perfil["s_medio"][ok] ** 2))
    assert error.max() < dx**2


def test_3d_campo_constante_dispersion_cero():
    x, y, z, s, volumen, dx = malla_3d(32)
    perfil = pr.perfil_radial(s, np.full_like(s, 3.0), volumen, dx)
    ok = bins_completos_3d(perfil, dx)
    assert np.allclose(perfil["dispersion"][ok], 0.0, atol=1e-12)


def dispersion_maxima_3d(n, campo, s_min, s_max=SEMIANCHO_3D):
    x, y, z, s, volumen, dx = malla_3d(n)
    perfil = pr.perfil_radial(s, campo(x, y, z, s), volumen, dx)
    ok = (bins_completos_3d(perfil, dx) & (perfil["s_centro"] > s_min)
          & (perfil["s_centro"] < s_max))
    return perfil["dispersion"][ok].max(), dx


def campo_suave_3d(s):
    """Escalón suave en s = 0.15, de anchura 0.025 (|f'| máximo = 40)."""
    return np.tanh((s - 0.15) / 0.025)


def test_3d_campo_esferico_dispersion_pequena_y_baja_con_dx():
    esferico = lambda x, y, z, s: campo_suave_3d(s)
    disp_32, dx_32 = dispersion_maxima_3d(32, esferico, s_min=0.05)
    disp_64, _ = dispersion_maxima_3d(64, esferico, s_min=0.05)
    assert disp_32 < 40 * dx_32
    assert 1.6 < disp_32 / disp_64 < 2.4


def test_3d_campo_no_esferico_dispersion_grande():
    esferico = lambda x, y, z, s: campo_suave_3d(s)
    no_esferico = lambda x, y, z, s: campo_suave_3d(s) * (1 + 0.2 * z / s)
    # Donde el campo es casi plano (0.2 < s < 0.25) solo el ángulo da dispersión
    disp_esf, _ = dispersion_maxima_3d(64, esferico, s_min=0.2)
    disp_no_esf, _ = dispersion_maxima_3d(64, no_esferico, s_min=0.2)
    assert disp_no_esf > 10 * disp_esf
    disp_no_esf_fino, _ = dispersion_maxima_3d(96, no_esferico, s_min=0.2)
    assert disp_no_esf_fino > 0.8 * disp_no_esf


def test_campo_no_esferico_dispersion_grande():
    esferico = lambda r, z, s: campo_suave(s)
    no_esferico = lambda r, z, s: campo_suave(s) * (1 + 0.2 * z / s)  # depende del ángulo
    # Comparamos donde el campo es casi plano (0.4 < s < 0.5): ahí la dispersión
    # del campo esférico es casi nula y la del no esférico viene solo del ángulo.
    disp_esf, _ = dispersion_maxima(128, esferico, s_min=0.4)
    disp_no_esf, _ = dispersion_maxima(128, no_esferico, s_min=0.4)
    assert disp_no_esf > 10 * disp_esf
    # En la zona del escalón también es mayor que la del campo esférico
    assert dispersion_maxima(128, no_esferico)[0] > 2 * dispersion_maxima(128, esferico)[0]
    # Y no baja al refinar: no es un efecto de la anchura del bin
    disp_no_esf_256, _ = dispersion_maxima(256, no_esferico, s_min=0.4)
    assert disp_no_esf_256 > 0.8 * disp_no_esf
