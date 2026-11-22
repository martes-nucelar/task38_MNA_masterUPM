"""Solución exacta de Sedov usando ExactPack.

Funciones principales:
    solucion_exacta(r, t, E, rho0, gamma, geometria) -> densidad, presión, velocidad
    radio_choque(t, E, rho0, gamma, geometria)       -> radio del choque R(t)

Geometrías: "plana", "cilindrica" o "esferica".

Unidades: ExactPack no fija unidades; aquí todo es adimensional (E = 1,
rho0 = 1), igual que en las simulaciones de Castro.
"""

import numpy as np
from exactpack.solvers.sedov import Sedov

# Número que usa ExactPack para cada geometría (j en las fórmulas)
GEOMETRIAS = {"plana": 1, "cilindrica": 2, "esferica": 3}


def crear_solver(E, rho0, gamma, geometria):
    """Crea el solver de Sedov de ExactPack con nuestros parámetros.

    Pasamos todos los parámetros a mano porque los valores por defecto de
    ExactPack no son los nuestros (p. ej. su energía por defecto es 0.851072).
    omega = 0 significa densidad inicial uniforme.
    """
    if geometria not in GEOMETRIAS:
        raise ValueError(f"Geometría '{geometria}' no válida. Usa una de: {list(GEOMETRIAS)}")
    return Sedov(geometry=GEOMETRIAS[geometria], gamma=gamma, rho0=rho0,
                 eblast=E, omega=0.0)


def solucion_exacta(r, t, E, rho0, gamma, geometria, npts=3001):
    """Densidad, presión y velocidad exactas en los radios r en el tiempo t.

    ExactPack resuelve en una malla interna de `npts` puntos entre 0 y max(r)
    y luego interpola a los radios pedidos. Por eso el salto del choque queda
    suavizado en un intervalo de esa malla; si hace falta más precisión,
    aumenta `npts`.
    """
    solver = crear_solver(E, rho0, gamma, geometria)
    # Lo normal sería solver(r, t), pero ese método solo llama a _run(r, t)
    # sin dejar cambiar npts; por eso llamamos a _run directamente.
    sol = solver._run(np.asarray(r, dtype=float), t, npts=npts)
    return {
        "densidad": np.asarray(sol.density),
        "presion": np.asarray(sol.pressure),
        "velocidad": np.asarray(sol.velocity),
    }


def radio_choque(t, E, rho0, gamma, geometria):
    """Radio del choque R(t) (t puede ser un número o un array).

    R(t) = (E / (alpha * rho0))**(1/(j+2)) * t**(2/(j+2))

    j = 1, 2, 3 (plana, cilíndrica, esférica), así que R crece como
    t^(2/3) en plana, t^(1/2) en cilíndrica y t^(2/5) en esférica.
    `alpha` es una constante que ExactPack calcula al crear el solver a partir
    de las integrales de energía; solo depende de gamma y de la geometría.
    """
    solver = crear_solver(E, rho0, gamma, geometria)
    j = GEOMETRIAS[geometria]
    t = np.asarray(t, dtype=float)
    return (E / (solver.alpha * rho0)) ** (1.0 / (j + 2)) * t ** (2.0 / (j + 2))
