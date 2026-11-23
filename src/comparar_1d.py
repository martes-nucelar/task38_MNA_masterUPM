"""Compara un plotfile de Castro 1D esférico con la solución exacta de Sedov.

Uso:
    python src/comparar_1d.py runs/prueba_1d_sph/sedov_1d_sph_plt00130

Qué hace:
    1. Lee las celdas reales de Castro (radio, anchura, densidad, presión, velocidad).
    2. Calcula la solución exacta PROMEDIADA en cada celda, en el tiempo del plotfile.
    3. Dibuja Castro frente a la exacta (dominio completo y zoom en el choque).
    4. Calcula el error L1 de cada variable e imprime el radio del choque.

Por qué promediar la exacta:
    Castro es un método de volúmenes finitos: cada celda guarda el PROMEDIO de
    la magnitud dentro de la celda, no su valor en el centro. En la celda del
    choque, la exacta salta de 1 a 6 dentro de la propia celda, y Castro guarda
    una mezcla. Para comparar lo mismo con lo mismo, promediamos la exacta en
    cada celda.
    En esféricas el promedio es de VOLUMEN: <q> = ∫ q r² dr / ∫ r² dr.
    (Castro promedia en realidad las variables conservadas rho, rho*u y rho*E,
    y obtiene u y p a partir de ellas; aquí comparamos los promedios de rho, p
    y u directamente, que es lo habitual.)

Unidades: problema adimensional (E = 1, rho0 = 1, dominio [0, 1]).
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # dibuja en fichero, sin abrir ventanas
import matplotlib.pyplot as plt
import numpy as np
import yt

from plot_perfil_1d import extraer_perfiles, radio_del_choque, tiempo_simulacion
from sedov_exacta import radio_choque, solucion_exacta

GAMMA = 1.4
ENERGIA = 1.0
DENSIDAD_AMBIENTE = 1.0
GEOMETRIA = "esferica"

VARIABLES = ["densidad", "presion", "velocidad"]
CARPETA_RESULTADOS = Path(__file__).resolve().parent.parent / "results"


def puntos_en_celdas(radio, anchura, n_puntos=20):
    """Puntos donde evaluar la exacta dentro de cada celda.

    Cada celda [r - dr/2, r + dr/2] se parte en n_puntos trocitos iguales y se
    toma el centro de cada trocito (regla del punto medio).
    Devuelve una matriz de tamaño (n_celdas, n_puntos).
    """
    # Posición relativa de cada punto dentro de la celda, entre -1/2 y +1/2
    desplazamientos = (np.arange(n_puntos) + 0.5) / n_puntos - 0.5
    return radio[:, np.newaxis] + anchura[:, np.newaxis] * desplazamientos[np.newaxis, :]


def media_en_celdas(valores, puntos, peso_volumen=True):
    """Media de `valores` (matriz n_celdas x n_puntos) en cada celda.

    Con peso_volumen=True cada punto pesa r² (promedio de volumen en esféricas);
    con peso_volumen=False es la media simple.
    """
    pesos = puntos**2 if peso_volumen else np.ones_like(puntos)
    return np.sum(valores * pesos, axis=1) / np.sum(pesos, axis=1)


def promedio_en_celdas(funcion, radio, anchura, n_puntos=20, peso_volumen=True):
    """Promedio de una función f(r) en cada celda."""
    puntos = puntos_en_celdas(radio, anchura, n_puntos)
    valores = funcion(puntos.ravel()).reshape(puntos.shape)
    return media_en_celdas(valores, puntos, peso_volumen)


def exacta_promediada(radio, anchura, t, n_puntos=20, npts=20001, energia=ENERGIA):
    """Solución exacta promediada en cada celda: densidad, presión y velocidad.

    Llamamos a ExactPack una sola vez con todos los puntos de todas las celdas
    (es mucho más rápido que celda a celda). npts es la malla interna de
    ExactPack entre 0 y el radio máximo: con 3001 puntos en [0, 1] habría solo
    unos 12 por celda fina, así que usamos más.
    `energia` es la energía de la explosión (por defecto E = 1).
    """
    puntos = puntos_en_celdas(radio, anchura, n_puntos)
    sol = solucion_exacta(puntos.ravel(), t, energia, DENSIDAD_AMBIENTE, GAMMA,
                          GEOMETRIA, npts=npts)
    return {var: media_en_celdas(sol[var].reshape(puntos.shape), puntos)
            for var in VARIABLES}


def error_l1(q_castro, q_exacta, anchura):
    """Error L1: suma de |q_castro - q_exacta| * dr sobre todas las celdas."""
    return np.sum(np.abs(q_castro - q_exacta) * anchura)


def dibujar_comparacion(perfiles, exacta_celdas, t, r_exacto, ruta_salida):
    """Castro (puntos) frente a exacta (línea): dominio completo y zoom en el choque."""
    # Exacta puntual en una malla fina, solo para dibujar la línea
    r_fino = np.linspace(0, perfiles["radio"].max() + perfiles["anchura"].max() / 2, 4001)[1:]
    exacta_fina = solucion_exacta(r_fino, t, ENERGIA, DENSIDAD_AMBIENTE, GAMMA,
                                  GEOMETRIA, npts=20001)

    etiquetas = {"densidad": r"$\rho$", "presion": r"$p$", "velocidad": r"$u_r$"}
    zoom = (0.7 * r_exacto, 1.15 * r_exacto)
    en_zoom = (perfiles["radio"] >= zoom[0]) & (perfiles["radio"] <= zoom[1])

    fig, ejes = plt.subplots(3, 2, figsize=(11, 9), sharex="col")
    for fila, var in enumerate(VARIABLES):
        for columna in (0, 1):
            eje = ejes[fila, columna]
            eje.plot(r_fino, exacta_fina[var], "-", color="black", linewidth=1,
                     label="exacta")
            if columna == 1:
                # En el zoom: la exacta promediada, que es contra lo que se mide el L1
                eje.plot(perfiles["radio"][en_zoom], exacta_celdas[var][en_zoom], "o",
                         markerfacecolor="none", color="gray", markersize=6,
                         label="exacta promediada en la celda")
            eje.plot(perfiles["radio"], perfiles[var], "o", color="tab:blue",
                     markersize=3, label="Castro")
            eje.axvline(r_exacto, color="gray", linestyle="--", linewidth=0.8)
            eje.grid(alpha=0.3)
        ejes[fila, 0].set_ylabel(etiquetas[var])
        ejes[fila, 1].set_xlim(zoom)

    ejes[2, 0].set_xlabel(r"$r$")
    ejes[2, 1].set_xlabel(r"$r$ (zoom en el choque)")
    ejes[0, 1].legend(fontsize=8)
    fig.suptitle(f"Sedov 1D esférico, t = {t:g}: Castro frente a la solución exacta")
    fig.tight_layout()

    ruta_salida = Path(ruta_salida)
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta_salida, dpi=150)
    plt.close(fig)
    return ruta_salida


def comparar(ruta_plotfile):
    """Hace toda la comparación y devuelve los resultados en un diccionario."""
    yt.set_log_level(40)  # solo errores
    ds = yt.load(str(ruta_plotfile))
    t = tiempo_simulacion(ds)
    perfiles = extraer_perfiles(ds)

    exacta_celdas = exacta_promediada(perfiles["radio"], perfiles["anchura"], t)
    errores = {var: error_l1(perfiles[var], exacta_celdas[var], perfiles["anchura"])
               for var in VARIABLES}

    r_castro, _ = radio_del_choque(perfiles["radio"], perfiles["densidad"])
    r_exacto = float(radio_choque(t, ENERGIA, DENSIDAD_AMBIENTE, GAMMA, GEOMETRIA))
    anchura_fina = perfiles["anchura"].min()

    return {
        "t": t,
        "perfiles": perfiles,
        "exacta_celdas": exacta_celdas,
        "errores_l1": errores,
        "r_castro": r_castro,
        "r_exacto": r_exacto,
        "anchura_fina": anchura_fina,
        "diferencia_celdas": (r_castro - r_exacto) / anchura_fina,
    }


def main():
    parser = argparse.ArgumentParser(description="Castro 1D esférico frente a Sedov exacta.")
    parser.add_argument("plotfile", help="ruta del plotfile de Castro (1D esférico)")
    parser.add_argument("--salida", help="ruta del PNG (por defecto en results/)")
    args = parser.parse_args()
    ruta_plotfile = Path(args.plotfile)

    res = comparar(ruta_plotfile)

    print(f"Tiempo: t = {res['t']:g},  celdas: {len(res['perfiles']['radio'])}")
    print("Errores L1 (suma de |Castro - exacta| * dr):")
    for var in VARIABLES:
        print(f"  {var:10s} {res['errores_l1'][var]:.4e}")
    print(f"Radio del choque Castro (máximo de densidad): {res['r_castro']:.5f}")
    print(f"Radio del choque exacto:                      {res['r_exacto']:.5f}")
    print(f"Diferencia: {res['r_castro'] - res['r_exacto']:+.5f} = "
          f"{res['diferencia_celdas']:+.2f} celdas finas (dr = {res['anchura_fina']:.5f})")

    if args.salida:
        ruta_salida = Path(args.salida)
    else:
        ruta_salida = CARPETA_RESULTADOS / f"comparacion_1d_{ruta_plotfile.resolve().name}.png"
    ruta_salida = dibujar_comparacion(res["perfiles"], res["exacta_celdas"], res["t"],
                                      res["r_exacto"], ruta_salida)
    print(f"Figura guardada en: {ruta_salida}")


if __name__ == "__main__":
    main()
