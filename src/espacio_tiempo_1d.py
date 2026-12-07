"""Diagrama espacio-tiempo de la densidad en el caso 1D esférico n1024.

Uso:
    python src/espacio_tiempo_1d.py

Lee los plotfiles de runs/1d_sph_n1024_L0_espaciotiempo (uno cada 0.0001,
del 0 al 0.01) y dibuja la densidad en un plano (r, t): cada fila horizontal
es el perfil de densidad en un instante, y el color indica el valor de rho.
Encima se dibuja el radio exacto del choque R(t) con la energía real del caso
(la que Castro depositó de verdad, calculada con grid_diag.out).

Unidades: problema adimensional.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # dibuja en fichero, sin abrir ventanas
import matplotlib.pyplot as plt
import numpy as np
import yt

from comparar_1d import GAMMA
from convergencia_1d import energia_explosion, energias_grid_diag, leer_parametro_inputs
from ejecutar_casos import CARPETA_RUNS, INPUTS, lista_plotfiles
from plot_perfil_1d import extraer_perfiles, tiempo_simulacion
from sedov_exacta import radio_choque

CARPETA_RESULTADOS = Path(__file__).resolve().parent.parent / "results"
CASO = "1d_sph_n1024_L0_espaciotiempo"
DENSIDAD_AMBIENTE = 1.0
GEOMETRIA = "esferica"
R_MAX_FIGURA = 0.2  # algo más allá del choque final (R ≈ 0.163); más lejos el gas está en reposo


def bordes_desde_centros(centros):
    """Bordes de los intervalos alrededor de cada valor (puntos medios entre vecinos).

    El primer y el último borde son el primer y el último valor: así la figura
    no se sale del rango de tiempos que hay de verdad (de 0 a 0.01).
    """
    centros = np.asarray(centros, dtype=float)
    medios = 0.5 * (centros[1:] + centros[:-1])
    return np.concatenate([[centros[0]], medios, [centros[-1]]])


def leer_espacio_tiempo(carpeta):
    """Tiempos, bordes de las celdas en r y matriz de densidad (una fila por plotfile)."""
    yt.set_log_level(40)  # solo errores
    tiempos, filas = [], []
    for ruta in lista_plotfiles(carpeta):
        ds = yt.load(str(ruta))
        perfiles = extraer_perfiles(ds)
        tiempos.append(tiempo_simulacion(ds))
        filas.append(perfiles["densidad"])
    # Malla uniforme sin AMR: todas las filas tienen las mismas celdas
    bordes_r = np.append(perfiles["radio"] - 0.5 * perfiles["anchura"],
                         perfiles["radio"][-1] + 0.5 * perfiles["anchura"][-1])
    return np.array(tiempos), bordes_r, np.array(filas)


def energia_del_caso(carpeta):
    """Energía real de la explosión (total inicial menos la del gas ambiente)."""
    e_inicial, _ = energias_grid_diag(carpeta / "grid_diag.out")
    p_ambient = leer_parametro_inputs(carpeta / INPUTS, "problem.p_ambient")
    return energia_explosion(e_inicial, p_ambient, GAMMA)


def figura(tiempos, bordes_r, densidad, energia, ruta):
    """Densidad en el plano (r, t) con la curva exacta R(t) encima."""
    fig, eje = plt.subplots(figsize=(7, 5))
    imagen = eje.pcolormesh(bordes_r, bordes_desde_centros(tiempos), densidad,
                            cmap="viridis", vmin=0, vmax=densidad.max(), shading="flat")
    fig.colorbar(imagen, label=r"$\rho$")

    t_curva = np.linspace(tiempos[1] / 10, tiempos[-1], 400)  # R(0) = 0
    t_curva = np.concatenate([[0.0], t_curva])
    eje.plot(radio_choque(t_curva, energia, DENSIDAD_AMBIENTE, GAMMA, GEOMETRIA), t_curva,
             "r--", linewidth=1.2, label=f"choque exacto R(t), E real = {energia:.3f}")

    eje.set_xlim(0, R_MAX_FIGURA)
    eje.set_ylim(tiempos[0], tiempos[-1])
    eje.set_xlabel(r"$r$")
    eje.set_ylabel(r"$t$")
    eje.set_title("Densidad en el plano (r, t), 1D esférico con 1024 celdas")
    eje.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def main():
    carpeta = CARPETA_RUNS / CASO
    tiempos, bordes_r, densidad = leer_espacio_tiempo(carpeta)
    energia = energia_del_caso(carpeta)
    print(f"{CASO}: {len(tiempos)} plotfiles, t de {tiempos[0]:g} a {tiempos[-1]:g}, "
          f"E real = {energia:.4f}, densidad máxima = {densidad.max():.3f}")
    ruta = CARPETA_RESULTADOS / "espacio_tiempo_1d.png"
    figura(tiempos, bordes_r, densidad, energia, ruta)
    print(f"Figura guardada en {ruta}")


if __name__ == "__main__":
    main()
