"""Corte de la densidad por el plano central z = 0.5 del caso 3D n128 en t = 0.01.

Uso:
    python src/corte_densidad_3d.py

El dominio es [0.25, 0.75]³ con 128 celdas por lado y la explosión está en el
centro (0.5, 0.5, 0.5). Con un número par de celdas, el plano z = 0.5 cae justo
en la frontera entre dos capas de celdas (la 63 y la 64). Si tomáramos solo una,
el corte quedaría media celda por encima o por debajo del centro; por eso
promediamos esas dos capas, y el corte queda centrado en la explosión.

Encima se dibuja la circunferencia del radio exacto del choque, calculado con
la energía real del caso. Los ejes se miden desde el centro de la explosión.

Unidades: problema adimensional.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # dibuja en fichero, sin abrir ventanas
import matplotlib.pyplot as plt
import numpy as np
import yt

from comparar_1d import GAMMA
from convergencia_3d import energia_explosion_3d
from ejecutar_casos import CARPETA_RUNS, ultimo_plotfile
from plot_perfil_1d import tiempo_simulacion
from sedov_exacta import radio_choque

CARPETA_RESULTADOS = Path(__file__).resolve().parent.parent / "results"
CASO = "3d_xyz_n128_L0"
DENSIDAD_AMBIENTE = 1.0
GEOMETRIA = "esferica"
SEMILADO_FIGURA = 0.2  # se dibuja de -0.2 a 0.2 alrededor del centro (R ≈ 0.164)


def capa_central(cubo):
    """Corte por el plano central en z de un array 3D (índices x, y, z).

    Con un número par de capas, media de las dos que tocan el plano central;
    con un número impar, la capa del medio.
    """
    n_z = cubo.shape[2]
    if n_z % 2 == 0:
        return 0.5 * (cubo[:, :, n_z // 2 - 1] + cubo[:, :, n_z // 2])
    return cubo[:, :, n_z // 2]


def leer_corte(ruta_plotfile):
    """Densidad en el plano central, bordes de las celdas (desde el centro) y tiempo."""
    yt.set_log_level(40)  # solo errores
    ds = yt.load(str(ruta_plotfile))
    if ds.index.max_level != 0:
        raise ValueError(f"{ruta_plotfile} tiene AMR: este corte es para una malla uniforme")
    # Malla uniforme (nivel 0): covering_grid devuelve las celdas tal cual, sin inventar valores
    malla = ds.covering_grid(level=0, left_edge=ds.domain_left_edge,
                             dims=ds.domain_dimensions)
    densidad = malla["boxlib", "density"].d
    izquierda, derecha = ds.domain_left_edge.d, ds.domain_right_edge.d
    centro = 0.5 * (izquierda + derecha)
    bordes_x = np.linspace(izquierda[0], derecha[0], ds.domain_dimensions[0] + 1) - centro[0]
    bordes_y = np.linspace(izquierda[1], derecha[1], ds.domain_dimensions[1] + 1) - centro[1]
    return capa_central(densidad), bordes_x, bordes_y, tiempo_simulacion(ds), ds


def figura(corte, bordes_x, bordes_y, r_exacto, energia, ruta):
    """Mapa de la densidad en el plano central con la circunferencia del choque exacto."""
    fig, eje = plt.subplots(figsize=(6.2, 5.2))
    # pcolormesh espera la matriz con filas = y y columnas = x: de ahí la traspuesta
    imagen = eje.pcolormesh(bordes_x, bordes_y, corte.T, cmap="viridis",
                            vmin=0, vmax=corte.max(), shading="flat")
    fig.colorbar(imagen, label=r"$\rho$")
    angulos = np.linspace(0, 2 * np.pi, 400)
    eje.plot(r_exacto * np.cos(angulos), r_exacto * np.sin(angulos), "r--", linewidth=1,
             label=f"choque exacto, R = {r_exacto:.4f}")
    eje.set_xlim(-SEMILADO_FIGURA, SEMILADO_FIGURA)
    eje.set_ylim(-SEMILADO_FIGURA, SEMILADO_FIGURA)
    eje.set_aspect("equal")
    eje.set_xlabel(r"$x - 0.5$")
    eje.set_ylabel(r"$y - 0.5$")
    eje.set_title(f"Densidad en el plano z = 0.5, t = 0.01\n"
                  f"3D con {corte.shape[0]}³ celdas (E real = {energia:.3f})", fontsize=11)
    eje.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def main():
    carpeta = CARPETA_RUNS / CASO
    corte, bordes_x, bordes_y, t, ds = leer_corte(ultimo_plotfile(carpeta))
    energia, _, _ = energia_explosion_3d(carpeta, ds)
    r_exacto = radio_choque(t, energia, DENSIDAD_AMBIENTE, GAMMA, GEOMETRIA)
    print(f"{CASO}: t = {t:g}, E real = {energia:.4f}, R exacto = {r_exacto:.4f}, "
          f"densidad máxima en el corte = {corte.max():.3f}")
    ruta = CARPETA_RESULTADOS / "corte_densidad_3d_n128.png"
    figura(corte, bordes_x, bordes_y, r_exacto, energia, ruta)
    print(f"Figura guardada en {ruta}")


if __name__ == "__main__":
    main()
