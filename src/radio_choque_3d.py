"""Radio del choque en 3D cartesiano a lo largo de un eje y de la diagonal (1,1,1).

Uso:
    python src/radio_choque_3d.py

Cortes (coordenadas medidas desde el centro de la explosión, que cae en una
esquina de celda porque n_cell es par):
  - eje +x:          celdas con y = dy/2 y z = dz/2, x > 0 (las más cercanas al eje);
  - diagonal (1,1,1): celdas con x = y = z > 0. Con celdas cúbicas la diagonal
                      pasa justo por sus centros (también con AMR). Es la
                      dirección peor alineada con la malla.
En cada corte: radio_choque_umbral (de radio_choque_1d.py) sobre la densidad
frente a s, y el mismo localizador sobre la exacta promediada en las mismas
celdas, para descontar su sesgo (como en radio_choque_2d.py).

Unidades: problema adimensional.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # dibuja en fichero, sin abrir ventanas
import matplotlib.pyplot as plt
import numpy as np
import yt

from comparar_1d import GAMMA
from convergencia_1d import leer_parametro_inputs
from convergencia_3d import energia_explosion_3d, exacta_promediada_3d
from ejecutar_casos import CARPETA_RUNS, CONFIGURACION, lista_plotfiles
from plot_perfil_1d import tiempo_simulacion
from promedio_radial import celdas_cartesianas
from radio_choque_1d import radio_choque_umbral
from sedov_exacta import radio_choque

CARPETA_RESULTADOS = Path(__file__).resolve().parent.parent / "results"
CASOS = ("3d_xyz_n64_L0", "3d_xyz_n128_L0", "3d_xyz_n16_L3")
DIRECCIONES = ("eje", "diagonal")
GEOMETRIA = "esferica"


def corte(celdas, direccion):
    """Índices de las celdas de un corte, ordenados por distancia al centro."""
    tolerancia = 1e-9 * celdas["dx"].min()
    if direccion == "eje":
        en_corte = ((np.abs(celdas["y"] - celdas["dy"] / 2) < tolerancia)
                    & (np.abs(celdas["z"] - celdas["dz"] / 2) < tolerancia) & (celdas["x"] > 0))
    elif direccion == "diagonal":
        en_corte = ((np.abs(celdas["x"] - celdas["y"]) < tolerancia)
                    & (np.abs(celdas["x"] - celdas["z"]) < tolerancia) & (celdas["x"] > 0))
    else:
        raise ValueError(f"Dirección desconocida: {direccion}")
    indices = np.where(en_corte)[0]
    return indices[np.argsort(celdas["s"][indices])]


def radios_por_direccion(celdas, densidad_ambiente, densidad=None):
    """Radio del choque en cada dirección (por defecto con la densidad de Castro)."""
    if densidad is None:
        densidad = celdas["densidad"]
    return {d: radio_choque_umbral(celdas["s"][corte(celdas, d)], densidad[corte(celdas, d)],
                                   densidad_ambiente) for d in DIRECCIONES}


def densidad_exacta_en_cortes(celdas, t, energia):
    """Exacta promediada solo en las celdas de los cortes (NaN en el resto)."""
    en_cortes = np.unique(np.concatenate([corte(celdas, d) for d in DIRECCIONES]))
    sub = {clave: valores[en_cortes] for clave, valores in celdas.items()}
    exacta = exacta_promediada_3d(sub, t, energia, r_max=np.inf)
    densidad = np.full(len(celdas["s"]), np.nan)
    densidad[en_cortes] = exacta["densidad"]
    return densidad


def analizar_caso(nombre):
    carpeta = CARPETA_RUNS / nombre
    densidad_ambiente = leer_parametro_inputs(carpeta / CONFIGURACION[3]["inputs"],
                                              "problem.dens_ambient")
    yt.set_log_level(40)
    filas = []
    energia = None
    for plotfile in lista_plotfiles(carpeta):
        ds = yt.load(str(plotfile))
        t = tiempo_simulacion(ds)
        if energia is None:
            energia, _, _ = energia_explosion_3d(carpeta, ds)
        if t <= 0:
            continue  # en t = 0 aún no hay choque
        celdas = celdas_cartesianas(ds)
        radios = radios_por_direccion(celdas, densidad_ambiente)
        radios_exacta = radios_por_direccion(celdas, densidad_ambiente,
                                             densidad_exacta_en_cortes(celdas, t, energia))
        r_exacto = float(radio_choque(t, energia, densidad_ambiente, GAMMA, GEOMETRIA))
        dx = celdas["dx"].min()
        fila = {"caso": nombre, "energia": energia, "dx_min": dx, "t": t, "R_exacto": r_exacto}
        for d in DIRECCIONES:
            fila[f"R_{d}"] = radios[d]
            fila[f"R_loc_exacta_{d}"] = radios_exacta[d]
            fila[f"sesgo_rel_{d}"] = (radios_exacta[d] - r_exacto) / r_exacto
            # Error de Castro descontando el sesgo del localizador
            fila[f"error_neto_rel_{d}"] = (radios[d] - radios_exacta[d]) / r_exacto
            fila[f"adelanto_celdas_{d}"] = (radios[d] - radios_exacta[d]) / dx
        fila["anisotropia_neta_diagonal_eje"] = (fila["error_neto_rel_diagonal"]
                                                 - fila["error_neto_rel_eje"])
        filas.append(fila)
        print(f"  {nombre} t = {t:.4f}: eje {fila['adelanto_celdas_eje']:+.2f} celdas, "
              f"diagonal {fila['adelanto_celdas_diagonal']:+.2f} celdas", flush=True)
    return filas


def figura(filas_por_caso, ruta):
    colores = {"eje": "tab:blue", "diagonal": "tab:green"}
    fig, ejes = plt.subplots(1, len(filas_por_caso), figsize=(4.5 * len(filas_por_caso), 4),
                             sharey=True)
    for eje, (nombre, filas) in zip(np.atleast_1d(ejes), filas_por_caso.items()):
        t = [f["t"] for f in filas]
        for d in DIRECCIONES:
            eje.plot(t, [f[f"error_neto_rel_{d}"] for f in filas], "o-", markersize=3,
                     color=colores[d], label=f"{d}: Castro − localizador(exacta)")
            eje.plot(t, [f[f"sesgo_rel_{d}"] for f in filas], ":", linewidth=1,
                     color=colores[d], label=f"{d}: sesgo del localizador")
        eje.axhline(0, color="black", linewidth=0.8)
        eje.set_title(f"{nombre.replace('3d_xyz_', '')} (dx = {filas[0]['dx_min']:.2g})")
        eje.set_xlabel(r"$t$")
        eje.grid(alpha=0.3)
    np.atleast_1d(ejes)[0].set_ylabel(r"$\Delta R / R_{\rm exacto}$")
    np.atleast_1d(ejes)[0].legend(fontsize=6)
    fig.suptitle("Radio del choque 3D: eje frente a diagonal (1,1,1), sin el sesgo del localizador")
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def main():
    filas_por_caso = {nombre: analizar_caso(nombre) for nombre in CASOS
                      if lista_plotfiles(CARPETA_RUNS / nombre)}
    todas = [f for filas in filas_por_caso.values() for f in filas]
    with open(CARPETA_RESULTADOS / "radio_choque_3d.csv", "w", newline="") as fichero:
        escritor = csv.DictWriter(fichero, fieldnames=list(todas[0]))
        escritor.writeheader()
        escritor.writerows(todas)

    print("\nRadio del choque 3D en t = 0.01 (sin el sesgo del localizador):")
    for nombre, filas in filas_por_caso.items():
        f = filas[-1]
        print(f"  {nombre:16s} R_exacto = {f['R_exacto']:.5f}  "
              f"eje: {f['error_neto_rel_eje']:+.2%} ({f['adelanto_celdas_eje']:+.2f} celdas)  "
              f"diagonal: {f['error_neto_rel_diagonal']:+.2%} "
              f"({f['adelanto_celdas_diagonal']:+.2f} celdas)  "
              f"diagonal − eje = {f['anisotropia_neta_diagonal_eje']:+.2%}  "
              f"sesgo loc.: {f['sesgo_rel_eje']:+.2%} / {f['sesgo_rel_diagonal']:+.2%}")
    figura(filas_por_caso, CARPETA_RESULTADOS / "radio_choque_3d.png")
    print(f"\nCSV y figura guardados en {CARPETA_RESULTADOS}")


if __name__ == "__main__":
    main()
