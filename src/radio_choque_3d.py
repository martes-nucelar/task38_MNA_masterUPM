"""Radio del choque en 3D cartesiano a lo largo de los ejes y de las diagonales (±1,±1,±1).

Uso:
    python src/radio_choque_3d.py

Por qué conos y no cortes de una fila de celdas:
  A lo largo de la diagonal los centros de celda están separados √3·dx. Con un
  choque brusco (una celda con el máximo y la siguiente ya en el ambiente) el
  localizador devuelve siempre el punto medio entre los dos centros, así que el
  radio medido va a saltos de √3·dx (el 4 % de R incluso con dx = 1/256).

Método:
  - Para cada familia de direcciones (los 6 semiejes o las 8 diagonales) se toman
    las celdas cuyo ángulo con alguna de esas direcciones es menor que ANGULO_CONO.
  - Esas celdas se agrupan en anillos de s de anchura dx_min y en cada anillo se
    calcula la media de s y de la densidad (ponderadas por volumen). Como las
    celdas del cono están a distancias s muy variadas, el perfil ya no va a saltos.
  - Sobre ese perfil se aplica radio_choque_umbral (de radio_choque_1d.py).
  - Lo mismo con la exacta promediada en las mismas celdas, para descontar el
    sesgo del localizador (como en radio_choque_2d.py).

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
GEOMETRIA = "esferica"
ANGULO_CONO = np.radians(6.0)
# Banda de s donde se busca el choque, en unidades del radio exacto
# (Castro llega a ir un 40 % por delante en el eje con malla gruesa y t pequeño)
BANDA_S = (0.5, 2.0)

# Vectores unitarios de cada familia de direcciones
DIRECCIONES = {
    "eje": np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
                    dtype=float),
    "diagonal": np.array([[i, j, k] for i in (1, -1) for j in (1, -1) for k in (1, -1)],
                         dtype=float) / np.sqrt(3),
}


# ---------- Funciones puras ----------

def en_cono(celdas, direccion, angulo=ANGULO_CONO, s_min=0.0, s_max=np.inf):
    """Máscara de las celdas a menos de `angulo` de alguna dirección de la familia."""
    posiciones = np.stack([celdas["x"], celdas["y"], celdas["z"]], axis=1)
    s = celdas["s"]
    # coseno del ángulo con cada dirección; basta con que una supere cos(angulo)
    cosenos = posiciones @ DIRECCIONES[direccion].T / np.where(s > 0, s, np.inf)[:, None]
    return (cosenos.max(axis=1) > np.cos(angulo)) & (s >= s_min) & (s <= s_max)


def perfil_cono(celdas, mascara, densidad, ancho_bin):
    """Perfil de densidad en anillos de s (medias ponderadas por volumen) de las celdas elegidas.

    Devuelve (s_medio, densidad_media), ordenados por s. Los anillos vacíos no aparecen.
    """
    s = celdas["s"][mascara]
    q = densidad[mascara]
    volumen = (celdas["dx"] * celdas["dy"] * celdas["dz"])[mascara]
    indice = np.floor(s / ancho_bin).astype(int)
    anillos, inverso = np.unique(indice, return_inverse=True)
    peso = np.bincount(inverso, weights=volumen)
    s_medio = np.bincount(inverso, weights=volumen * s) / peso
    q_medio = np.bincount(inverso, weights=volumen * q) / peso
    return s_medio, q_medio


def radios_por_direccion(celdas, densidad_ambiente, r_referencia, densidad=None,
                         angulo=ANGULO_CONO):
    """Radio del choque en cada familia de direcciones (por defecto con la densidad de Castro).

    r_referencia (el radio exacto) solo fija la banda de s donde se busca el choque.
    """
    if densidad is None:
        densidad = celdas["densidad"]
    ancho = celdas["dx"].min()
    radios = {}
    for d in DIRECCIONES:
        mascara = en_cono(celdas, d, angulo, BANDA_S[0] * r_referencia, BANDA_S[1] * r_referencia)
        s_medio, q_medio = perfil_cono(celdas, mascara, densidad, ancho)
        radios[d] = radio_choque_umbral(s_medio, q_medio, densidad_ambiente)
    return radios


# ---------- Funciones que leen plotfiles ----------

def densidad_exacta_en_conos(celdas, t, energia, r_referencia):
    """Exacta promediada solo en las celdas de los conos (NaN en el resto)."""
    en_conos = np.zeros(len(celdas["s"]), dtype=bool)
    for d in DIRECCIONES:
        en_conos |= en_cono(celdas, d, ANGULO_CONO, BANDA_S[0] * r_referencia,
                            BANDA_S[1] * r_referencia)
    indices = np.where(en_conos)[0]
    sub = {clave: valores[indices] for clave, valores in celdas.items()}
    exacta = exacta_promediada_3d(sub, t, energia, r_max=np.inf)
    densidad = np.full(len(celdas["s"]), np.nan)
    densidad[indices] = exacta["densidad"]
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
        r_exacto = float(radio_choque(t, energia, densidad_ambiente, GAMMA, GEOMETRIA))
        radios = radios_por_direccion(celdas, densidad_ambiente, r_exacto)
        radios_exacta = radios_por_direccion(
            celdas, densidad_ambiente, r_exacto,
            densidad_exacta_en_conos(celdas, t, energia, r_exacto))
        dx = celdas["dx"].min()
        fila = {"caso": nombre, "energia": energia, "dx_min": dx, "t": t, "R_exacto": r_exacto,
                "angulo_cono_grados": np.degrees(ANGULO_CONO)}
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


# ---------- Figura ----------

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
    fig.suptitle(f"Radio del choque 3D en conos de {np.degrees(ANGULO_CONO):g}°: "
                 "ejes frente a diagonales, sin el sesgo del localizador")
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


# ---------- Programa principal ----------

def main():
    filas_por_caso = {nombre: analizar_caso(nombre) for nombre in CASOS
                      if lista_plotfiles(CARPETA_RUNS / nombre)}
    todas = [f for filas in filas_por_caso.values() for f in filas]
    with open(CARPETA_RESULTADOS / "radio_choque_3d.csv", "w", newline="") as fichero:
        escritor = csv.DictWriter(fichero, fieldnames=list(todas[0]))
        escritor.writeheader()
        escritor.writerows(todas)

    print(f"\nRadio del choque 3D en t = 0.01 (conos de {np.degrees(ANGULO_CONO):g}°, "
          "sin el sesgo del localizador):")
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
