"""Radio del choque en 2D RZ por direcciones: eje, ecuador y diagonal a 45°.

Uso:
    python src/radio_choque_2d.py

Si Castro conservara la simetría esférica, el choque estaría a la misma
distancia del centro en todas las direcciones. Tomamos tres cortes de celdas:
  - eje (z):          celdas pegadas al eje, r = dr/2, ordenadas por z;
  - ecuador (r):      celdas pegadas al plano z = 0, z = dz/2, ordenadas por r;
  - diagonal (45°):   celdas con r = z. Con celdas cuadradas y la malla empezando
                      en (0, 0), la recta z = r pasa justo por sus centros (también
                      con AMR). Es la dirección peor alineada con la malla.
En cada corte localizamos el choque con radio_choque_umbral (de radio_choque_1d.py)
usando la distancia al centro s = sqrt(r² + z²) de cada celda.

Ojo con el eje: en RZ el eje r = 0 es una frontera especial (el volumen de las
celdas tiende a 0) y es donde suelen aparecer artefactos numéricos.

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
from convergencia_1d import energias_grid_diag, leer_parametro_inputs
from convergencia_2d import energia_explosion_2d, exacta_promediada_rz
from ejecutar_casos import CARPETA_RUNS, CONFIGURACION, lista_plotfiles
from plot_perfil_1d import tiempo_simulacion
from promedio_radial import celdas_rz
from radio_choque_1d import radio_choque_umbral
from sedov_exacta import radio_choque

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
CARPETA_RESULTADOS = RAIZ_PROYECTO / "results"
CASOS = ("2d_rz_n64_L0", "2d_rz_n256_L0", "2d_rz_n16_L3")
DIRECCIONES = ("eje", "ecuador", "diagonal")
GEOMETRIA = "esferica"


def corte(celdas, direccion):
    """Índices de las celdas de un corte, ordenados por distancia al centro."""
    tolerancia = 1e-9 * celdas["dr"].min()
    if direccion == "eje":
        en_corte = np.abs(celdas["r"] - celdas["dr"] / 2) < tolerancia
    elif direccion == "ecuador":
        en_corte = np.abs(celdas["z"] - celdas["dz"] / 2) < tolerancia
    elif direccion == "diagonal":
        en_corte = np.abs(celdas["r"] - celdas["z"]) < tolerancia
    else:
        raise ValueError(f"Dirección desconocida: {direccion}")
    indices = np.where(en_corte)[0]
    return indices[np.argsort(celdas["s"][indices])]


def radios_por_direccion(celdas, densidad_ambiente, densidad=None):
    """Radio del choque en cada dirección (distancia al centro s).

    Por defecto usa la densidad de Castro; con `densidad` se puede pasar otra
    (p. ej. la exacta promediada en las mismas celdas).
    """
    if densidad is None:
        densidad = celdas["densidad"]
    radios = {}
    for direccion in DIRECCIONES:
        indices = corte(celdas, direccion)
        radios[direccion] = radio_choque_umbral(celdas["s"][indices], densidad[indices],
                                                densidad_ambiente)
    return radios


def densidad_exacta_en_cortes(celdas, t, energia):
    """Exacta promediada en las celdas de los tres cortes (NaN en el resto).

    Solo calculamos las celdas de los cortes: es lo único que necesita el
    localizador y es mucho más rápido que toda la malla.
    """
    en_cortes = np.unique(np.concatenate([corte(celdas, d) for d in DIRECCIONES]))
    sub = {clave: valores[en_cortes] for clave, valores in celdas.items()}
    exacta = exacta_promediada_rz(sub, t, energia, r_max=np.inf)
    densidad = np.full(len(celdas["s"]), np.nan)
    densidad[en_cortes] = exacta["densidad"]
    return densidad


def analizar_caso(nombre):
    carpeta = CARPETA_RUNS / nombre
    inputs = carpeta / CONFIGURACION[2]["inputs"]
    densidad_ambiente = leer_parametro_inputs(inputs, "problem.dens_ambient")
    p_ambient = leer_parametro_inputs(inputs, "problem.p_ambient")
    e_inicial, _ = energias_grid_diag(carpeta / "grid_diag.out")

    yt.set_log_level(40)
    filas = []
    energia = None
    for plotfile in lista_plotfiles(carpeta):
        ds = yt.load(str(plotfile))
        t = tiempo_simulacion(ds)
        if energia is None:
            r_max, z_max = ds.domain_right_edge.d[:2]
            energia = energia_explosion_2d(e_inicial, p_ambient, GAMMA, np.pi * r_max**2 * z_max)
        if t <= 0:
            continue  # en t = 0 aún no hay choque
        celdas = celdas_rz(ds)
        radios = radios_por_direccion(celdas, densidad_ambiente)
        # El mismo localizador sobre la exacta promediada en las mismas celdas:
        # su desviación respecto a R_exacto es el sesgo del propio localizador
        # en esa dirección (depende de cómo caen las celdas respecto al choque).
        radios_loc_exacta = radios_por_direccion(
            celdas, densidad_ambiente, densidad_exacta_en_cortes(celdas, t, energia))
        r_exacto = float(radio_choque(t, energia, densidad_ambiente, GAMMA, GEOMETRIA))
        fila = {"caso": nombre, "energia": energia, "dx_min": celdas["dr"].min(), "t": t,
                "R_exacto": r_exacto}
        for direccion in DIRECCIONES:
            fila[f"R_{direccion}"] = radios[direccion]
            fila[f"error_rel_{direccion}"] = (radios[direccion] - r_exacto) / r_exacto
            fila[f"R_loc_exacta_{direccion}"] = radios_loc_exacta[direccion]
            fila[f"sesgo_rel_{direccion}"] = (radios_loc_exacta[direccion] - r_exacto) / r_exacto
            # Error de Castro descontando el sesgo del localizador (misma dirección, mismas celdas)
            fila[f"error_neto_rel_{direccion}"] = (
                (radios[direccion] - radios_loc_exacta[direccion]) / r_exacto)
        # Anisotropía: diferencia entre direcciones, relativa al radio exacto
        fila["anisotropia_eje_ecuador"] = (radios["eje"] - radios["ecuador"]) / r_exacto
        fila["anisotropia_diagonal_ecuador"] = (radios["diagonal"] - radios["ecuador"]) / r_exacto
        fila["anisotropia_en_celdas"] = (radios["eje"] - radios["ecuador"]) / celdas["dr"].min()
        # Las mismas anisotropías, ya sin el sesgo del localizador
        fila["anisotropia_neta_eje_ecuador"] = (fila["error_neto_rel_eje"]
                                                - fila["error_neto_rel_ecuador"])
        fila["anisotropia_neta_diagonal_ecuador"] = (fila["error_neto_rel_diagonal"]
                                                     - fila["error_neto_rel_ecuador"])
        filas.append(fila)
    return filas


def figuras(filas_por_caso, carpeta):
    colores = {"eje": "tab:red", "ecuador": "tab:blue", "diagonal": "tab:green"}

    # Error relativo de cada dirección, un panel por caso
    fig, ejes = plt.subplots(1, len(filas_por_caso), figsize=(4.5 * len(filas_por_caso), 4),
                             sharey=True)
    for eje, (nombre, filas) in zip(ejes, filas_por_caso.items()):
        t = [f["t"] for f in filas]
        for direccion in DIRECCIONES:
            eje.plot(t, [f[f"error_rel_{direccion}"] for f in filas], "o-", markersize=3,
                     color=colores[direccion], label=direccion)
        eje.axhline(0, color="black", linewidth=0.8)
        eje.set_title(f"{nombre.replace('2d_rz_', '')} (dx = {filas[0]['dx_min']:.2g})")
        eje.set_xlabel(r"$t$")
        eje.grid(alpha=0.3)
    ejes[0].set_ylabel(r"$(R_{\rm dir} - R_{\rm exacto}) / R_{\rm exacto}$")
    ejes[0].legend(fontsize=8)
    fig.suptitle("Radio del choque por direcciones (2D RZ, exacta con E real)")
    fig.tight_layout()
    fig.savefig(carpeta / "radio_choque_2d_direcciones.png", dpi=150)
    plt.close(fig)

    # Error neto (sin el sesgo del localizador) y sesgo del localizador, un panel por caso
    fig, ejes = plt.subplots(1, len(filas_por_caso), figsize=(4.5 * len(filas_por_caso), 4),
                             sharey=True)
    for eje, (nombre, filas) in zip(ejes, filas_por_caso.items()):
        t = [f["t"] for f in filas]
        for direccion in DIRECCIONES:
            eje.plot(t, [f[f"error_neto_rel_{direccion}"] for f in filas], "o-", markersize=3,
                     color=colores[direccion], label=f"{direccion}: Castro − localizador(exacta)")
            eje.plot(t, [f[f"sesgo_rel_{direccion}"] for f in filas], ":", linewidth=1,
                     color=colores[direccion], label=f"{direccion}: sesgo del localizador")
        eje.axhline(0, color="black", linewidth=0.8)
        eje.set_title(f"{nombre.replace('2d_rz_', '')} (dx = {filas[0]['dx_min']:.2g})")
        eje.set_xlabel(r"$t$")
        eje.grid(alpha=0.3)
    ejes[0].set_ylabel(r"$\Delta R / R_{\rm exacto}$")
    ejes[0].legend(fontsize=6)
    fig.suptitle("Radio del choque por direcciones, descontando el sesgo del localizador")
    fig.tight_layout()
    fig.savefig(carpeta / "radio_choque_2d_direcciones_neto.png", dpi=150)
    plt.close(fig)

    # Anisotropía frente a t
    fig, eje = plt.subplots(figsize=(6.5, 4.5))
    for nombre, filas in filas_por_caso.items():
        t = [f["t"] for f in filas]
        linea, = eje.plot(t, [f["anisotropia_eje_ecuador"] for f in filas], "o-", markersize=3,
                          label=f"{nombre.replace('2d_rz_', '')}: eje − ecuador")
        eje.plot(t, [f["anisotropia_diagonal_ecuador"] for f in filas], "s:", markersize=3,
                 color=linea.get_color(), label=f"{nombre.replace('2d_rz_', '')}: diagonal − ecuador")
    eje.axhline(0, color="black", linewidth=0.8)
    eje.set_xlabel(r"$t$")
    eje.set_ylabel(r"$\Delta R / R_{\rm exacto}$")
    eje.set_title("Ruptura de la simetría esférica en 2D RZ")
    eje.grid(alpha=0.3)
    eje.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(carpeta / "anisotropia_choque_2d.png", dpi=150)
    plt.close(fig)


def main():
    filas_por_caso = {nombre: analizar_caso(nombre) for nombre in CASOS}
    todas = [f for filas in filas_por_caso.values() for f in filas]
    with open(CARPETA_RESULTADOS / "radio_choque_2d.csv", "w", newline="") as fichero:
        escritor = csv.DictWriter(fichero, fieldnames=list(todas[0]))
        escritor.writeheader()
        escritor.writerows(todas)

    print("Radio del choque por direcciones en t = 0.01 (error relativo frente a la exacta):")
    for nombre, filas in filas_por_caso.items():
        f = filas[-1]
        print(f"  {nombre:14s} R_exacto = {f['R_exacto']:.5f}  " + "  ".join(
            f"{d}: {f[f'R_{d}']:.5f} ({f[f'error_rel_{d}']:+.2%})" for d in DIRECCIONES))
        print(f"  {'':14s} anisotropía eje − ecuador = {f['anisotropia_eje_ecuador']:+.2%} "
              f"({f['anisotropia_en_celdas']:+.2f} celdas finas), "
              f"diagonal − ecuador = {f['anisotropia_diagonal_ecuador']:+.2%}")
        print(f"  {'':14s} sesgo del localizador:      " + "  ".join(
            f"{d}: {f[f'sesgo_rel_{d}']:+.2%}" for d in DIRECCIONES))
        print(f"  {'':14s} error neto de Castro:       " + "  ".join(
            f"{d}: {f[f'error_neto_rel_{d}']:+.2%}" for d in DIRECCIONES))
        print(f"  {'':14s} anisotropía neta: eje − ecuador = "
              f"{f['anisotropia_neta_eje_ecuador']:+.2%}, diagonal − ecuador = "
              f"{f['anisotropia_neta_diagonal_ecuador']:+.2%}")

    figuras(filas_por_caso, CARPETA_RESULTADOS)
    print(f"\nCSV y figuras guardados en {CARPETA_RESULTADOS}")


if __name__ == "__main__":
    main()
