"""Radio del choque R(t) en las simulaciones 1D esféricas, con un localizador preciso.

Uso:
    python src/radio_choque_1d.py

Localizador:
    El máximo de densidad solo da el radio con un error de ~1 celda. Aquí usamos
    el radio MÁS EXTERIOR donde la densidad cruza el valor intermedio entre la
    densidad ambiente y el máximo, interpolando linealmente entre las dos
    celdas vecinas a ambos lados del cruce.

Para los casos n256_L0, n1024_L0 y n32_L3, en todos sus plotfiles (uno cada ~0.001):
    - R de Castro con el localizador,
    - R exacto en ese t con la energía real del caso (ver convergencia_1d.py),
    - el mismo localizador aplicado a la exacta promediada en las mismas celdas
      (sirve para separar el sesgo del propio localizador del error de Castro).
Ajusta log R frente a log t (t >= 0.002) y da el exponente (esperado 2/5).
Guarda results/radio_choque_1d.csv y dos figuras en results/.

Unidades: problema adimensional.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # dibuja en fichero, sin abrir ventanas
import matplotlib.pyplot as plt
import numpy as np
import yt
from scipy.stats import linregress

from comparar_1d import GAMMA, exacta_promediada
from convergencia_1d import energia_explosion, energias_grid_diag, leer_parametro_inputs
from ejecutar_casos import CARPETA_RUNS, INPUTS, lista_plotfiles
from plot_perfil_1d import extraer_perfiles, tiempo_simulacion
from sedov_exacta import radio_choque

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
CARPETA_RESULTADOS = RAIZ_PROYECTO / "results"
CASOS = ("1d_sph_n256_L0", "1d_sph_n1024_L0", "1d_sph_n32_L3")
T_MIN_AJUSTE = 0.002   # se descarta el arranque (la explosión empieza con tamaño finito)
GEOMETRIA = "esferica"


def radio_choque_umbral(radio, densidad, densidad_ambiente):
    """Radio más exterior donde la densidad cruza (densidad_ambiente + máximo) / 2.

    Busca la última pareja de celdas vecinas (i, i+1) con rho_i >= umbral > rho_{i+1}
    e interpola linealmente entre ellas:
        R = r_i + (umbral - rho_i) * (r_{i+1} - r_i) / (rho_{i+1} - rho_i)
    `radio` debe estar ordenado de menor a mayor; las celdas pueden tener
    anchuras distintas (AMR).
    """
    umbral = 0.5 * (densidad_ambiente + densidad.max())
    cruces = np.where((densidad[:-1] >= umbral) & (densidad[1:] < umbral))[0]
    if len(cruces) == 0:
        raise ValueError("La densidad no cruza el umbral: no se encuentra el choque")
    i = cruces[-1]  # el cruce más exterior
    return radio[i] + (umbral - densidad[i]) * (radio[i + 1] - radio[i]) / (densidad[i + 1] - densidad[i])


def ajuste_potencia(t, radio):
    """Ajusta log R = a + b log t. Devuelve (exponente b, su error típico, coeficiente e^a)."""
    ajuste = linregress(np.log(t), np.log(radio))
    return ajuste.slope, ajuste.stderr, np.exp(ajuste.intercept)


def analizar_caso(nombre):
    """R(t) de Castro, del localizador sobre la exacta y exacto, para un caso."""
    carpeta = CARPETA_RUNS / nombre
    densidad_ambiente = leer_parametro_inputs(carpeta / INPUTS, "problem.dens_ambient")
    p_ambient = leer_parametro_inputs(carpeta / INPUTS, "problem.p_ambient")
    e_inicial, _ = energias_grid_diag(carpeta / "grid_diag.out")
    energia = energia_explosion(e_inicial, p_ambient, GAMMA)

    yt.set_log_level(40)
    filas = []
    for plotfile in lista_plotfiles(carpeta):
        ds = yt.load(str(plotfile))
        t = tiempo_simulacion(ds)
        if t <= 0:
            continue  # en t = 0 aún no hay choque
        perfiles = extraer_perfiles(ds)
        r_castro = radio_choque_umbral(perfiles["radio"], perfiles["densidad"], densidad_ambiente)
        exacta = exacta_promediada(perfiles["radio"], perfiles["anchura"], t, energia=energia)
        r_localizador_exacta = radio_choque_umbral(perfiles["radio"], exacta["densidad"],
                                                   densidad_ambiente)
        r_exacto = float(radio_choque(t, energia, densidad_ambiente, GAMMA, GEOMETRIA))
        filas.append({
            "caso": nombre,
            "energia": energia,
            "dx_min": perfiles["anchura"].min(),
            "t": t,
            "R_castro": r_castro,
            "R_localizador_exacta": r_localizador_exacta,
            "R_exacto": r_exacto,
            "error_relativo": (r_castro - r_exacto) / r_exacto,
            "error_relativo_localizador_exacta": (r_localizador_exacta - r_exacto) / r_exacto,
            "error_en_celdas": (r_castro - r_exacto) / perfiles["anchura"].min(),
        })
    return filas


def escribir_csv(filas, ruta):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, "w", newline="") as fichero:
        escritor = csv.DictWriter(fichero, fieldnames=list(filas[0]))
        escritor.writeheader()
        escritor.writerows(filas)


def figuras(filas_por_caso, carpeta):
    """R(t) de Castro y exacto, y error relativo frente a t."""
    marcadores = {"1d_sph_n256_L0": "o", "1d_sph_n1024_L0": "^", "1d_sph_n32_L3": "s"}

    # R(t)
    fig, eje = plt.subplots(figsize=(6.5, 5))
    energias_dibujadas = []
    t_fino = np.linspace(0.0005, 0.0105, 300)
    for nombre, filas in filas_por_caso.items():
        energia = filas[0]["energia"]
        if not any(np.isclose(energia, e) for e in energias_dibujadas):
            # Los casos con la misma energía comparten la misma exacta
            energias_dibujadas.append(energia)
            eje.plot(t_fino, radio_choque(t_fino, energia, 1.0, GAMMA, GEOMETRIA), "-",
                     linewidth=1, color="black" if len(energias_dibujadas) == 1 else "gray",
                     label=f"exacta, E = {energia:.4f}")
        eje.plot([f["t"] for f in filas], [f["R_castro"] for f in filas],
                 marcadores[nombre], markerfacecolor="none",
                 label=f"Castro {nombre.replace('1d_sph_', '')} (E = {energia:.4f})")
    eje.set_xlabel(r"$t$")
    eje.set_ylabel(r"$R$")
    eje.set_title("Radio del choque, Sedov 1D esférico")
    eje.grid(alpha=0.3)
    eje.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(carpeta / "radio_choque_1d.png", dpi=150)
    plt.close(fig)

    # Error relativo
    fig, eje = plt.subplots(figsize=(6.5, 5))
    for nombre, filas in filas_por_caso.items():
        linea, = eje.plot([f["t"] for f in filas], [f["error_relativo"] for f in filas],
                          marcadores[nombre] + "-", label=f"Castro {nombre.replace('1d_sph_', '')}")
        eje.plot([f["t"] for f in filas], [f["error_relativo_localizador_exacta"] for f in filas],
                 ":", color=linea.get_color(), linewidth=1,
                 label=f"localizador sobre la exacta promediada ({nombre.replace('1d_sph_', '')})")
    eje.axhline(0, color="black", linewidth=0.8)
    eje.axvline(T_MIN_AJUSTE, color="gray", linestyle="--", linewidth=0.8)
    eje.set_xlabel(r"$t$")
    eje.set_ylabel(r"$(R_{\rm Castro} - R_{\rm exacto}) / R_{\rm exacto}$")
    eje.set_title("Error relativo del radio del choque (exacta con E real)")
    eje.grid(alpha=0.3)
    eje.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(carpeta / "error_radio_choque_1d.png", dpi=150)
    plt.close(fig)


def main():
    filas_por_caso = {nombre: analizar_caso(nombre) for nombre in CASOS}
    todas = [fila for filas in filas_por_caso.values() for fila in filas]
    escribir_csv(todas, CARPETA_RESULTADOS / "radio_choque_1d.csv")

    print(f"Ajuste log R = log C + b log t con t >= {T_MIN_AJUSTE} (esperado b = 0.4):")
    for nombre, filas in filas_por_caso.items():
        usar = [f for f in filas if f["t"] >= T_MIN_AJUSTE]
        b, error_b, _ = ajuste_potencia([f["t"] for f in usar], [f["R_castro"] for f in usar])
        b_ex, error_b_ex, _ = ajuste_potencia([f["t"] for f in usar],
                                              [f["R_localizador_exacta"] for f in usar])
        print(f"  {nombre:16s} Castro: b = {b:.4f} ± {error_b:.4f}   "
              f"(localizador sobre la exacta: {b_ex:.4f} ± {error_b_ex:.4f}; {len(usar)} puntos)")

    print("\nError del radio en t = 0.01:")
    for nombre, filas in filas_por_caso.items():
        f = filas[-1]
        print(f"  {nombre:16s} R_castro = {f['R_castro']:.5f}  R_exacto = {f['R_exacto']:.5f}  "
              f"error rel = {f['error_relativo']:+.2e} ({f['error_en_celdas']:+.2f} celdas finas)  "
              f"localizador sobre la exacta: {f['error_relativo_localizador_exacta']:+.2e}")

    figuras(filas_por_caso, CARPETA_RESULTADOS)
    print(f"\nCSV y figuras guardados en {CARPETA_RESULTADOS}")


if __name__ == "__main__":
    main()
