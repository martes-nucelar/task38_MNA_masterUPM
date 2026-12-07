"""Convergencia en 2D RZ y comparación con 1D usando un L1 comparable entre dimensiones.

Uso:
    python src/convergencia_2d.py

L1 comparable entre 1D, 2D y 3D
-------------------------------
    L1_rel(q) = Σ |q_i − q̄_ex,i| V_i  /  Σ |q̄_ex,i| V_i ,  sumando solo celdas con s_i <= 1.25 R_ex

  - V_i es el volumen real de la celda (1D esférico: 4π/3 (r_der³ − r_izq³);
    2D RZ: 2π r dr dz; 3D cartesiano: dx dy dz). Así es una media de volumen:
    no depende de la dimensión ni de qué trozo de esfera se simula (la esfera
    entera en 1D, media en 2D, un octante en 3D), porque ese factor aparece
    arriba y abajo y se cancela.
  - Solo contamos la esfera s <= 1.25 R_ex (R_ex = radio exacto del choque):
    delante del choque el error es 0, pero el gas ambiente entraría en el
    denominador y el resultado dependería del tamaño del dominio.
  - q̄_ex,i es la exacta (con la energía real de cada caso) promediada en la celda
    con peso de volumen. En RZ: n×n subpuntos en (r, z) con peso r.
  - Variables: densidad, presión y velocidad radial esférica u_s.

Energía en 2D
-------------
El dominio 2D solo tiene z >= 0 (simetría en z = 0), así que Castro contiene
media esfera, pero calcula e_exp con el volumen de la esfera completa
(Castro/Exec/hydro_tests/Sedov/problem_initialize.H:102). Por eso GAS ENERGY de
grid_diag.out es ≈ E/2, y la energía de la explosión completa es
    E = 2 · (GAS ENERGY(t=0) − p_ambient/(γ−1) · V_dominio).

Unidades: problema adimensional.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # dibuja en fichero, sin abrir ventanas
import matplotlib.pyplot as plt
import numpy as np
import yt
from matplotlib.colors import LogNorm

from comparar_1d import GAMMA, exacta_promediada
from convergencia_1d import (energia_explosion, energias_grid_diag, leer_casos,
                             leer_parametro_inputs, orden_observado)
from ejecutar_casos import CARPETA_RUNS, CONFIGURACION, ultimo_plotfile
from plot_perfil_1d import extraer_perfiles, tiempo_simulacion
from promedio_radial import celdas_rz, perfil_radial
from sedov_exacta import radio_choque, solucion_exacta

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
CARPETA_RESULTADOS = RAIZ_PROYECTO / "results"
CSV_SALIDA = CARPETA_RESULTADOS / "convergencia_2d.csv"

DENSIDAD_AMBIENTE = 1.0
GEOMETRIA = "esferica"
FACTOR_ESFERA = 1.25      # L1 dentro de s <= 1.25 R_exacto
FRACCION_ESFERA_2D = 0.5  # el dominio 2D (z >= 0) contiene media esfera
VARIABLES = ("densidad", "presion", "velocidad")


# ---------- Funciones puras ----------

def l1_relativo_volumen(q, q_exacta, volumen, s, r_choque, factor=FACTOR_ESFERA):
    """L1 relativo ponderado por volumen, solo en las celdas con s <= factor · r_choque."""
    dentro = s <= factor * r_choque
    numerador = np.sum(np.abs(q[dentro] - q_exacta[dentro]) * volumen[dentro])
    denominador = np.sum(np.abs(q_exacta[dentro]) * volumen[dentro])
    return numerador / denominador


def subpuntos_rz(r, z, dr, dz, n_sub=8):
    """n_sub × n_sub puntos medios dentro de cada celda RZ y su peso (= r, por el volumen).

    Devuelve matrices (n_celdas, n_sub²) con r, z de cada subpunto.
    """
    desplazamientos = (np.arange(n_sub) + 0.5) / n_sub - 0.5
    d_r, d_z = np.meshgrid(desplazamientos, desplazamientos, indexing="ij")
    r_sub = r[:, None] + dr[:, None] * d_r.ravel()[None, :]
    z_sub = z[:, None] + dz[:, None] * d_z.ravel()[None, :]
    return r_sub, z_sub


def promedio_celda_rz(funcion_de_s, r, z, dr, dz, n_sub=8):
    """Promedio de volumen de f(s) en cada celda RZ (peso r en cada subpunto)."""
    r_sub, z_sub = subpuntos_rz(r, z, dr, dz, n_sub)
    s_sub = np.sqrt(r_sub**2 + z_sub**2)
    valores = funcion_de_s(s_sub.ravel()).reshape(s_sub.shape)
    return np.sum(valores * r_sub, axis=1) / np.sum(r_sub, axis=1)


def energia_explosion_2d(energia_gas_inicial, p_ambient, gamma, volumen_dominio):
    """Energía de la explosión COMPLETA a partir de la de media esfera (dominio z >= 0)."""
    return energia_explosion(energia_gas_inicial, p_ambient, gamma,
                             volumen_dominio) / FRACCION_ESFERA_2D


# ---------- Exacta promediada en celdas RZ ----------

def exacta_promediada_rz(celdas, t, energia, r_max, n_sub=8, npts=20001):
    """Exacta (densidad, presión, velocidad radial) promediada en las celdas con s <= r_max.

    Fuera de esa esfera no se calcula (no entra en el L1): se devuelve NaN.
    Una sola llamada a ExactPack con todos los subpuntos (más rápido).
    """
    dentro = celdas["s"] <= r_max
    r_sub, z_sub = subpuntos_rz(celdas["r"][dentro], celdas["z"][dentro],
                                celdas["dr"][dentro], celdas["dz"][dentro], n_sub)
    s_sub = np.sqrt(r_sub**2 + z_sub**2)
    sol = solucion_exacta(s_sub.ravel(), t, energia, DENSIDAD_AMBIENTE, GAMMA, GEOMETRIA,
                          npts=npts)
    resultado = {}
    for var in VARIABLES:
        promedio = np.full(len(celdas["s"]), np.nan)
        valores = sol[var].reshape(s_sub.shape)
        promedio[dentro] = np.sum(valores * r_sub, axis=1) / np.sum(r_sub, axis=1)
        resultado[var] = promedio
    return resultado


# ---------- Análisis de los casos ----------

def analizar_caso_2d(caso):
    carpeta = CARPETA_RUNS / caso["caso"]
    inputs = carpeta / CONFIGURACION[2]["inputs"]
    p_ambient = leer_parametro_inputs(inputs, "problem.p_ambient")
    e_inicial, e_final = energias_grid_diag(carpeta / "grid_diag.out")

    yt.set_log_level(40)
    ds = yt.load(str(ultimo_plotfile(carpeta)))
    t = tiempo_simulacion(ds)
    r_max_dom, z_max_dom = ds.domain_right_edge.d[:2]
    volumen_dominio = np.pi * r_max_dom**2 * z_max_dom
    energia = energia_explosion_2d(e_inicial, p_ambient, GAMMA, volumen_dominio)

    celdas = celdas_rz(ds)
    r_choque = float(radio_choque(t, energia, DENSIDAD_AMBIENTE, GAMMA, GEOMETRIA))
    # margen de media diagonal de celda para no dejar fuera celdas que cruzan el corte
    r_max = FACTOR_ESFERA * r_choque + np.sqrt(celdas["dr"].max() ** 2 + celdas["dz"].max() ** 2)
    exacta = exacta_promediada_rz(celdas, t, energia, r_max)
    castro = {"densidad": celdas["densidad"], "presion": celdas["presion"],
              "velocidad": celdas["velocidad_s"]}

    resultado = {
        "dimension": 2, "caso": caso["caso"], "n_cell": caso["n_cell"],
        "max_level": caso["max_level"], "dx_min": celdas["dr"].min(),
        "n_celdas": len(celdas["s"]), "tiempo_ejecucion_s": caso["tiempo_ejecucion_s"],
        "E_gas_inicial": e_inicial, "E_variacion_relativa": (e_final - e_inicial) / e_inicial,
        "E_explosion": energia, "R_exacto": r_choque,
    }
    for var in VARIABLES:
        resultado[f"L1rel_vol_{var}"] = l1_relativo_volumen(
            castro[var], exacta[var], celdas["volumen"], celdas["s"], r_choque)
    resultado["_celdas"] = celdas
    resultado["_exacta"] = exacta
    return resultado


def analizar_caso_1d(caso):
    """La misma métrica para un caso 1D esférico (volumen de cáscara esférica)."""
    carpeta = CARPETA_RUNS / caso["caso"]
    inputs = carpeta / CONFIGURACION[1]["inputs"]
    p_ambient = leer_parametro_inputs(inputs, "problem.p_ambient")
    e_inicial, e_final = energias_grid_diag(carpeta / "grid_diag.out")
    energia = energia_explosion(e_inicial, p_ambient, GAMMA)  # 1D: esfera completa

    yt.set_log_level(40)
    ds = yt.load(str(ultimo_plotfile(carpeta)))
    t = tiempo_simulacion(ds)
    perfiles = extraer_perfiles(ds)
    r_izq = perfiles["radio"] - perfiles["anchura"] / 2
    r_der = perfiles["radio"] + perfiles["anchura"] / 2
    volumen = 4.0 / 3.0 * np.pi * (r_der**3 - r_izq**3)
    exacta = exacta_promediada(perfiles["radio"], perfiles["anchura"], t, energia=energia)
    r_choque = float(radio_choque(t, energia, DENSIDAD_AMBIENTE, GAMMA, GEOMETRIA))

    resultado = {
        "dimension": 1, "caso": caso["caso"], "n_cell": caso["n_cell"],
        "max_level": caso["max_level"], "dx_min": perfiles["anchura"].min(),
        "n_celdas": len(perfiles["radio"]), "tiempo_ejecucion_s": caso["tiempo_ejecucion_s"],
        "E_gas_inicial": e_inicial, "E_variacion_relativa": (e_final - e_inicial) / e_inicial,
        "E_explosion": energia, "R_exacto": r_choque,
    }
    for var in VARIABLES:
        resultado[f"L1rel_vol_{var}"] = l1_relativo_volumen(
            perfiles[var], exacta[var], volumen, perfiles["radio"], r_choque)
    return resultado


def es_serie_a(r):
    return r["max_level"] == 0


def es_serie_b(r):
    return r["n_cell"] == CONFIGURACION[r["dimension"]]["n_base_amr"]


# ---------- Figuras ----------

def figura_convergencia(resultados, ruta):
    """L1 relativo de volumen (densidad) frente a dx_min: 1D y 2D, series A y B."""
    estilos = {(1, "A"): ("o", "tab:blue"), (1, "B"): ("s", "tab:orange"),
               (2, "A"): ("^", "tab:green"), (2, "B"): ("D", "tab:red")}
    fig, eje = plt.subplots(figsize=(6.5, 5))
    for (dimension, serie), (marcador, color) in estilos.items():
        filtro = es_serie_a if serie == "A" else es_serie_b
        datos = sorted([r for r in resultados if r["dimension"] == dimension and filtro(r)],
                       key=lambda r: r["dx_min"])
        nombre = "uniforme" if serie == "A" else "AMR"
        eje.loglog([r["dx_min"] for r in datos], [r["L1rel_vol_densidad"] for r in datos],
                   marcador + "-", color=color, label=f"{dimension}D {nombre} (serie {serie})")
    # Rectas de referencia por el punto más fino de la serie A 2D
    mas_fino = min((r for r in resultados if r["dimension"] == 2 and es_serie_a(r)),
                   key=lambda r: r["dx_min"])
    dx_ref = np.array([mas_fino["dx_min"], 1 / 32])
    for pendiente, estilo in ((1.0, "k--"), (0.5, "k:")):
        eje.loglog(dx_ref, mas_fino["L1rel_vol_densidad"] * (dx_ref / dx_ref[0]) ** pendiente,
                   estilo, linewidth=1, label=f"pendiente {pendiente:g}")
    eje.set_xlabel(r"$\Delta x_{\min}$")
    eje.set_ylabel(r"$L_1$ relativo de volumen de $\rho$ ($s \leq 1.25\,R$)")
    eje.set_title("Sedov esférico, t = 0.01: 1D frente a 2D RZ")
    eje.grid(which="both", alpha=0.3)
    eje.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def figura_mapa_error(resultado, ruta):
    """Mapa 2D de |rho_castro - rho_exacta| para un caso de malla uniforme."""
    celdas, exacta = resultado["_celdas"], resultado["_exacta"]
    dx = celdas["dr"].min()
    i = np.floor(celdas["r"] / dx).astype(int)
    j = np.floor(celdas["z"] / dx).astype(int)
    mapa = np.full((i.max() + 1, j.max() + 1), np.nan)
    mapa[i, j] = np.abs(celdas["densidad"] - exacta["densidad"])

    limite = 1.4 * resultado["R_exacto"]
    n_zoom = int(np.ceil(limite / dx))
    fig, eje = plt.subplots(figsize=(6, 5))
    imagen = eje.imshow(mapa[:n_zoom, :n_zoom].T, origin="lower",
                        extent=(0, n_zoom * dx, 0, n_zoom * dx),
                        norm=LogNorm(vmin=1e-4, vmax=np.nanmax(mapa)), cmap="viridis")
    angulos = np.linspace(0, np.pi / 2, 200)
    eje.plot(resultado["R_exacto"] * np.cos(angulos), resultado["R_exacto"] * np.sin(angulos),
             "r--", linewidth=0.8, label="choque exacto")
    # En blanco: celdas fuera de la zona evaluada (s > 1.25 R) o con error exactamente 0
    fig.colorbar(imagen, label=r"$|\rho_{\rm Castro} - \rho_{\rm exacta}|$")
    eje.set_xlabel(r"$r$ (distancia al eje)")
    eje.set_ylabel(r"$z$ (eje)")
    # Título sobre toda la figura (no solo sobre el eje): así no pisa la barra de colores
    fig.suptitle(f"Error local de la densidad, 2D RZ con {resultado['n_cell']}² celdas, "
                 f"t = 0.01", fontsize=11)
    eje.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def figura_perfil_dispersion(resultado, ruta):
    """Perfil radial de la densidad (media ± dispersión) junto a la exacta."""
    celdas = resultado["_celdas"]
    ancho = celdas["dr"].min()
    perfil = perfil_radial(celdas["s"], celdas["densidad"], celdas["volumen"], ancho)
    s_fino = np.linspace(1e-4, 1.3 * resultado["R_exacto"], 3000)
    exacta = solucion_exacta(s_fino, 0.01, resultado["E_explosion"], DENSIDAD_AMBIENTE, GAMMA,
                             GEOMETRIA, npts=20001)

    fig, ejes = plt.subplots(1, 2, figsize=(11, 4.2))
    for eje, zoom in zip(ejes, ((0, 1.3 * resultado["R_exacto"]),
                                (0.8 * resultado["R_exacto"], 1.1 * resultado["R_exacto"]))):
        eje.plot(s_fino, exacta["densidad"], "k-", linewidth=1, label="exacta (E real)")
        eje.plot(perfil["s_medio"], perfil["media"], ".-", color="tab:blue", markersize=3,
                 linewidth=0.8, label="Castro, media en cada bin")
        eje.fill_between(perfil["s_medio"], perfil["media"] - perfil["dispersion"],
                         perfil["media"] + perfil["dispersion"], color="tab:blue", alpha=0.3,
                         label="± dispersión")
        eje.set_xlim(zoom)
        eje.set_xlabel(r"$s$")
        eje.grid(alpha=0.3)
    ejes[0].set_ylabel(r"$\rho$")
    ejes[0].legend(fontsize=8)
    ejes[1].set_title("zoom en el choque")
    fig.suptitle(f"Promedio radial de la densidad, {resultado['caso']}, t = 0.01")
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


# ---------- Programa principal ----------

def main():
    resultados = [analizar_caso_1d(c) for c in leer_casos(CONFIGURACION[1]["csv"])]
    resultados += [analizar_caso_2d(c) for c in leer_casos(CONFIGURACION[2]["csv"])]

    columnas = [c for c in resultados[-1] if not c.startswith("_")]
    with open(CSV_SALIDA, "w", newline="") as fichero:
        escritor = csv.DictWriter(fichero, fieldnames=columnas, extrasaction="ignore")
        escritor.writeheader()
        escritor.writerows(resultados)

    print(f"L1 relativo de volumen en s <= {FACTOR_ESFERA} R (exacta con la E real de cada caso):")
    print(f"{'caso':16s} {'dx_min':>9s} {'L1 rho':>9s} {'L1 p':>9s} {'L1 u_s':>9s} "
          f"{'E expl':>8s} {'dE/E':>9s} {'t (s)':>7s}")
    for r in resultados:
        print(f"{r['caso']:16s} {r['dx_min']:9.2e} {r['L1rel_vol_densidad']:9.3e} "
              f"{r['L1rel_vol_presion']:9.3e} {r['L1rel_vol_velocidad']:9.3e} "
              f"{r['E_explosion']:8.4f} {r['E_variacion_relativa']:9.1e} "
              f"{r['tiempo_ejecucion_s']:7.2f}")

    print("\nOrden observado (serie A, de grueso a fino):")
    for dimension in (1, 2):
        serie = sorted([r for r in resultados if r["dimension"] == dimension and es_serie_a(r)],
                       key=lambda r: -r["dx_min"])
        for var in VARIABLES:
            ordenes = orden_observado([r["dx_min"] for r in serie],
                                      [r[f"L1rel_vol_{var}"] for r in serie])
            print(f"  {dimension}D {var:10s} " + "  ".join(f"{p:5.2f}" for p in ordenes))

    figura_convergencia(resultados, CARPETA_RESULTADOS / "convergencia_1d_2d.png")
    mas_fino = next(r for r in resultados if r["caso"] == "2d_rz_n256_L0")
    figura_mapa_error(mas_fino, CARPETA_RESULTADOS / "mapa_error_densidad_2d_n256.png")
    figura_perfil_dispersion(mas_fino, CARPETA_RESULTADOS / "perfil_radial_densidad_2d_n256.png")
    print(f"\nCSV y figuras guardados en {CARPETA_RESULTADOS}")


if __name__ == "__main__":
    main()
