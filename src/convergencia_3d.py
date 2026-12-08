"""Convergencia en 3D cartesiano y comparación con 1D y 2D (L1 relativo de volumen).

Uso:
    python src/convergencia_3d.py

Usa la misma métrica que convergencia_2d.py (ver su explicación):
    L1_rel(q) = Σ |q_i − q̄_ex,i| V_i / Σ |q̄_ex,i| V_i ,  celdas con s_i <= 1.25 R_ex
En 3D: V_i = dx·dy·dz y la exacta se promedia en cada cubo con n³ subpuntos
(todos con el mismo peso, porque en cartesianas el volumen no depende de la posición).

Energía: el dominio 3D [0.25, 0.75]³ contiene la esfera entera, así que GAS ENERGY
de grid_diag.out ya es la energía completa:
    E = GAS ENERGY(t=0) − p_ambient/(γ−1) · V_dominio.

Memoria: en n128 hay ~6.5e5 celdas dentro de la esfera del L1 y 64 subpuntos por
celda (4e7 puntos). Para no gastar varios GB, la exacta se calcula por bloques.

Unidades: problema adimensional.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # dibuja en fichero, sin abrir ventanas
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
import yt

from comparar_1d import GAMMA
from convergencia_1d import (energia_explosion, energias_grid_diag, leer_casos,
                             leer_parametro_inputs, orden_observado)
from convergencia_2d import l1_relativo_volumen
from ejecutar_casos import CARPETA_RUNS, CONFIGURACION, ultimo_plotfile
from plot_perfil_1d import tiempo_simulacion
from promedio_radial import celdas_cartesianas, perfil_radial
from sedov_exacta import radio_choque, solucion_exacta

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
CARPETA_RESULTADOS = RAIZ_PROYECTO / "results"
DENSIDAD_AMBIENTE = 1.0
GEOMETRIA = "esferica"
FACTOR_ESFERA = 1.25
VARIABLES = ("densidad", "presion", "velocidad")
CELDAS_POR_BLOQUE = 100_000
DX_ZONA_FINA = 1 / 128  # los triángulos de pendiente de la figura van en dx <= DX_ZONA_FINA
# Triángulos de pendiente: (pendiente, dx de la esquina izquierda), en el hueco bajo los datos
TRIANGULOS_PENDIENTE = ((0.5, 2.2e-3), (1.0, 4.2e-3))
FACTOR_TRIANGULO = 1.5  # anchura del triángulo: de dx a 1.5·dx


# ---------- Funciones puras ----------

def desplazamientos_subpuntos(n_sub):
    """Posiciones relativas (entre -1/2 y 1/2) de los n_sub³ subpuntos de un cubo."""
    d = (np.arange(n_sub) + 0.5) / n_sub - 0.5
    a, b, c = np.meshgrid(d, d, d, indexing="ij")
    return a.ravel(), b.ravel(), c.ravel()


def promedio_celda_3d(funcion_de_s, x, y, z, dx, n_sub=4):
    """Promedio de f(s) en cada cubo (centro x, y, z relativo a la explosión; lado dx)."""
    a, b, c = desplazamientos_subpuntos(n_sub)
    xs = x[:, None] + dx[:, None] * a[None, :]
    ys = y[:, None] + dx[:, None] * b[None, :]
    zs = z[:, None] + dx[:, None] * c[None, :]
    s = np.sqrt(xs**2 + ys**2 + zs**2)
    return funcion_de_s(s.ravel()).reshape(s.shape).mean(axis=1)


def vertices_triangulo_pendiente(x0, y0, factor, pendiente):
    """Vértices (x, y) de un triángulo de pendiente para una figura log-log.

    Esquina izquierda en (x0, y0); el cateto horizontal va hasta factor·x0 y el
    vertical sube hasta y0·factor**pendiente. En escala log-log la hipotenusa
    tiene exactamente esa pendiente.
    """
    x1 = x0 * factor
    return np.array([x0, x1, x1]), np.array([y0, y0, y0 * factor**pendiente])


# ---------- Exacta promediada (por bloques) ----------

def exacta_promediada_3d(celdas, t, energia, r_max, n_sub=4, npts=20001):
    """Exacta (densidad, presión, velocidad radial) promediada en los cubos con s <= r_max.

    Fuera de esa esfera se devuelve NaN (no entra en el L1). Se calcula por
    bloques de CELDAS_POR_BLOQUE celdas para limitar la memoria.
    """
    dentro = np.where(celdas["s"] <= r_max)[0]
    resultado = {var: np.full(len(celdas["s"]), np.nan) for var in VARIABLES}
    for inicio in range(0, len(dentro), CELDAS_POR_BLOQUE):
        indices = dentro[inicio:inicio + CELDAS_POR_BLOQUE]
        # Una sola llamada a ExactPack por bloque (da las tres variables a la vez)
        a, b, c = desplazamientos_subpuntos(n_sub)
        lado = celdas["dx"][indices][:, None]
        xs = celdas["x"][indices][:, None] + lado * a[None, :]
        ys = celdas["y"][indices][:, None] + lado * b[None, :]
        zs = celdas["z"][indices][:, None] + lado * c[None, :]
        s = np.sqrt(xs**2 + ys**2 + zs**2)
        sol = solucion_exacta(s.ravel(), t, energia, DENSIDAD_AMBIENTE, GAMMA, GEOMETRIA,
                              npts=npts)
        for var in VARIABLES:
            resultado[var][indices] = sol[var].reshape(s.shape).mean(axis=1)
    return resultado


# ---------- Análisis de un caso 3D ----------

def energia_explosion_3d(carpeta, ds):
    """Energía de la explosión (esfera completa) e información de conservación."""
    p_ambient = leer_parametro_inputs(carpeta / CONFIGURACION[3]["inputs"], "problem.p_ambient")
    e_inicial, e_final = energias_grid_diag(carpeta / "grid_diag.out")
    volumen_dominio = float(np.prod(ds.domain_right_edge.d - ds.domain_left_edge.d))
    return energia_explosion(e_inicial, p_ambient, GAMMA, volumen_dominio), e_inicial, e_final


def analizar_caso_3d(caso):
    carpeta = CARPETA_RUNS / caso["caso"]
    yt.set_log_level(40)
    ds = yt.load(str(ultimo_plotfile(carpeta)))
    t = tiempo_simulacion(ds)
    energia, e_inicial, e_final = energia_explosion_3d(carpeta, ds)

    celdas = celdas_cartesianas(ds)
    r_choque = float(radio_choque(t, energia, DENSIDAD_AMBIENTE, GAMMA, GEOMETRIA))
    r_max = FACTOR_ESFERA * r_choque + np.sqrt(3) * celdas["dx"].max()
    exacta = exacta_promediada_3d(celdas, t, energia, r_max)
    castro = {"densidad": celdas["densidad"], "presion": celdas["presion"],
              "velocidad": celdas["velocidad_s"]}

    resultado = {
        "dimension": 3, "caso": caso["caso"], "n_cell": caso["n_cell"],
        "max_level": caso["max_level"], "dx_min": celdas["dx"].min(),
        "n_celdas": len(celdas["s"]), "tiempo_ejecucion_s": caso["tiempo_ejecucion_s"],
        "E_gas_inicial": e_inicial, "E_variacion_relativa": (e_final - e_inicial) / e_inicial,
        "E_explosion": energia, "R_exacto": r_choque,
    }
    for var in VARIABLES:
        resultado[f"L1rel_vol_{var}"] = l1_relativo_volumen(
            castro[var], exacta[var], celdas["volumen"], celdas["s"], r_choque)
    resultado["_celdas"] = celdas
    return resultado


def es_serie_a(r):
    return r["max_level"] == 0


def es_serie_b(r):
    return r["n_cell"] == CONFIGURACION[r["dimension"]]["n_base_amr"]


# ---------- Figuras ----------

def figura_convergencia(resultados, ruta):
    """L1 relativo de volumen de la densidad frente a dx_min: 1D, 2D y 3D, series A y B.

    Malla uniforme (serie A): línea con círculos rellenos. AMR (serie B): solo
    cuadrados huecos del mismo color. Dos triángulos marcan las pendientes 1 y 0.5.
    """
    colores = {1: "tab:blue", 2: "tab:green", 3: "tab:purple"}
    nombres = {1: "1D esférica", 2: "2D RZ", 3: "3D cartesiana"}
    fig, eje = plt.subplots(figsize=(7, 5.2))
    for dimension in (1, 2, 3):
        for filtro, estilo in ((es_serie_a, "o-"), (es_serie_b, "s")):
            datos = sorted([r for r in resultados if r["dimension"] == dimension and filtro(r)],
                           key=lambda r: r["dx_min"])
            if not datos:
                continue
            es_amr = filtro is es_serie_b
            eje.loglog([r["dx_min"] for r in datos],
                       [float(r["L1rel_vol_densidad"]) for r in datos], estilo,
                       color=colores[dimension], markersize=8 if es_amr else 6,
                       markerfacecolor="none" if es_amr else colores[dimension],
                       # en la leyenda solo sale la serie A (una entrada por geometría)
                       label=None if es_amr else nombres[dimension])

    # Triángulos de pendiente en la zona fina, justo por encima del error más pequeño
    errores = [float(r["L1rel_vol_densidad"]) for r in resultados]
    y_base = min(errores) * 1.04
    for pendiente, x0 in TRIANGULOS_PENDIENTE:
        x, y = vertices_triangulo_pendiente(x0, y_base, FACTOR_TRIANGULO, pendiente)
        if x.max() > DX_ZONA_FINA:
            raise ValueError("el triángulo de pendiente se sale de la zona fina")
        eje.fill(x, y, facecolor="0.9", edgecolor="black", linewidth=0.8)
        # Etiqueta debajo del cateto horizontal, centrada (en log, centro = media geométrica)
        eje.text(np.sqrt(x[0] * x[1]), y_base / 1.015, f"orden {pendiente:g}",
                 ha="center", va="top", fontsize=8)

    eje.set_ylim(min(errores) / 1.1, max(errores) * 1.1)
    marcas = [0.1, 0.15, 0.2, 0.25, 0.3]
    eje.set_yticks(marcas, [f"{m:g}" for m in marcas])
    eje.set_yticks([], minor=True)
    eje.set_xlabel(r"tamaño de la celda más fina $\Delta$")
    eje.set_ylabel(r"error $L_1$ relativo de la densidad")
    eje.set_title("Sedov esférico, t = 0.01: 1D, 2D RZ y 3D cartesiano")
    eje.grid(which="both", alpha=0.3)
    # Leyenda: las tres geometrías y, debajo, una nota sin símbolo (entrada invisible)
    entradas, etiquetas = eje.get_legend_handles_labels()
    entradas.append(Line2D([], [], linestyle="none"))
    etiquetas.append("círculos: malla uniforme; cuadrados: AMR")
    eje.legend(entradas, etiquetas, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def figura_perfil_3d(resultado, ruta):
    """Perfil radial de la densidad 3D (media ± dispersión) junto a la exacta."""
    celdas = resultado["_celdas"]
    perfil = perfil_radial(celdas["s"], celdas["densidad"], celdas["volumen"], celdas["dx"].min())
    s_fino = np.linspace(1e-4, 1.3 * resultado["R_exacto"], 3000)
    exacta = solucion_exacta(s_fino, 0.01, resultado["E_explosion"], DENSIDAD_AMBIENTE, GAMMA,
                             GEOMETRIA, npts=20001)
    fig, ejes = plt.subplots(1, 2, figsize=(11, 4.2))
    for eje, zoom in zip(ejes, ((0, 1.3 * resultado["R_exacto"]),
                                (0.8 * resultado["R_exacto"], 1.15 * resultado["R_exacto"]))):
        eje.plot(s_fino, exacta["densidad"], "k-", linewidth=1, label="exacta (E real)")
        eje.plot(perfil["s_medio"], perfil["media"], ".-", color="tab:purple", markersize=3,
                 linewidth=0.8, label="Castro, media en cada bin")
        eje.fill_between(perfil["s_medio"], perfil["media"] - perfil["dispersion"],
                         perfil["media"] + perfil["dispersion"], color="tab:purple", alpha=0.3,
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

def leer_filas_csv(ruta):
    with open(ruta) as fichero:
        filas = list(csv.DictReader(fichero))
    for fila in filas:
        for clave in ("dimension", "n_cell", "max_level"):
            fila[clave] = int(fila[clave])
        fila["dx_min"] = float(fila["dx_min"])
    return filas


def main():
    casos_3d = leer_casos(CONFIGURACION[3]["csv"])
    resultados_3d = [analizar_caso_3d(caso) for caso in casos_3d]

    columnas = [c for c in resultados_3d[0] if not c.startswith("_")]
    with open(CARPETA_RESULTADOS / "convergencia_3d.csv", "w", newline="") as fichero:
        escritor = csv.DictWriter(fichero, fieldnames=columnas, extrasaction="ignore")
        escritor.writeheader()
        escritor.writerows(resultados_3d)

    print(f"3D: L1 relativo de volumen en s <= {FACTOR_ESFERA} R (exacta con E real):")
    print(f"{'caso':16s} {'dx_min':>9s} {'L1 rho':>9s} {'L1 p':>9s} {'L1 u_s':>9s} "
          f"{'E expl':>8s} {'dE/E':>9s} {'t (s)':>8s}")
    for r in resultados_3d:
        print(f"{r['caso']:16s} {r['dx_min']:9.2e} {r['L1rel_vol_densidad']:9.3e} "
              f"{r['L1rel_vol_presion']:9.3e} {r['L1rel_vol_velocidad']:9.3e} "
              f"{r['E_explosion']:8.4f} {r['E_variacion_relativa']:9.1e} "
              f"{r['tiempo_ejecucion_s']:8.1f}")
    serie = sorted([r for r in resultados_3d if es_serie_a(r)], key=lambda r: -r["dx_min"])
    print("\nOrden observado 3D (serie A, de grueso a fino):")
    for var in VARIABLES:
        ordenes = orden_observado([r["dx_min"] for r in serie],
                                  [r[f"L1rel_vol_{var}"] for r in serie])
        print(f"  {var:10s} " + "  ".join(f"{p:5.2f}" for p in ordenes))

    # 1D y 2D, del CSV que ya calculó convergencia_2d.py (misma métrica)
    resultados_1d_2d = leer_filas_csv(CARPETA_RESULTADOS / "convergencia_2d.csv")
    figura_convergencia(resultados_1d_2d + resultados_3d,
                        CARPETA_RESULTADOS / "convergencia_1d_2d_3d.png")
    mas_fino = min((r for r in resultados_3d if es_serie_a(r)), key=lambda r: r["dx_min"])
    figura_perfil_3d(mas_fino, CARPETA_RESULTADOS / f"perfil_radial_densidad_{mas_fino['caso']}.png")
    print(f"\nCSV y figuras guardados en {CARPETA_RESULTADOS}")


if __name__ == "__main__":
    main()
