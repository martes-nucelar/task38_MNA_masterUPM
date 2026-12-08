"""Arranque de la explosión: ¿se observa el adelanto que predice t0?

Uso:
    python src/arranque_t0_1d.py              # analiza
    python src/arranque_t0_1d.py --ejecutar   # antes lanza los casos que falten

Casos: 1D esférico n1024, r_init = 0.03 y 0.06, con un plotfile cada 0.0001
(mismas opciones que 1d_sph_n1024_L0).

La explosión empieza con radio r_dep, no en un punto. Se parece a una explosión
puntual que empezó un tiempo t0 antes, con R_exacto(t0) = r_dep:
    t0 = (r_dep/xi0)^(5/2) · (rho0/E)^(1/2)
y entonces el choque estaría en R_exacto(t + t0) en vez de en R_exacto(t).

Qué se mide en cada plotfile:
  - R de Castro con el localizador por umbral (radio_choque_1d.py), corregido de
    su sesgo como siempre: R_corr = R_castro - (R_localizador_exacta - R_exacto).
  - t0 efectivo: el t0 que haría coincidir la exacta con Castro. Despejando
    R = xi0·(E (t + t0)²/rho0)^(1/5):
        t0_ef = (R/xi0)^(5/2) · (rho0/E)^(1/2) - t
    (a) con R_corr;
    (b) con R_corr menos el adelanto del esquema (~1.3 celdas), medido en el
        caso 1d_sph_n1024_L0_rinit_celda, que tiene t0 ≈ 0: allí todo el
        adelanto es numérico.
  - Como comprobación, el sesgo del localizador también con la exacta en t + t0.
Al principio el choque aún no se ha formado (solo hay una esfera caliente con
rho ≈ 1): solo se usan los plotfiles con densidad máxima >= DENSIDAD_MIN_CHOQUE.

Unidades: problema adimensional.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # dibuja en fichero, sin abrir ventanas
import matplotlib.pyplot as plt
import numpy as np
import yt

import ejecutar_casos as ec
import radio_choque_1d
from comparar_1d import GAMMA, exacta_promediada
from convergencia_1d import energia_explosion, energias_grid_diag, leer_parametro_inputs
from deposito_energia import r_deposito, t0_predicho, xi0
from plot_perfil_1d import extraer_perfiles, tiempo_simulacion
from sedov_exacta import radio_choque

CARPETA_RESULTADOS = Path(__file__).resolve().parent.parent / "results"
GEOMETRIA = "esferica"
N_CELL = 1024
PLOT_PER_FINO = 0.0001
R_INITS = (0.03, 0.06)
DENSIDAD_MIN_CHOQUE = 2.0  # por debajo, el choque aún no se ha formado (el fuerte llega a 6)
CASO_REFERENCIA = "1d_sph_n1024_L0_rinit_celda"  # t0 ≈ 0: su adelanto es solo numérico
CASO_ANTIGUO_0P03 = "1d_sph_n1024_L0_rinit_0p03"  # mismo cálculo, un plotfile cada 0.001


# ---------- Funciones puras ----------

def casos_arranque():
    """Los dos casos del experimento: r_init, sufijo, cambios y nombre de la carpeta."""
    casos = []
    for r_init in R_INITS:
        sufijo = f"rinit_{f'{r_init:g}'.replace('.', 'p')}_fino"
        casos.append({
            "r_init": r_init, "n_cell": N_CELL, "sufijo": sufijo,
            "cambios": [f"problem.r_init={r_init!r}", f"amr.plot_per={PLOT_PER_FINO!r}"],
            "caso": ec.nombre_caso(N_CELL, 0, 1, sufijo),
        })
    return casos


def t0_efectivo(radio, t, energia, densidad=1.0):
    """t0 con el que la exacta puntual pasa por R en el instante t: R_exacto(t + t0) = R."""
    return (np.asarray(radio) / xi0()) ** 2.5 * (densidad / energia) ** 0.5 - np.asarray(t)


def choque_formado(densidad, minimo=DENSIDAD_MIN_CHOQUE):
    """True si la densidad máxima ya llega al mínimo (el localizador tiene sentido)."""
    return bool(np.max(densidad) >= minimo)


# ---------- Análisis ----------

def energia_del_caso(carpeta):
    e_inicial, _ = energias_grid_diag(carpeta / "grid_diag.out")
    p_ambient = leer_parametro_inputs(carpeta / ec.INPUTS, "problem.p_ambient")
    return energia_explosion(e_inicial, p_ambient, GAMMA)


def sesgo_localizador(perfiles, t, energia, densidad_ambiente):
    """R del localizador sobre la exacta promediada en las mismas celdas, menos R exacto."""
    exacta = exacta_promediada(perfiles["radio"], perfiles["anchura"], t, energia=energia)
    r_loc = radio_choque_1d.radio_choque_umbral(perfiles["radio"], exacta["densidad"],
                                                densidad_ambiente)
    return r_loc - float(radio_choque(t, energia, densidad_ambiente, GAMMA, GEOMETRIA))


def adelanto_esquema():
    """(t, adelanto numérico en R) del caso de referencia, sin el sesgo del localizador."""
    filas = radio_choque_1d.analizar_caso(CASO_REFERENCIA)
    return (np.array([f["t"] for f in filas]),
            np.array([f["R_castro"] - f["R_localizador_exacta"] for f in filas]))


def analizar(caso, t_ref, adelanto_ref):
    carpeta = ec.CARPETA_RUNS / caso["caso"]
    densidad_ambiente = leer_parametro_inputs(carpeta / ec.INPUTS, "problem.dens_ambient")
    energia = energia_del_caso(carpeta)
    r_dep = r_deposito(energia, caso["r_init"])
    t0 = t0_predicho(r_dep, energia, densidad_ambiente)

    yt.set_log_level(40)
    filas, sin_choque = [], []
    for plotfile in ec.lista_plotfiles(carpeta):
        ds = yt.load(str(plotfile))
        t = tiempo_simulacion(ds)
        perfiles = extraer_perfiles(ds)
        if t <= 0 or not choque_formado(perfiles["densidad"]):
            sin_choque.append(t)
            continue
        dx = perfiles["anchura"].min()
        r_castro = radio_choque_1d.radio_choque_umbral(perfiles["radio"], perfiles["densidad"],
                                                       densidad_ambiente)
        sesgo_t = sesgo_localizador(perfiles, t, energia, densidad_ambiente)
        sesgo_t_t0 = sesgo_localizador(perfiles, t + t0, energia, densidad_ambiente)
        r_corr = r_castro - sesgo_t
        # Fuera del rango del caso de referencia, np.interp usa su primer o último valor
        adelanto = float(np.interp(t, t_ref, adelanto_ref))
        filas.append({
            "caso": caso["caso"], "r_init": caso["r_init"], "E_real": energia, "r_dep": r_dep,
            "t0_predicho": t0, "dx": dx, "t": t,
            "densidad_max": float(perfiles["densidad"].max()),
            "R_castro": r_castro, "sesgo_localizador": sesgo_t,
            "sesgo_localizador_t_mas_t0": sesgo_t_t0, "R_corregido": r_corr,
            "adelanto_esquema": adelanto,
            "R_exacto_t": float(radio_choque(t, energia, densidad_ambiente, GAMMA, GEOMETRIA)),
            "R_exacto_t_mas_t0": float(radio_choque(t + t0, energia, densidad_ambiente, GAMMA,
                                                    GEOMETRIA)),
            "t0_efectivo_a": float(t0_efectivo(r_corr, t, energia, densidad_ambiente)),
            "t0_efectivo_b": float(t0_efectivo(r_corr - adelanto, t, energia, densidad_ambiente)),
            "t0_efectivo_b_sesgo_t_mas_t0": float(t0_efectivo(
                r_castro - sesgo_t_t0 - adelanto, t, energia, densidad_ambiente)),
        })
    return filas, sin_choque


def comprobar_con_caso_antiguo(filas_0p03):
    """R en t = 0.01 del caso nuevo r_init = 0.03 frente al antiguo (mismo cálculo)."""
    carpeta = ec.CARPETA_RUNS / CASO_ANTIGUO_0P03
    densidad_ambiente = leer_parametro_inputs(carpeta / ec.INPUTS, "problem.dens_ambient")
    perfiles = extraer_perfiles(yt.load(str(ec.ultimo_plotfile(carpeta))))
    r_antiguo = radio_choque_1d.radio_choque_umbral(perfiles["radio"], perfiles["densidad"],
                                                    densidad_ambiente)
    return filas_0p03[-1]["R_castro"], r_antiguo


# ---------- Figura ----------

def figura(filas_por_caso, ruta):
    casos = list(filas_por_caso)
    fig, ejes = plt.subplots(2, len(casos), figsize=(6 * len(casos), 9), sharex="col")
    for columna, nombre in enumerate(casos):
        filas = filas_por_caso[nombre]
        f0 = filas[0]
        t = np.array([f["t"] for f in filas])
        energia, t0 = f0["E_real"], f0["t0_predicho"]
        t_fino = np.geomspace(t.min(), t.max(), 300)

        arriba, abajo = ejes[0, columna], ejes[1, columna]
        arriba.loglog(t, [f["R_corregido"] for f in filas], "o", markersize=3,
                      color="tab:blue", label="Castro (sin el sesgo del localizador)")
        arriba.loglog(t_fino, radio_choque(t_fino, energia, 1.0, GAMMA, GEOMETRIA), "k-",
                      linewidth=1, label=r"exacta puntual $R_{\rm exacto}(t)$")
        arriba.loglog(t_fino, radio_choque(t_fino + t0, energia, 1.0, GAMMA, GEOMETRIA), "r--",
                      linewidth=1, label=r"exacta con arranque $R_{\rm exacto}(t + t_0)$")
        arriba.axhline(f0["r_dep"], color="gray", linestyle=":", linewidth=0.8,
                       label=rf"$r_{{\rm dep}}$ = {f0['r_dep']:.4f}")
        arriba.set_ylabel(r"$R$")
        arriba.set_title(f"r_init = {f0['r_init']:g}: t0 = {t0:.2e}, E real = {energia:.4f}")
        arriba.grid(which="both", alpha=0.3)
        arriba.legend(fontsize=8, loc="lower right")

        abajo.semilogx(t, [f["t0_efectivo_a"] / t0 for f in filas], "o-", markersize=3,
                       linewidth=0.8, color="tab:blue", label="(a) con el adelanto del esquema")
        abajo.semilogx(t, [f["t0_efectivo_b"] / t0 for f in filas], "s-", markersize=3,
                       linewidth=0.8, color="tab:orange",
                       label="(b) sin el adelanto del esquema (caso r_init = celda)")
        abajo.axhline(1, color="red", linestyle="--", linewidth=1, label="t0 previsto")
        abajo.axhline(0, color="black", linewidth=0.8, label="explosión puntual")
        abajo.set_xlabel(r"$t$")
        abajo.set_ylabel(r"$t_0$ efectivo / $t_0$ previsto")
        abajo.grid(which="both", alpha=0.3)
    # Una sola leyenda para las dos gráficas de abajo (tienen las mismas curvas), debajo de la
    # figura: dentro de los ejes tapaba datos
    fig.legend(*ejes[1, 0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=8)
    fig.suptitle("Arranque de la explosión, 1D esférico con 1024 celdas")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


# ---------- Programa principal ----------

def main():
    parser = argparse.ArgumentParser(description="Arranque de la explosión y t0 efectivo.")
    parser.add_argument("--ejecutar", action="store_true", help="lanza los casos que falten")
    args = parser.parse_args()
    casos = casos_arranque()
    for caso in casos:
        carpeta = ec.CARPETA_RUNS / caso["caso"]
        if args.ejecutar and not ec.caso_terminado(carpeta):
            ec.ejecutar_caso(caso["n_cell"], 0, 1, caso["sufijo"], caso["cambios"])
        if not ec.caso_terminado(carpeta):
            raise SystemExit(f"AVISO: {caso['caso']} no llegó al tiempo final")

    t_ref, adelanto_ref = adelanto_esquema()
    dx = 1.0 / N_CELL
    print(f"Adelanto del esquema ({CASO_REFERENCIA}): de {adelanto_ref.min() / dx:.2f} a "
          f"{adelanto_ref.max() / dx:.2f} celdas")

    filas_por_caso = {}
    for caso in casos:
        filas, sin_choque = analizar(caso, t_ref, adelanto_ref)
        filas_por_caso[caso["caso"]] = filas
        f0 = filas[0]
        print(f"\n{caso['caso']}: E real = {f0['E_real']:.4f}, r_dep = {f0['r_dep']:.5f} "
              f"({f0['r_dep'] / dx:.1f} celdas), t0 previsto = {f0['t0_predicho']:.3e}")
        print(f"  {len(sin_choque)} plotfiles sin choque formado (t <= {max(sin_choque):g}); "
              f"se usan {len(filas)}, desde t = {f0['t']:g}")
        print(f"  {'t':>7s} {'ρ_max':>6s} {'R_corr':>8s} {'R_ex(t)':>8s} {'R_ex(t+t0)':>10s} "
              f"{'t0_ef(a)/t0':>11s} {'t0_ef(b)/t0':>11s} {'(b) sesgo t+t0':>14s}")
        for f in filas:
            if round(f["t"] / PLOT_PER_FINO) in (1, 2, 3, 5, 7, 10, 20, 30, 50, 70, 100):
                t0 = f["t0_predicho"]
                print(f"  {f['t']:7.4f} {f['densidad_max']:6.2f} {f['R_corregido']:8.5f} "
                      f"{f['R_exacto_t']:8.5f} {f['R_exacto_t_mas_t0']:10.5f} "
                      f"{f['t0_efectivo_a'] / t0:11.3f} {f['t0_efectivo_b'] / t0:11.3f} "
                      f"{f['t0_efectivo_b_sesgo_t_mas_t0'] / t0:14.3f}")

    r_nuevo, r_antiguo = comprobar_con_caso_antiguo(filas_por_caso[casos[0]["caso"]])
    print(f"\nComprobación r_init = 0.03 en t = 0.01: R nuevo = {r_nuevo:.6f}, "
          f"R antiguo ({CASO_ANTIGUO_0P03}) = {r_antiguo:.6f}, "
          f"diferencia = {(r_nuevo - r_antiguo) / dx:+.3f} celdas")

    todas = [f for filas in filas_por_caso.values() for f in filas]
    with open(CARPETA_RESULTADOS / "arranque_t0_1d.csv", "w", newline="") as fichero:
        escritor = csv.DictWriter(fichero, fieldnames=list(todas[0]))
        escritor.writeheader()
        escritor.writerows(todas)
    figura(filas_por_caso, CARPETA_RESULTADOS / "arranque_t0_1d.png")
    print(f"\nCSV y figura guardados en {CARPETA_RESULTADOS}")


if __name__ == "__main__":
    main()
