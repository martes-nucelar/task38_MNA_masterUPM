"""Estudio del depósito inicial de energía: r_init = una celda, 0.01 y 0.03.

Uso:
    python src/deposito_energia.py --ejecutar   # lanza los casos que falten y analiza
    python src/deposito_energia.py              # solo analiza

Mallas: 1D esférico n256_L0 y n1024_L0; 2D RZ n64_L0 y n256_L0.
r_init:  (a) "celda": r_init = dx de la malla (toda la energía en la primera celda),
         (b) "0p01":  0.01, el valor del inputs (los runs que ya teníamos),
         (c) "0p03":  0.03, una esfera mayor.
r_init se pasa por línea de comandos (problem.r_init=...), con las mismas
opciones numéricas que el resto de casos.

Cómo se deposita la energía (Castro/Exec/hydro_tests/Sedov/):
  problem_initialize.H:102/115-122  e_exp = E / ((4/3) pi r_init³) / rho0
  problem_initialize_state_data.H:74 una subcelda (dx/nsub) recibe e_exp si su centro
                                     está a una distancia <= r_init
Así la energía real es E_real = E·(r_dep/r_init)³, con r_dep el radio de la zona
que de verdad recibe energía. Lo despejamos: r_dep = r_init·(E_real/E)^(1/3).
Con r_init = dx en 1D, todas las subceldas de la primera celda tienen el centro
por debajo de dx y ninguna de la segunda: r_dep = dx y E_real = 1 exactamente.

Hipótesis que se contrastan:
  H1: en 1D el choque va ~1.5 celdas adelantado por el esquema, no por el arranque.
  H2: en 2D con malla gruesa el frente es "cuadrado" porque la explosión arranca
      en un bloque de pocas celdas cuadradas.

Arranque finito y t0: una explosión que empieza con radio r_dep se parece a una
puntual que empezó un tiempo t0 antes, con R(t0) = r_dep:
    t0 = (r_dep/xi0)^(5/2) · (rho0/E)^(1/2)
y entonces R(t) ≈ xi0·(E (t + t0)²/rho0)^(1/5).

Unidades: problema adimensional.
"""

import argparse
import csv
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # dibuja en fichero, sin abrir ventanas
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

import convergencia_2d
import ejecutar_casos as ec
import radio_choque_1d
import radio_choque_2d
from comparar_1d import GAMMA
from sedov_exacta import radio_choque

CARPETA_RESULTADOS = Path(__file__).resolve().parent.parent / "results"
DENSIDAD_AMBIENTE = 1.0
ENERGIA_NOMINAL = 1.0
GEOMETRIA = "esferica"
T_FINAL = 0.01

MALLAS = ((1, 256), (1, 1024), (2, 64), (2, 256))   # (dimensión, n_cell)
LADO_DOMINIO = {1: 1.0, 2: 0.5}
# etiqueta -> r_init (None = una celda de la malla) y sufijo de la carpeta
R_INIT = {"celda": (None, "rinit_celda"), "0p01": (0.01, ""), "0p03": (0.03, "rinit_0p03")}


# ---------- Funciones puras ----------

def dx_malla(dimension, n_cell):
    """Anchura de celda de una malla uniforme (max_level = 0)."""
    return LADO_DOMINIO[dimension] / n_cell


def casos_deposito():
    """Los 12 casos del estudio, con lo necesario para lanzarlos y analizarlos."""
    casos = []
    for dimension, n_cell in MALLAS:
        for etiqueta, (r_init, sufijo) in R_INIT.items():
            if r_init is None:
                r_init = dx_malla(dimension, n_cell)
            # r_init = 0.01 es el valor del inputs: no hace falta pasarlo (runs ya hechos)
            cambios = [] if etiqueta == "0p01" else [f"problem.r_init={r_init!r}"]
            casos.append({
                "dimension": dimension, "n_cell": n_cell, "etiqueta": etiqueta,
                "r_init": r_init, "sufijo": sufijo, "cambios": cambios,
                "caso": ec.nombre_caso(n_cell, 0, dimension, sufijo),
            })
    return casos


def r_deposito(energia_real, r_init, energia_nominal=ENERGIA_NOMINAL):
    """Radio de la zona que recibe energía: r_init·(E_real/E)^(1/3)."""
    return r_init * (energia_real / energia_nominal) ** (1.0 / 3.0)


def xi0():
    """Constante de Sedov: R con E = rho0 = t = 1 (para gamma = 1.4, esférica: 1.0328)."""
    return float(radio_choque(1.0, 1.0, 1.0, GAMMA, GEOMETRIA))


def t0_predicho(r_dep, energia, densidad=DENSIDAD_AMBIENTE):
    """Tiempo en que la explosión puntual alcanza R = r_dep."""
    return (r_dep / xi0()) ** 2.5 * (densidad / energia) ** 0.5


def radio_modelo(t, t0, energia, delta=0.0):
    """R(t) = R_exacto(t + t0) + delta (delta = adelanto constante opcional)."""
    return radio_choque(np.asarray(t) + t0, energia, DENSIDAD_AMBIENTE, GAMMA, GEOMETRIA) + delta


def ajustar_t0(t, radio, energia):
    """Ajusta t0 (modelo 1) y t0 + delta (modelo 2) y decide si t0 es medible.

    El modelo que cuenta es el 2: Castro siempre tiene un adelanto numérico
    delta (~1.5 celdas), y el modelo 1, que no lo incluye, lo confunde con un
    t0 > 0 (se guarda solo para mostrar ese efecto).
    Estable si el modelo 2 converge y sigma(t0) < 30 % de |t0|.
    """
    t = np.asarray(t, dtype=float)
    radio = np.asarray(radio, dtype=float)
    limite_t0 = 0.9 * t.min()  # t + t0 debe ser > 0
    resultado = {"t0_1": np.nan, "sigma_t0_1": np.nan, "t0_2": np.nan, "sigma_t0_2": np.nan,
                 "delta_2": np.nan, "sigma_delta_2": np.nan, "estable": False}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # avisos de covarianza; los tratamos abajo
            p1, c1 = curve_fit(lambda tt, t0: radio_modelo(tt, t0, energia), t, radio,
                               p0=[1e-5], bounds=([-limite_t0], [0.01]), x_scale=[1e-4])
            p2, c2 = curve_fit(lambda tt, t0, d: radio_modelo(tt, t0, energia, d), t, radio,
                               p0=[1e-5, 0.0], bounds=([-limite_t0, -0.05], [0.01, 0.05]),
                               x_scale=[1e-4, 1e-3])
    except (RuntimeError, ValueError):
        return resultado
    s1 = np.sqrt(np.diag(c1))
    s2 = np.sqrt(np.diag(c2))
    resultado.update({"t0_1": p1[0], "sigma_t0_1": s1[0], "t0_2": p2[0], "sigma_t0_2": s2[0],
                      "delta_2": p2[1], "sigma_delta_2": s2[1]})
    if np.all(np.isfinite(s2)):
        resultado["estable"] = bool(s2[0] < 0.3 * abs(p2[0]))
    return resultado


# ---------- Ejecución de los casos ----------

def ejecutar_pendientes():
    for caso in casos_deposito():
        carpeta = ec.CARPETA_RUNS / caso["caso"]
        if ec.caso_terminado(carpeta):
            print(f"{caso['caso']}: ya terminado, se salta.")
            continue
        print(f"{caso['caso']}: ejecutando Castro con {caso['cambios']}...", flush=True)
        ec.ejecutar_caso(caso["n_cell"], 0, caso["dimension"], caso["sufijo"], caso["cambios"])


# ---------- Análisis ----------

def analizar(caso):
    nombre = caso["caso"]
    tiempo = float((ec.CARPETA_RUNS / nombre / ec.FICHERO_TIEMPO).read_text())
    datos_caso = {"caso": nombre, "n_cell": caso["n_cell"], "max_level": 0,
                  "tiempo_ejecucion_s": tiempo}
    fila = {"dimension": caso["dimension"], "n_cell": caso["n_cell"], "caso": nombre,
            "etiqueta": caso["etiqueta"], "r_init": caso["r_init"]}

    if caso["dimension"] == 1:
        l1 = convergencia_2d.analizar_caso_1d(datos_caso)
        radios = radio_choque_1d.analizar_caso(nombre)
        # R corregido del sesgo del localizador: R_castro - (R_loc_exacta - R_exacto)
        t = np.array([f["t"] for f in radios])
        r_corregido = np.array([f["R_castro"] - f["R_localizador_exacta"] + f["R_exacto"]
                                for f in radios])
        final = radios[-1]
        dx = final["dx_min"]
        fila["adelanto_celdas"] = (final["R_castro"] - final["R_localizador_exacta"]) / dx
    else:
        l1 = convergencia_2d.analizar_caso_2d(datos_caso)
        radios = radio_choque_2d.analizar_caso(nombre)
        t = np.array([f["t"] for f in radios])
        # Media de las tres direcciones, cada una corregida del sesgo del localizador
        r_corregido = np.array([np.mean([f[f"R_{d}"] - f[f"R_loc_exacta_{d}"] + f["R_exacto"]
                                         for d in radio_choque_2d.DIRECCIONES]) for f in radios])
        final = radios[-1]
        dx = final["dx_min"]
        for d in radio_choque_2d.DIRECCIONES:
            fila[f"adelanto_celdas_{d}"] = final[f"error_neto_rel_{d}"] * final["R_exacto"] / dx
        fila["adelanto_celdas"] = np.mean([fila[f"adelanto_celdas_{d}"]
                                           for d in radio_choque_2d.DIRECCIONES])
        fila["anisotropia_neta_eje_ecuador"] = final["anisotropia_neta_eje_ecuador"]
        fila["anisotropia_neta_diagonal_ecuador"] = final["anisotropia_neta_diagonal_ecuador"]
        fila["anisotropia_neta_diagonal_ecuador_celdas"] = (
            final["anisotropia_neta_diagonal_ecuador"] * final["R_exacto"] / dx)

    energia = l1["E_explosion"]
    r_dep = r_deposito(energia, caso["r_init"])
    t0_pred = t0_predicho(r_dep, energia)
    ajuste = ajustar_t0(t, r_corregido, energia)
    fila.update({
        "dx": dx, "r_init_celdas": caso["r_init"] / dx, "E_real": energia, "r_dep": r_dep,
        "r_dep_celdas": r_dep / dx, "R_exacto_final": final["R_exacto"],
        "E_variacion_relativa": l1["E_variacion_relativa"],
        "t0_predicho": t0_pred,
        # Adelanto que produciría t0 en t = 0.01, en celdas (efecto físico del arranque)
        "adelanto_t0_celdas": (radio_modelo(T_FINAL, t0_pred, energia)
                               - radio_modelo(T_FINAL, 0.0, energia)) / dx,
        "L1rel_vol_densidad": l1["L1rel_vol_densidad"],
        "L1rel_vol_presion": l1["L1rel_vol_presion"],
        "L1rel_vol_velocidad": l1["L1rel_vol_velocidad"],
        "tiempo_ejecucion_s": tiempo,
        **ajuste,
    })
    return fila


def figura(filas, ruta):
    fig, (izq, der) = plt.subplots(1, 2, figsize=(12, 4.8))
    estilos = {(1, 256): ("o", "tab:blue"), (1, 1024): ("^", "tab:orange"),
               (2, 64): ("s", "tab:green"), (2, 256): ("D", "tab:red")}
    for (dimension, n_cell), (marcador, color) in estilos.items():
        serie = sorted([f for f in filas if f["dimension"] == dimension and f["n_cell"] == n_cell],
                       key=lambda f: f["r_dep_celdas"])
        x = [f["r_dep_celdas"] for f in serie]
        etiqueta = f"{dimension}D n{n_cell}"
        if dimension == 1:
            izq.plot(x, [f["adelanto_celdas"] for f in serie], marcador + "-", color=color,
                     label=etiqueta)
        else:
            izq.plot(x, [f["adelanto_celdas_ecuador"] for f in serie], marcador + "-",
                     color=color, label=f"{etiqueta} ecuador")
            izq.plot(x, [f["adelanto_celdas_diagonal"] for f in serie], marcador + ":",
                     color=color, markerfacecolor="none", label=f"{etiqueta} diagonal")
            der.plot(x, [100 * f["anisotropia_neta_diagonal_ecuador"] for f in serie],
                     marcador + "-", color=color, label=f"{etiqueta}: diagonal − ecuador")
            der.plot(x, [100 * f["anisotropia_neta_eje_ecuador"] for f in serie],
                     marcador + ":", color=color, markerfacecolor="none",
                     label=f"{etiqueta}: eje − ecuador")
        izq.plot(x, [f["adelanto_t0_celdas"] for f in serie], "--", color=color, linewidth=0.8)
    izq.plot([], [], "k--", linewidth=0.8, label="adelanto que predice t0")
    for eje in (izq, der):
        eje.set_xscale("log")
        eje.set_xlabel(r"radio real de depósito $r_{\rm dep}$ (en celdas)")
        eje.axhline(0, color="black", linewidth=0.6)
        eje.grid(which="both", alpha=0.3)
        eje.legend(fontsize=7)
    izq.set_ylabel("adelanto del choque en t = 0.01 (celdas finas)")
    izq.set_title("Adelanto del choque (sin el sesgo del localizador)")
    der.set_ylabel(r"$\Delta R / R_{\rm exacto}$ (%)")
    der.set_title("Anisotropía 2D neta en t = 0.01")
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Estudio del depósito inicial de energía.")
    parser.add_argument("--ejecutar", action="store_true", help="lanza los casos que falten")
    args = parser.parse_args()
    if args.ejecutar:
        ejecutar_pendientes()

    # Comprobación: todos los casos llegaron a t = 0.01
    casos = casos_deposito()
    for caso in casos:
        if not ec.caso_terminado(ec.CARPETA_RUNS / caso["caso"]):
            raise SystemExit(f"AVISO: {caso['caso']} no llegó a t = {T_FINAL}")

    filas = [analizar(caso) for caso in casos]
    columnas = list(dict.fromkeys(clave for f in filas for clave in f))  # todas, en orden
    with open(CARPETA_RESULTADOS / "deposito_energia.csv", "w", newline="") as fichero:
        escritor = csv.DictWriter(fichero, fieldnames=columnas)
        escritor.writeheader()
        escritor.writerows(filas)

    print(f"{'caso':28s} {'r_dep(c)':>8s} {'E_real':>7s} {'adel(c)':>8s} {'pred t0':>8s} "
          f"{'diag-ec':>8s} {'eje-ec':>8s} {'L1 rho':>7s}   t0 ajustado (modelo t0+δ)")
    for f in filas:
        aniso = (f"{100 * f['anisotropia_neta_diagonal_ecuador']:+7.2f}% "
                 f"{100 * f['anisotropia_neta_eje_ecuador']:+7.2f}%" if f["dimension"] == 2
                 else f"{'':8s} {'':8s}")
        t0 = (f"{f['t0_2']:.2e} ± {f['sigma_t0_2']:.1e} (pred {f['t0_predicho']:.1e})"
              if f["estable"] else f"no resoluble (pred {f['t0_predicho']:.1e})")
        print(f"{f['caso']:28s} {f['r_dep_celdas']:8.2f} {f['E_real']:7.4f} "
              f"{f['adelanto_celdas']:+8.2f} {f['adelanto_t0_celdas']:+8.2f} {aniso} "
              f"{f['L1rel_vol_densidad']:7.4f}   {t0}")
    figura(filas, CARPETA_RESULTADOS / "deposito_energia.png")
    print(f"\nCSV y figura guardados en {CARPETA_RESULTADOS}")


if __name__ == "__main__":
    main()
