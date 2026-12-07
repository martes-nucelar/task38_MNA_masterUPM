"""Estudio de convergencia 1D esférico: Castro frente a la solución exacta de Sedov.

Uso:
    python src/convergencia_1d.py

Analiza los casos de results/casos_1d.csv (carpetas runs/1d_sph_n*_L*/) en su
plotfile final (t = 0.01):
    - errores L1 (absoluto y relativo) de densidad, presión y velocidad,
    - error del radio del choque y anchura de la celda más fina,
    - energía total al inicio y al final (de grid_diag.out),
    - orden de convergencia observado en la serie A (malla uniforme).
Guarda results/convergencia_1d.csv y tres figuras en results/.

Dos soluciones exactas
----------------------
Castro NO deposita exactamente E = 1. Cómo reparte la energía
(Castro/Exec/hydro_tests/Sedov/):
  - problem_initialize.H:115  vctr = (4/3) pi r_init^3   (volumen de la esfera inicial)
  - problem_initialize.H:122  e_exp = exp_energy / vctr / dens_ambient
  - problem_initialize_state_data.H:50-56  cada celda se divide en nsub subceldas (dx/nsub)
  - problem_initialize_state_data.H:74     una subcelda recibe e_exp solo si su CENTRO está
                                           a r <= r_init
  - problem_initialize_state_data.H:98-125 cada subcelda pesa con su volumen esférico
  - problem_initialize_state_data.H:145    e_zone = media ponderada de la celda
Así, la esfera que recibe energía tiene radio r_dep = (múltiplo de dx/nsub),
no r_init, y la energía real es E * (r_dep / r_init)^3, que depende de dx
(0.824 con dx = 1/32, 1.048 con dx = 1/128, 0.988 con dx = 1/512).
Por eso comparamos con dos exactas:
  - "E1":    la exacta con E = 1 (el valor nominal del inputs),
  - "Ereal": la exacta con la energía que Castro depositó de verdad en ese caso.
La segunda mide solo el error del esquema numérico.

Energía en grid_diag.out (Castro/Source/driver/sum_integrated_quantities.cpp:87-89, 340-342):
  KIN. ENERGY = ∫ ½ rho u² dV,  INT. ENERGY = ∫ rho e dV,
  GAS ENERGY  = ∫ rho E dV = cinética + interna (la energía total; no hay gravedad).

Unidades: problema adimensional.
"""

import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # dibuja en fichero, sin abrir ventanas
import matplotlib.pyplot as plt
import numpy as np
import yt

from comparar_1d import GAMMA, VARIABLES, error_l1, exacta_promediada
from ejecutar_casos import CARPETA_RUNS, INPUTS, RESUMEN_CSV, ultimo_plotfile
from plot_perfil_1d import extraer_perfiles, radio_del_choque, tiempo_simulacion
from sedov_exacta import radio_choque, solucion_exacta

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
CARPETA_RESULTADOS = RAIZ_PROYECTO / "results"
CSV_SALIDA = CARPETA_RESULTADOS / "convergencia_1d.csv"

ENERGIA_NOMINAL = 1.0
DENSIDAD_AMBIENTE = 1.0
GEOMETRIA = "esferica"
VOLUMEN_DOMINIO = 4.0 / 3.0 * np.pi * 1.0**3  # esfera de radio 1 (dominio [0, 1])
DX_ZONA_FINA = 1 / 128  # las rectas de referencia de la figura solo llegan hasta aquí

# Las dos exactas: nombre corto -> cómo obtener su energía a partir del caso
EXACTAS = ("E1", "Ereal")


# ---------- Funciones puras ----------

def orden_observado(dx, l1):
    """Orden de convergencia entre resoluciones consecutivas.

    p_i = log(L1_i / L1_{i+1}) / log(dx_i / dx_{i+1}).
    Si dx se divide por 2 cada vez, el denominador es log(2).
    """
    dx = np.asarray(dx, dtype=float)
    l1 = np.asarray(l1, dtype=float)
    return np.log(l1[:-1] / l1[1:]) / np.log(dx[:-1] / dx[1:])


def energia_explosion(energia_gas_inicial, p_ambient, gamma, volumen=VOLUMEN_DOMINIO):
    """Energía de la explosión: total inicial menos la energía interna del gas ambiente.

    Energía interna del ambiente = p_ambient / (gamma - 1) * volumen del dominio.
    (Cuenta también el gas ambiente que la explosión sustituye dentro de la
    esfera inicial; con p_ambient = 1e-5 eso es ~1e-10, despreciable.)
    """
    return energia_gas_inicial - p_ambient / (gamma - 1) * volumen


def l1_relativo(q_castro, q_exacta, anchura):
    """L1 dividido por la "norma" de la exacta: Σ|q_exacta|·dr."""
    return error_l1(q_castro, q_exacta, anchura) / np.sum(np.abs(q_exacta) * anchura)


def fraccion_l1_cerca_del_choque(radio, q_castro, q_exacta, anchura, r_choque, banda=0.1):
    """Fracción del L1 que viene de las celdas con |r - r_choque| < banda * r_choque."""
    contribucion = np.abs(q_castro - q_exacta) * anchura  # aporte de cada celda al L1
    cerca = np.abs(radio - r_choque) < banda * r_choque
    return contribucion[cerca].sum() / contribucion.sum()


# ---------- Lectura de ficheros ----------

def leer_casos(ruta=RESUMEN_CSV):
    """Filas de results/casos_1d.csv con los números ya convertidos."""
    with open(ruta) as fichero:
        filas = list(csv.DictReader(fichero))
    for fila in filas:
        fila["n_cell"] = int(fila["n_cell"])
        fila["max_level"] = int(fila["max_level"])
        fila["tiempo_ejecucion_s"] = float(fila["tiempo_ejecucion_s"])
    return filas


def leer_parametro_inputs(ruta, clave):
    """Valor numérico de `clave` en un fichero inputs de Castro (p. ej. problem.p_ambient)."""
    for linea in Path(ruta).read_text().splitlines():
        linea = linea.split("#")[0].strip()  # quita comentarios
        if "=" in linea:
            nombre, valor = (parte.strip() for parte in linea.split("=", 1))
            if nombre == clave:
                return float(valor.split()[0])
    raise KeyError(f"'{clave}' no está en {ruta}")


def energias_grid_diag(ruta):
    """GAS ENERGY (energía total) en el primer y el último paso de grid_diag.out.

    Buscamos la columna por su nombre en la cabecera, para no depender de su posición.
    """
    columna = None
    for linea in Path(ruta).read_text().splitlines():
        if linea.startswith("#") and "GAS ENERGY" in linea:
            # Los nombres van separados por 2 o más espacios ("KIN. ENERGY" tiene uno)
            nombres = re.split(r"\s{2,}", linea.lstrip("#").strip())
            columna = nombres.index("GAS ENERGY")
            break
    if columna is None:
        raise ValueError(f"No encuentro la columna GAS ENERGY en {ruta}")
    datos = np.loadtxt(ruta, comments="#", ndmin=2)
    return datos[0, columna], datos[-1, columna]


# ---------- Análisis ----------

def analizar_caso(caso):
    """Calcula todos los errores y energías de un caso (fila de casos_1d.csv)."""
    carpeta = CARPETA_RUNS / caso["caso"]

    # Energías
    e_inicial, e_final = energias_grid_diag(carpeta / "grid_diag.out")
    p_ambient = leer_parametro_inputs(carpeta / INPUTS, "problem.p_ambient")
    gamma = leer_parametro_inputs(carpeta / INPUTS, "eos.eos_gamma")
    if gamma != GAMMA:
        raise ValueError(f"{caso['caso']}: gamma = {gamma}, se esperaba {GAMMA}")
    e_explosion = energia_explosion(e_inicial, p_ambient, gamma)
    energias = {"E1": ENERGIA_NOMINAL, "Ereal": e_explosion}

    # Perfiles de Castro en el plotfile final
    yt.set_log_level(40)
    ds = yt.load(str(ultimo_plotfile(carpeta)))
    t = tiempo_simulacion(ds)
    perfiles = extraer_perfiles(ds)
    r_castro, _ = radio_del_choque(perfiles["radio"], perfiles["densidad"])

    resultado = {
        "caso": caso["caso"],
        "n_cell": caso["n_cell"],
        "max_level": caso["max_level"],
        "dx_min": perfiles["anchura"].min(),
        "n_celdas": len(perfiles["radio"]),
        "t": t,
        "tiempo_ejecucion_s": caso["tiempo_ejecucion_s"],
        "E_inicial": e_inicial,
        "E_final": e_final,
        "E_variacion_relativa": (e_final - e_inicial) / e_inicial,
        "E_explosion": e_explosion,
        "R_castro": r_castro,
    }

    for nombre, energia in energias.items():
        exacta = exacta_promediada(perfiles["radio"], perfiles["anchura"], t, energia=energia)
        for var in VARIABLES:
            resultado[f"L1_{var}_{nombre}"] = error_l1(perfiles[var], exacta[var],
                                                       perfiles["anchura"])
            resultado[f"L1rel_{var}_{nombre}"] = l1_relativo(perfiles[var], exacta[var],
                                                            perfiles["anchura"])
        r_exacto = float(radio_choque(t, energia, DENSIDAD_AMBIENTE, GAMMA, GEOMETRIA))
        resultado[f"R_exacto_{nombre}"] = r_exacto
        resultado[f"error_R_{nombre}"] = abs(r_castro - r_exacto)
        if nombre == "Ereal":
            resultado["fraccion_L1_densidad_cerca_choque"] = fraccion_l1_cerca_del_choque(
                perfiles["radio"], perfiles["densidad"], exacta["densidad"],
                perfiles["anchura"], r_exacto)
            resultado["_densidad_exacta_Ereal"] = exacta["densidad"]

    # Se guardan para las figuras (no van al CSV)
    resultado["_perfiles"] = perfiles
    return resultado


def es_serie_a(r):
    return r["max_level"] == 0


def es_serie_b(r):
    return r["n_cell"] == 32  # el caso (32, 0) está en las dos series


def escribir_csv(resultados, ruta=CSV_SALIDA):
    """Guarda una fila por caso (sin los perfiles)."""
    columnas = [c for c in resultados[0] if not c.startswith("_")]
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, "w", newline="") as fichero:
        escritor = csv.DictWriter(fichero, fieldnames=columnas, extrasaction="ignore")
        escritor.writeheader()
        escritor.writerows(resultados)


# ---------- Figuras ----------

def ordenar(serie, clave):
    return sorted(serie, key=lambda r: r[clave])


def figura_convergencia(resultados, ruta):
    """(a) L1 de densidad frente a dx_min, log-log."""
    serie_a = ordenar([r for r in resultados if es_serie_a(r)], "dx_min")
    serie_b = ordenar([r for r in resultados if es_serie_b(r)], "dx_min")

    fig, eje = plt.subplots(figsize=(6.5, 5))
    for serie, marcador, etiqueta in ((serie_a, "o", "A: malla uniforme"),
                                      (serie_b, "s", "B: AMR, n_cell = 32")):
        dx = [r["dx_min"] for r in serie]
        eje.loglog(dx, [r["L1_densidad_E1"] for r in serie], marcador, color="darkgray",
                   markersize=6, label=f"{etiqueta[:1]} con exacta de E = 1")
        eje.loglog(dx, [r["L1_densidad_Ereal"] for r in serie], marcador + "-",
                   markersize=6, label=f"{etiqueta} (exacta con E real)")

    # Rectas de referencia solo en la zona fina (dx <= DX_ZONA_FINA), ancladas en el
    # punto MÁS FINO de la serie A. serie_a está ordenada de fino a grueso.
    dx_fino = serie_a[0]["dx_min"]
    l1_fino = serie_a[0]["L1_densidad_Ereal"]
    dx_ref = np.array([dx_fino, DX_ZONA_FINA])
    anclaje = f"anclada en dx = 1/{round(1 / dx_fino)}"
    eje.loglog(dx_ref, l1_fino * (dx_ref / dx_fino) ** 1.0, "k--", linewidth=1,
               label=f"pendiente 1 ({anclaje})")
    eje.loglog(dx_ref, l1_fino * (dx_ref / dx_fino) ** 0.5, "k:", linewidth=1,
               label=f"pendiente 0.5 ({anclaje})")

    # Eje vertical ajustado al rango de los datos dibujados (las dos exactas)
    errores = [r[clave] for r in serie_a + serie_b
               for clave in ("L1_densidad_E1", "L1_densidad_Ereal")]
    eje.set_ylim(min(errores) / 1.1, max(errores) * 1.1)
    eje.axvline(DX_ZONA_FINA, color="gray", linewidth=0.8, alpha=0.6)
    # Rótulo a la derecha de la línea, donde no tapa ningún punto
    eje.text(DX_ZONA_FINA * 1.05, max(errores) * 1.08, "← zona fina\n" + r"$\Delta x \leq 1/128$",
             ha="left", va="top", fontsize=7, color="gray")

    eje.set_xlabel(r"$\Delta x_{\min}$")
    eje.set_ylabel(r"$L_1(\rho)$")
    eje.set_title("Sedov 1D esférico, t = 0.01: convergencia de la densidad")
    eje.grid(which="both", alpha=0.3)
    eje.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def figura_coste(resultados, ruta):
    """(b) L1 de densidad frente al tiempo de ejecución."""
    fig, eje = plt.subplots(figsize=(6.5, 5))
    for filtro, marcador, etiqueta in ((es_serie_a, "o", "A: malla uniforme"),
                                       (es_serie_b, "s", "B: AMR, n_cell = 32")):
        serie = ordenar([r for r in resultados if filtro(r)], "dx_min")
        eje.loglog([r["tiempo_ejecucion_s"] for r in serie],
                   [r["L1_densidad_Ereal"] for r in serie], marcador + "-", label=etiqueta)
        for r in serie:
            eje.annotate(r["caso"].replace("1d_sph_", ""),
                         (r["tiempo_ejecucion_s"], r["L1_densidad_Ereal"]),
                         fontsize=7, textcoords="offset points", xytext=(4, 4))
    eje.set_xlabel("tiempo de ejecución (s)")
    eje.set_ylabel(r"$L_1(\rho)$ (exacta con E real)")
    eje.set_title("Coste frente a error")
    eje.grid(which="both", alpha=0.3)
    eje.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def figura_perfiles(resultados, ruta, n_cells=(32, 128, 1024)):
    """(c) Perfiles de densidad cerca del choque (serie A) junto a las exactas."""
    elegidos = [r for n in n_cells for r in resultados if es_serie_a(r) and r["n_cell"] == n]
    radios = [r[f"R_exacto_{e}"] for r in elegidos for e in EXACTAS]
    zoom = (0.75 * min(radios), 1.12 * max(radios))

    fig, ejes = plt.subplots(1, len(elegidos), figsize=(4.2 * len(elegidos), 4.2),
                             sharey=True)
    for eje, r in zip(ejes, elegidos):
        r_fino = np.linspace(zoom[0], zoom[1], 2000)
        for nombre, estilo, color, etiqueta in (
                ("Ereal", "-", "black", f"exacta, E real = {r['E_explosion']:.3f}"),
                ("E1", "--", "gray", "exacta, E = 1")):
            energia = r["E_explosion"] if nombre == "Ereal" else ENERGIA_NOMINAL
            exacta = solucion_exacta(r_fino, r["t"], energia, DENSIDAD_AMBIENTE, GAMMA,
                                     GEOMETRIA, npts=20001)
            eje.plot(r_fino, exacta["densidad"], estilo, color=color, linewidth=1,
                     label=etiqueta)
        perfiles = r["_perfiles"]
        eje.plot(perfiles["radio"], perfiles["densidad"], "o", color="tab:blue",
                 markersize=3, label="Castro")
        eje.set_xlim(zoom)
        eje.set_title(f"n_cell = {r['n_cell']}")
        eje.set_xlabel(r"$r$")
        eje.grid(alpha=0.3)
        eje.legend(fontsize=7, loc="upper left")
    ejes[0].set_ylabel(r"$\rho$")
    fig.suptitle("Densidad cerca del choque, t = 0.01 (malla uniforme)")
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def figura_error_local(resultados, ruta, casos=("1d_sph_n256_L0", "1d_sph_n1024_L0")):
    """(d) Error local |rho_castro - rho_exacta| frente a r (exacta promediada, E real)."""
    fig, eje = plt.subplots(figsize=(7, 4.5))
    for nombre in casos:
        r = next(res for res in resultados if res["caso"] == nombre)
        perfiles = r["_perfiles"]
        error_local = np.abs(perfiles["densidad"] - r["_densidad_exacta_Ereal"])
        eje.semilogy(perfiles["radio"], error_local, ".-", markersize=3, linewidth=0.7,
                     label=f"{nombre.replace('1d_sph_', '')} "
                           f"({100 * r['fraccion_L1_densidad_cerca_choque']:.0f} % del L1 "
                           f"a menos de 0.1 R del choque)")
    r_choque = next(res for res in resultados if res["caso"] == casos[-1])["R_exacto_Ereal"]
    eje.axvline(r_choque, color="gray", linestyle="--", linewidth=0.8, label="choque exacto")
    eje.axvspan(0.9 * r_choque, 1.1 * r_choque, color="gray", alpha=0.1)
    # Delante del choque el error es cero de máquina: se recortan r y el eje vertical
    eje.set_xlim(0, 0.22)
    eje.set_ylim(1e-6, 10)
    eje.set_xlabel(r"$r$")
    eje.set_ylabel(r"$|\rho_{\rm Castro} - \rho_{\rm exacta}|$")
    eje.set_title("Error local de la densidad, t = 0.01 (exacta promediada, E real)")
    eje.grid(which="both", alpha=0.3)
    eje.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


# ---------- Programa principal ----------

def main():
    resultados = [analizar_caso(caso) for caso in leer_casos()]
    escribir_csv(resultados)

    print(f"{'caso':16s} {'dx_min':>9s} {'L1 rho':>9s} {'L1 p':>9s} {'L1 u':>9s} "
          f"{'|dR|':>8s} {'E ini':>8s} {'E fin-ini':>10s} {'E expl':>8s}   (exacta con E real)")
    for r in resultados:
        print(f"{r['caso']:16s} {r['dx_min']:9.2e} {r['L1_densidad_Ereal']:9.3e} "
              f"{r['L1_presion_Ereal']:9.3e} {r['L1_velocidad_Ereal']:9.3e} "
              f"{r['error_R_Ereal']:8.2e} {r['E_inicial']:8.5f} "
              f"{r['E_final'] - r['E_inicial']:10.1e} {r['E_explosion']:8.5f}")

    serie_a = ordenar([r for r in resultados if es_serie_a(r)], "dx_min")[::-1]  # de grueso a fino
    print("\nOrden de convergencia observado (serie A), p = log(L1_i/L1_i+1)/log 2:")
    for nombre in EXACTAS:
        print(f"  Exacta {nombre}:")
        for var in VARIABLES:
            ordenes = orden_observado([r["dx_min"] for r in serie_a],
                                      [r[f"L1_{var}_{nombre}"] for r in serie_a])
            print(f"    {var:10s} " + "  ".join(f"{p:5.2f}" for p in ordenes))
    print("    (cada número compara n_cell con 2·n_cell: 32→64, 64→128, ..., 512→1024)")

    figura_convergencia(resultados, CARPETA_RESULTADOS / "convergencia_l1_densidad.png")
    figura_coste(resultados, CARPETA_RESULTADOS / "coste_l1_densidad.png")
    figura_perfiles(resultados, CARPETA_RESULTADOS / "perfiles_densidad_choque.png")
    figura_error_local(resultados, CARPETA_RESULTADOS / "error_local_densidad.png")

    print("\nFracción del L1 de densidad en |r - R| < 0.1 R (exacta con E real):")
    for r in resultados:
        print(f"  {r['caso']:16s} {100 * r['fraccion_L1_densidad_cerca_choque']:5.1f} %")
    print(f"\nCSV y figuras guardados en {CARPETA_RESULTADOS}")


if __name__ == "__main__":
    main()
