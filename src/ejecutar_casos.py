"""Lanza las simulaciones 1D esféricas de Sedov con Castro.

Uso:
    python src/ejecutar_casos.py                 # ejecuta los casos que falten y hace el resumen
    python src/ejecutar_casos.py --solo-resumen  # solo comprueba los casos y escribe el CSV

Casos:
    Serie A (malla uniforme): n_cell = 32, 64, 128, 256, 512, 1024 con max_level = 0.
    Serie B (AMR):            n_cell = 32 con max_level = 0, 1, 2, 3.
    El caso (32, 0) está en las dos series y se ejecuta una sola vez.

Cada caso se ejecuta en runs/1d_sph_n<n_cell>_L<max_level>/, con una copia de
inputs.1d.sph. Los cambios de parámetros se pasan por línea de comandos, así
que Castro y su inputs original no se modifican.
"""

import argparse
import csv
import re
import shlex
import shutil
import subprocess
import time
from pathlib import Path

import yt

# Rutas
CASTRO_SEDOV = Path.home() / "software" / "Castro" / "Exec" / "hydro_tests" / "Sedov"
EJECUTABLE = CASTRO_SEDOV / "Castro1d.gnu.ex"
INPUTS = "inputs.1d.sph"
RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
CARPETA_RUNS = RAIZ_PROYECTO / "runs"
RESUMEN_CSV = RAIZ_PROYECTO / "results" / "casos_1d.csv"

# Parámetros comunes a todos los casos
T_FINAL = 0.01           # stop_time del inputs
PLOT_PER = 0.001         # un plotfile cada 0.001 de tiempo (para R(t))
MAX_STEP = 1000000       # el 500 del inputs no basta con mallas finas

# Ficheros que guardamos en cada carpeta
FICHERO_COMANDO = "comando.txt"
FICHERO_LOG = "castro.log"
FICHERO_TIEMPO = "tiempo_ejecucion.txt"

# Los plotfiles se llaman <prefijo>_plt<número de paso>, p. ej. sedov_1d_sph_plt00130
PATRON_PLOTFILE = re.compile(r"_plt(\d+)$")


# ---------- Funciones puras (no ejecutan nada; se pueden testear) ----------

def nombre_caso(n_cell, max_level):
    """Nombre de la carpeta del caso, p. ej. 1d_sph_n64_L0."""
    return f"1d_sph_n{n_cell}_L{max_level}"


def lista_casos():
    """Lista de casos (n_cell, max_level) sin repetidos, en orden."""
    serie_a = [(n, 0) for n in (32, 64, 128, 256, 512, 1024)]
    serie_b = [(32, nivel) for nivel in (0, 1, 2, 3)]
    casos = []
    for caso in serie_a + serie_b:
        if caso not in casos:  # (32, 0) está en las dos series
            casos.append(caso)
    return casos


def construir_comando(n_cell, max_level, ejecutable=EJECUTABLE):
    """Comando para lanzar Castro, como lista de argumentos para subprocess.

    Castro (AMReX) lee primero el fichero inputs y después los argumentos
    `clave=valor`, que sustituyen a los del fichero.
    amr.plot_int=-1 desactiva los plotfiles cada N pasos que trae el inputs,
    para que solo se escriban los de amr.plot_per (cada 0.001 de tiempo).
    """
    return [
        str(ejecutable),
        INPUTS,
        f"amr.n_cell={n_cell}",
        f"amr.max_level={max_level}",
        f"max_step={MAX_STEP}",
        f"amr.plot_per={PLOT_PER}",
        "amr.plot_int=-1",
    ]


# ---------- Funciones que leen o escriben ficheros ----------

def paso_de_plotfile(ruta):
    """Número de paso a partir del nombre del plotfile (None si no es un plotfile)."""
    coincidencia = PATRON_PLOTFILE.search(Path(ruta).name)
    return int(coincidencia.group(1)) if coincidencia else None


def lista_plotfiles(carpeta):
    """Todos los plotfiles de la carpeta, ordenados por número de paso (lista vacía si no hay)."""
    carpeta = Path(carpeta)
    if not carpeta.is_dir():
        return []
    plotfiles = [p for p in carpeta.iterdir() if p.is_dir() and paso_de_plotfile(p) is not None]
    return sorted(plotfiles, key=paso_de_plotfile)


def ultimo_plotfile(carpeta):
    """El plotfile con mayor número de paso de la carpeta (None si no hay)."""
    plotfiles = lista_plotfiles(carpeta)
    return plotfiles[-1] if plotfiles else None


def tiempo_de_plotfile(ruta):
    """Tiempo de la simulación guardado en el plotfile (sin unidades)."""
    yt.set_log_level(40)  # solo errores
    return float(yt.load(str(ruta)).current_time.d)


def llego_al_final(t):
    """True si el tiempo t es el tiempo final (con un margen por redondeo)."""
    return t is not None and abs(t - T_FINAL) <= 1e-8 * T_FINAL


def caso_terminado(carpeta):
    """True si la carpeta tiene un plotfile en t = T_FINAL."""
    plotfile = ultimo_plotfile(carpeta)
    return plotfile is not None and llego_al_final(tiempo_de_plotfile(plotfile))


def ejecutar_caso(n_cell, max_level):
    """Prepara la carpeta del caso y ejecuta Castro en ella."""
    carpeta = CARPETA_RUNS / nombre_caso(n_cell, max_level)
    carpeta.mkdir(parents=True, exist_ok=True)
    shutil.copy(CASTRO_SEDOV / INPUTS, carpeta / INPUTS)

    comando = construir_comando(n_cell, max_level)
    (carpeta / FICHERO_COMANDO).write_text(
        f"# Ejecutado en: {carpeta}\n{shlex.join(comando)}\n")

    # Toda la salida de Castro (normal y de errores) va directamente a castro.log
    inicio = time.perf_counter()
    with open(carpeta / FICHERO_LOG, "w") as log:
        resultado = subprocess.run(comando, cwd=carpeta, stdout=log,
                                   stderr=subprocess.STDOUT)
    duracion = time.perf_counter() - inicio
    (carpeta / FICHERO_TIEMPO).write_text(f"{duracion:.3f}\n")

    if resultado.returncode != 0:
        print(f"  AVISO: Castro terminó con error (código {resultado.returncode}). "
              f"Mira {carpeta / FICHERO_LOG}")
    else:
        print(f"  Terminado en {duracion:.1f} s")


def resumen_caso(n_cell, max_level):
    """Datos de un caso para el CSV (vacíos si no hay plotfiles o tiempo)."""
    carpeta = CARPETA_RUNS / nombre_caso(n_cell, max_level)
    plotfile = ultimo_plotfile(carpeta)
    fichero_tiempo = carpeta / FICHERO_TIEMPO
    return {
        "caso": nombre_caso(n_cell, max_level),
        "n_cell": n_cell,
        "max_level": max_level,
        "pasos": paso_de_plotfile(plotfile) if plotfile else "",
        "tiempo_ejecucion_s": fichero_tiempo.read_text().strip() if fichero_tiempo.exists() else "",
        "t_final": tiempo_de_plotfile(plotfile) if plotfile else "",
    }


def escribir_csv(filas, ruta=RESUMEN_CSV):
    """Escribe el resumen de todos los casos en un CSV."""
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, "w", newline="") as fichero:
        escritor = csv.DictWriter(fichero, fieldnames=list(filas[0]))
        escritor.writeheader()
        escritor.writerows(filas)


def main():
    parser = argparse.ArgumentParser(description="Lanza los casos 1D esféricos de Sedov.")
    parser.add_argument("--solo-resumen", action="store_true",
                        help="no ejecuta Castro; solo comprueba los casos y escribe el CSV")
    args = parser.parse_args()

    casos = lista_casos()

    if not args.solo_resumen:
        for n_cell, max_level in casos:
            nombre = nombre_caso(n_cell, max_level)
            if caso_terminado(CARPETA_RUNS / nombre):
                print(f"{nombre}: ya tiene el plotfile final, se salta.")
                continue
            print(f"{nombre}: ejecutando Castro...")
            ejecutar_caso(n_cell, max_level)

    # Comprobación final de todos los casos
    print("\nComprobación del tiempo final:")
    filas = [resumen_caso(n_cell, max_level) for n_cell, max_level in casos]
    incompletos = []
    for fila in filas:
        if llego_al_final(fila["t_final"] if fila["t_final"] != "" else None):
            print(f"  OK  {fila['caso']}: t = {fila['t_final']:g}, {fila['pasos']} pasos")
        else:
            incompletos.append(fila["caso"])
            print(f"  AVISO: el caso {fila['caso']} NO llegó a t = {T_FINAL} "
                  f"(t final = {fila['t_final'] if fila['t_final'] != '' else 'sin plotfiles'})")

    escribir_csv(filas)
    print(f"\nResumen guardado en: {RESUMEN_CSV}")
    if incompletos:
        print(f"ATENCIÓN: {len(incompletos)} caso(s) sin terminar: {', '.join(incompletos)}")


if __name__ == "__main__":
    main()
