"""Lanza las simulaciones de Sedov con Castro: 1D esférico, 2D cilíndrico (RZ) o 3D cartesiano.

Uso:
    python src/ejecutar_casos.py                     # 1D: ejecuta los casos que falten
    python src/ejecutar_casos.py --dimension 2       # 2D RZ
    python src/ejecutar_casos.py --dimension 3       # 3D cartesiano (OpenMP, 6 hilos)
    python src/ejecutar_casos.py --solo-resumen      # solo comprueba los casos y escribe el CSV

Castro se busca en $CASTRO_HOME (por defecto ~/software/Castro), por ejemplo:
    CASTRO_HOME=/otra/ruta/Castro python src/ejecutar_casos.py

Casos 3D (inputs.3d.sph con dominio reducido [0.25, 0.75]³, explosión en el centro):
    Serie A (malla uniforme): n_cell = 16, 32, 64, 128 por dirección (dx = 1/32 … 1/256).
    Serie B (AMR):            n_cell = 16 con max_level = 0, 1, 2, 3.
    Se ejecutan de menor a mayor malla base, así que el caso grande (n128) va el último.

Casos 1D (inputs.1d.sph, dominio [0, 1]):
    Serie A (malla uniforme): n_cell = 32, 64, 128, 256, 512, 1024 con max_level = 0.
    Serie B (AMR):            n_cell = 32 con max_level = 0, 1, 2, 3.
Casos 2D RZ (inputs.2d.sph_in_cylcoords, dominio [0, 0.5]², solo z >= 0):
    Serie A (malla uniforme): n_cell = 16, 32, 64, 128, 256 por dirección, max_level = 0.
    Serie B (AMR):            n_cell = 16 con max_level = 0, 1, 2, 3.
    (n_cell = 16 en 2D da dx = 1/32, igual que n_cell = 32 en 1D.)
El caso (n_base, 0) está en las dos series y se ejecuta una sola vez.

Cada caso se ejecuta en runs/<prefijo>_n<n_cell>_L<max_level>/, con una copia
del inputs. Los cambios de parámetros se pasan por línea de comandos, así que
Castro y su inputs original no se modifican.

Opciones numéricas: el inputs 2D trae castro.riemann_solver = 1, mientras que el
1D usó el valor por defecto 0. Para comparar 1D y 2D en igualdad de condiciones,
en 2D pasamos castro.riemann_solver=0, castro.use_flattening=1 y
castro.ppm_type=1, que son exactamente los valores que usó el 1D (comprobado en
el job_info de sus plotfiles). En 1D no se añaden: son sus valores por defecto,
y así el comando coincide con el de los casos 1D ya ejecutados.
"""

import argparse
import csv
import os
import re
import shlex
import shutil
import subprocess
import time
from pathlib import Path

import yt

# Rutas
CASTRO_HOME_POR_DEFECTO = Path.home() / "software" / "Castro"


def carpeta_sedov(entorno=None):
    """Carpeta del problema Sedov de Castro.

    La raíz de Castro se toma de la variable de entorno CASTRO_HOME
    (por defecto ~/software/Castro), y el problema está en Exec/hydro_tests/Sedov.
    """
    entorno = os.environ if entorno is None else entorno
    raiz = Path(entorno.get("CASTRO_HOME") or CASTRO_HOME_POR_DEFECTO).expanduser()
    return raiz / "Exec" / "hydro_tests" / "Sedov"


CASTRO_SEDOV = carpeta_sedov()
RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
CARPETA_RUNS = RAIZ_PROYECTO / "runs"

# Configuración de cada dimensión
CONFIGURACION = {
    1: {
        "ejecutable": CASTRO_SEDOV / "Castro1d.gnu.ex",
        "inputs": "inputs.1d.sph",
        "prefijo": "1d_sph",
        "serie_a": (32, 64, 128, 256, 512, 1024),
        "n_base_amr": 32,
        "opciones_extra": [],
        "csv": RAIZ_PROYECTO / "results" / "casos_1d.csv",
    },
    2: {
        "ejecutable": CASTRO_SEDOV / "Castro2d.gnu.ex",
        "inputs": "inputs.2d.sph_in_cylcoords",
        "prefijo": "2d_rz",
        "serie_a": (16, 32, 64, 128, 256),
        "n_base_amr": 16,
        # Mismas opciones numéricas que usó el 1D (ver el comentario del principio)
        "opciones_extra": ["castro.riemann_solver=0", "castro.use_flattening=1",
                           "castro.ppm_type=1"],
        "csv": RAIZ_PROYECTO / "results" / "casos_2d.csv",
    },
    3: {
        "ejecutable": CASTRO_SEDOV / "Castro3d.gnu.OMP.ex",
        "inputs": "inputs.3d.sph",
        "prefijo": "3d_xyz",
        "serie_a": (16, 32, 64, 128),
        "n_base_amr": 16,
        "opciones_extra": [
            # Mismas opciones numéricas que 1D y 2D
            "castro.riemann_solver=0", "castro.use_flattening=1", "castro.ppm_type=1",
            # Dominio centrado de semiancho 0.25 (en vez de [0, 1]³): 8 veces menos celdas.
            # El octante no es posible: problem_initialize.H:16-22 pone siempre la
            # explosión en el centro del dominio en cartesianas.
            "geometry.prob_lo=0.25 0.25 0.25", "geometry.prob_hi=0.75 0.75 0.75",
            # Solo el checkpoint final (Castro siempre lo escribe al terminar)
            "amr.check_int=-1",
            # Solo las variables que usamos (10 en vez de ~36): menos disco
            "amr.plot_vars=density xmom ymom zmom rho_E rho_e",
            "amr.derive_plot_vars=pressure x_velocity y_velocity z_velocity",
        ],
        # Casos grandes (resolución efectiva >= 128 celdas): un plotfile cada 0.002
        "celdas_caso_grande": 128,
        "plot_per_grande": 0.002,
        "entorno": {"OMP_NUM_THREADS": "6"},
        "csv": RAIZ_PROYECTO / "results" / "casos_3d.csv",
    },
}
NIVELES_AMR = (0, 1, 2, 3)

# Nombres 1D que usan otros scripts
EJECUTABLE = CONFIGURACION[1]["ejecutable"]
INPUTS = CONFIGURACION[1]["inputs"]
RESUMEN_CSV = CONFIGURACION[1]["csv"]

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

def nombre_caso(n_cell, max_level, dimension=1, sufijo=""):
    """Nombre de la carpeta del caso, p. ej. 1d_sph_n64_L0, 2d_rz_n64_L0 o 2d_rz_n64_L0_riemann1."""
    nombre = f"{CONFIGURACION[dimension]['prefijo']}_n{n_cell}_L{max_level}"
    return f"{nombre}_{sufijo}" if sufijo else nombre


def combinar_opciones(opciones, cambios):
    """Sustituye en `opciones` ("clave=valor") las claves que aparecen en `cambios`.

    Así cada parámetro sale una sola vez en el comando (si saliera dos veces,
    no quedaría claro cuál usa Castro).
    """
    claves_cambiadas = {cambio.split("=", 1)[0] for cambio in cambios}
    return [o for o in opciones if o.split("=", 1)[0] not in claves_cambiadas] + list(cambios)


def lista_casos(dimension=1):
    """Lista de casos (n_cell, max_level) sin repetidos, en orden."""
    configuracion = CONFIGURACION[dimension]
    serie_a = [(n, 0) for n in configuracion["serie_a"]]
    serie_b = [(configuracion["n_base_amr"], nivel) for nivel in NIVELES_AMR]
    casos = []
    for caso in serie_a + serie_b:
        if caso not in casos:  # (n_base, 0) está en las dos series
            casos.append(caso)
    return casos


def construir_comando(n_cell, max_level, dimension=1, ejecutable=None, cambios=()):
    """Comando para lanzar Castro, como lista de argumentos para subprocess.

    Castro (AMReX) lee primero el fichero inputs y después los argumentos
    `clave=valor`, que sustituyen a los del fichero.
    En 2D, amr.n_cell lleva un valor por dirección ("64 64") en un solo argumento.
    amr.plot_int=-1 desactiva los plotfiles cada N pasos que trae el inputs,
    para que solo se escriban los de amr.plot_per (cada 0.001 de tiempo).
    `cambios` sustituye cualquier opción, p. ej. ["castro.riemann_solver=1"] o
    ["amr.plot_per=0.0001"]; cada clave sale una sola vez en el comando.
    """
    configuracion = CONFIGURACION[dimension]
    if ejecutable is None:
        ejecutable = configuracion["ejecutable"]
    celdas = " ".join([str(n_cell)] * dimension)
    opciones = [
        f"amr.n_cell={celdas}",
        f"amr.max_level={max_level}",
        f"max_step={MAX_STEP}",
        f"amr.plot_per={periodo_plotfiles(n_cell, max_level, dimension)}",
        "amr.plot_int=-1",
        *configuracion["opciones_extra"],
    ]
    return [str(ejecutable), configuracion["inputs"], *combinar_opciones(opciones, cambios)]


def periodo_plotfiles(n_cell, max_level, dimension=1):
    """Cada cuánto tiempo se escribe un plotfile: 0.001, o 0.002 en los casos 3D grandes."""
    configuracion = CONFIGURACION[dimension]
    umbral = configuracion.get("celdas_caso_grande")
    # Resolución efectiva: celdas por dirección del nivel más fino
    if umbral is not None and n_cell * 2**max_level >= umbral:
        return configuracion["plot_per_grande"]
    return PLOT_PER


def entorno_ejecucion(dimension=1):
    """Variables de entorno extra para Castro (en 3D, el número de hilos OpenMP)."""
    return dict(CONFIGURACION[dimension].get("entorno", {}))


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


def ejecutar_caso(n_cell, max_level, dimension=1, sufijo="", cambios=()):
    """Prepara la carpeta del caso y ejecuta Castro en ella."""
    inputs = CONFIGURACION[dimension]["inputs"]
    carpeta = CARPETA_RUNS / nombre_caso(n_cell, max_level, dimension, sufijo)
    carpeta.mkdir(parents=True, exist_ok=True)
    shutil.copy(CASTRO_SEDOV / inputs, carpeta / inputs)

    comando = construir_comando(n_cell, max_level, dimension, cambios=cambios)
    entorno_extra = entorno_ejecucion(dimension)
    prefijo_entorno = "".join(f"{clave}={valor} " for clave, valor in entorno_extra.items())
    (carpeta / FICHERO_COMANDO).write_text(
        f"# Ejecutado en: {carpeta}\n{prefijo_entorno}{shlex.join(comando)}\n")

    # Toda la salida de Castro (normal y de errores) va directamente a castro.log
    inicio = time.perf_counter()
    with open(carpeta / FICHERO_LOG, "w") as log:
        resultado = subprocess.run(comando, cwd=carpeta, stdout=log,
                                   stderr=subprocess.STDOUT,
                                   env={**os.environ, **entorno_extra})
    duracion = time.perf_counter() - inicio
    (carpeta / FICHERO_TIEMPO).write_text(f"{duracion:.3f}\n")

    if resultado.returncode != 0:
        print(f"  AVISO: Castro terminó con error (código {resultado.returncode}). "
              f"Mira {carpeta / FICHERO_LOG}")
    else:
        print(f"  Terminado en {duracion:.1f} s")


def resumen_caso(n_cell, max_level, dimension=1):
    """Datos de un caso para el CSV (vacíos si no hay plotfiles o tiempo)."""
    carpeta = CARPETA_RUNS / nombre_caso(n_cell, max_level, dimension)
    plotfile = ultimo_plotfile(carpeta)
    fichero_tiempo = carpeta / FICHERO_TIEMPO
    return {
        "caso": nombre_caso(n_cell, max_level, dimension),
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
    parser = argparse.ArgumentParser(description="Lanza los casos de Sedov con Castro.")
    parser.add_argument("--dimension", type=int, choices=(1, 2, 3), default=1,
                        help="1 = esférico 1D, 2 = cilíndrico RZ, 3 = cartesiano (por defecto 1)")
    parser.add_argument("--solo-resumen", action="store_true",
                        help="no ejecuta Castro; solo comprueba los casos y escribe el CSV")
    args = parser.parse_args()
    dimension = args.dimension
    resumen_csv = CONFIGURACION[dimension]["csv"]

    casos = lista_casos(dimension)

    if not args.solo_resumen:
        # De menor a mayor malla base: los casos caros (n_cell grande) al final
        for n_cell, max_level in sorted(casos, key=lambda caso: caso[0]):
            nombre = nombre_caso(n_cell, max_level, dimension)
            if caso_terminado(CARPETA_RUNS / nombre):
                print(f"{nombre}: ya tiene el plotfile final, se salta.")
                continue
            print(f"{nombre}: ejecutando Castro...", flush=True)
            ejecutar_caso(n_cell, max_level, dimension)

    # Comprobación final de todos los casos
    print("\nComprobación del tiempo final:")
    filas = [resumen_caso(n_cell, max_level, dimension) for n_cell, max_level in casos]
    incompletos = []
    for fila in filas:
        if llego_al_final(fila["t_final"] if fila["t_final"] != "" else None):
            print(f"  OK  {fila['caso']}: t = {fila['t_final']:g}, {fila['pasos']} pasos")
        else:
            incompletos.append(fila["caso"])
            print(f"  AVISO: el caso {fila['caso']} NO llegó a t = {T_FINAL} "
                  f"(t final = {fila['t_final'] if fila['t_final'] != '' else 'sin plotfiles'})")

    escribir_csv(filas, resumen_csv)
    print(f"\nResumen guardado en: {resumen_csv}")
    if incompletos:
        print(f"ATENCIÓN: {len(incompletos)} caso(s) sin terminar: {', '.join(incompletos)}")


if __name__ == "__main__":
    main()
