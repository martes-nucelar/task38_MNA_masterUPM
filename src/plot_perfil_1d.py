"""Perfiles 1D (esféricos) de un plotfile de Castro para el problema de Sedov.

Uso:
    python src/plot_perfil_1d.py runs/prueba_1d_sph/sedov_1d_sph_plt00130

Qué hace:
    1. Abre el plotfile con yt e imprime los campos disponibles y el tiempo.
    2. Extrae radio, densidad, presión y velocidad radial de las celdas reales de Castro.
    3. Dibuja los tres perfiles frente al radio y guarda la figura en results/.
    4. Imprime dónde está el máximo de densidad (estimación del radio del choque).

Sobre las unidades:
    Castro trabaja internamente en CGS y yt etiqueta los campos con unidades
    (g/cm**3, erg/cm**3, cm/s...). Pero este problema es adimensional: E = 1,
    rho0 = 1 y dominio [0, 1]. Por eso quitamos las unidades con `.d` y
    tratamos todos los valores como números adimensionales.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # dibuja en fichero, sin abrir ventanas
import matplotlib.pyplot as plt
import numpy as np
import yt

# Carpeta results/ del proyecto (un nivel por encima de src/)
CARPETA_RESULTADOS = Path(__file__).resolve().parent.parent / "results"


def leer_argumentos():
    """Lee la ruta del plotfile y, opcionalmente, la ruta de la figura."""
    parser = argparse.ArgumentParser(description="Perfiles 1D de un plotfile de Castro.")
    parser.add_argument("plotfile", help="ruta del plotfile de Castro (1D esférico)")
    parser.add_argument("--salida", help="ruta del PNG (por defecto en results/)")
    return parser.parse_args()


def abrir_plotfile(ruta):
    """Abre el plotfile con yt y muestra información básica."""
    yt.set_log_level(40)  # solo mensajes de error, para que la salida sea legible
    ds = yt.load(str(ruta))

    print("Campos disponibles en el plotfile:")
    for tipo, nombre in sorted(ds.field_list):
        print(f"  ({tipo}, {nombre})")

    print(f"Tiempo de la simulación: t = {tiempo_simulacion(ds):g}")
    print(f"Geometría: {ds.geometry}, dimensiones: {ds.dimensionality}, "
          f"nivel AMR más fino: {ds.index.max_level}")
    if ds.geometry != "spherical" or ds.dimensionality != 1:
        print("AVISO: el plotfile no parece 1D esférico.")
    return ds


def tiempo_simulacion(ds):
    """Tiempo de la simulación como número (sin unidades)."""
    return float(ds.current_time.d)


def extraer_perfiles(ds):
    """Devuelve las celdas reales de Castro ordenadas por radio.

    Dos formas de sacar los datos con yt:
      - ds.covering_grid(...): crea una malla UNIFORME a un nivel dado. Donde
        Castro solo tiene celdas gruesas, repite su valor en varias celdas
        finas: aparecen puntos que Castro no ha calculado.
      - ds.all_data() (la que usamos): devuelve solo las celdas "hoja", es
        decir, en cada zona la celda del nivel más fino que existe allí. Las
        celdas gruesas tapadas por un nivel más fino se descartan. Cada celda
        tiene su propio radio y su propia anchura (no todas son iguales).
    """
    datos = ds.all_data()

    # .d quita las unidades (ver la nota del principio: valores adimensionales)
    radio = datos["index", "r"].d          # centro de cada celda
    anchura = datos["index", "dr"].d       # anchura de cada celda
    densidad = datos["boxlib", "density"].d
    presion = datos["boxlib", "pressure"].d
    velocidad = datos["boxlib", "x_velocity"].d  # en 1D esférica, x es la dirección radial

    # yt devuelve las celdas agrupadas por malla y nivel: las ordenamos por radio
    orden = np.argsort(radio)
    return {
        "radio": radio[orden],
        "anchura": anchura[orden],
        "densidad": densidad[orden],
        "presion": presion[orden],
        "velocidad": velocidad[orden],
    }


def radio_del_choque(radio, densidad):
    """Radio y valor del máximo de densidad (estimación del radio del choque).

    Es solo una estimación: el pico numérico está a una celda o así del choque real.
    """
    indice_max = np.argmax(densidad)
    return radio[indice_max], densidad[indice_max]


def dibujar_perfiles(perfiles, tiempo, r_choque, ruta_salida):
    """Dibuja densidad, presión y velocidad frente al radio en tres paneles."""
    paneles = [
        ("densidad", r"$\rho$"),
        ("presion", r"$p$"),
        ("velocidad", r"$u_r$"),
    ]
    fig, ejes = plt.subplots(3, 1, sharex=True, figsize=(6, 8))

    for eje, (clave, etiqueta) in zip(ejes, paneles):
        # marcadores pequeños: así se ve cada celda real y su espaciado
        eje.plot(perfiles["radio"], perfiles[clave], "-o", markersize=2, linewidth=1)
        eje.axvline(r_choque, color="gray", linestyle="--", linewidth=1)
        eje.set_ylabel(etiqueta)
        eje.grid(alpha=0.3)

    ejes[-1].set_xlabel(r"$r$")
    ejes[0].set_title(f"Sedov 1D esférico, t = {tiempo:g}")
    fig.tight_layout()

    ruta_salida = Path(ruta_salida)
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta_salida, dpi=150)
    plt.close(fig)
    return ruta_salida


def main():
    args = leer_argumentos()
    ruta_plotfile = Path(args.plotfile)

    ds = abrir_plotfile(ruta_plotfile)
    perfiles = extraer_perfiles(ds)
    print(f"Número de celdas reales (todos los niveles AMR): {len(perfiles['radio'])}")

    r_choque, densidad_max = radio_del_choque(perfiles["radio"], perfiles["densidad"])
    print(f"Máximo de densidad: rho = {densidad_max:.4f} en r = {r_choque:.4f} "
          "(estimación del radio del choque)")

    if args.salida:
        ruta_salida = Path(args.salida)
    else:
        nombre = ruta_plotfile.resolve().name
        ruta_salida = CARPETA_RESULTADOS / f"perfil_1d_{nombre}.png"
    ruta_salida = dibujar_perfiles(perfiles, tiempo_simulacion(ds), r_choque, ruta_salida)
    print(f"Figura guardada en: {ruta_salida}")


if __name__ == "__main__":
    main()
