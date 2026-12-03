"""Perfil frente al radio esférico de un plotfile de Castro 2D cilíndrico (RZ) o 3D cartesiano.

En 3D cartesiano (celdas_cartesianas) cada celda es un cubo de volumen dx·dy·dz
y el radio esférico se mide desde el centro del dominio. El resto (bins,
media y dispersión ponderadas por volumen) es igual que en RZ.

Uso:
    python src/promedio_radial.py runs/2d_rz_n64_L0/sedov_2d_sph_in_cyl_plt00337

En RZ cada celda es un anillo alrededor del eje z: su posición es (r, z), donde
r es la distancia al eje. El radio esférico, medido desde el centro de la
explosión (0, 0), es s = sqrt(r² + z²).

Para obtener un perfil frente a s agrupamos las celdas en "bins" (intervalos)
de s de anchura igual a la celda más fina. En cada bin calculamos:
  - la media ponderada por el volumen de cada celda, y
  - la dispersión (desviación típica ponderada por volumen).
Si Castro conservara perfectamente la simetría esférica, todas las celdas con
el mismo s tendrían el mismo valor. La dispersión mide cuánto se aleja de eso.

Ojo: aunque el campo fuera perfectamente esférico, la dispersión no sería 0
exactamente, porque las celdas de un mismo bin tienen s algo distintos (hasta
una anchura de bin). Esa parte es del orden de |df/ds| · dx / sqrt(12) y tiende
a 0 al refinar la malla. Solo un campo constante da dispersión 0 exacta.

Unidades: problema adimensional.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # dibuja en fichero, sin abrir ventanas
import matplotlib.pyplot as plt
import numpy as np
import yt

CARPETA_RESULTADOS = Path(__file__).resolve().parent.parent / "results"


def volumen_celda_rz(r, dr, dz):
    """Volumen del anillo de una celda RZ: pi (r_der² - r_izq²) dz = 2 pi r dr dz."""
    return 2.0 * np.pi * r * dr * dz


def celdas_rz(ds):
    """Celdas reales (hoja) de un plotfile 2D RZ, con su volumen y radio esférico.

    Igual que en 1D, ds.all_data() da en cada zona solo la celda del nivel AMR
    más fino que existe allí. Usamos .d para quitar las unidades (adimensional).
    """
    datos = ds.all_data()
    r = datos["index", "r"].d
    z = datos["index", "z"].d
    dr = datos["index", "dr"].d
    dz = datos["index", "dz"].d
    velocidad_r = datos["boxlib", "x_velocity"].d  # x es r (hacia fuera del eje)
    velocidad_z = datos["boxlib", "y_velocity"].d  # y es z (a lo largo del eje)
    s = np.sqrt(r**2 + z**2)
    return {
        "r": r, "z": z, "dr": dr, "dz": dz,
        "volumen": volumen_celda_rz(r, dr, dz),
        "s": s,
        "densidad": datos["boxlib", "density"].d,
        "presion": datos["boxlib", "pressure"].d,
        "velocidad_r": velocidad_r,
        "velocidad_z": velocidad_z,
        # componente de la velocidad en la dirección radial esférica (hacia fuera)
        "velocidad_s": (velocidad_r * r + velocidad_z * z) / s,
    }


def celdas_cartesianas(ds):
    """Celdas reales (hoja) de un plotfile 3D cartesiano, con su volumen y radio esférico.

    La explosión está en el centro del dominio (Castro la pone ahí en cartesianas:
    Exec/hydro_tests/Sedov/problem_initialize.H:16-22). Medimos todo desde ese centro.
    """
    datos = ds.all_data()
    centro = 0.5 * (ds.domain_left_edge.d + ds.domain_right_edge.d)
    x = datos["index", "x"].d - centro[0]
    y = datos["index", "y"].d - centro[1]
    z = datos["index", "z"].d - centro[2]
    dx = datos["index", "dx"].d
    dy = datos["index", "dy"].d
    dz = datos["index", "dz"].d
    u = datos["boxlib", "x_velocity"].d
    v = datos["boxlib", "y_velocity"].d
    w = datos["boxlib", "z_velocity"].d
    s = np.sqrt(x**2 + y**2 + z**2)
    return {
        "x": x, "y": y, "z": z, "dx": dx, "dy": dy, "dz": dz,
        "volumen": dx * dy * dz,
        "s": s,
        "densidad": datos["boxlib", "density"].d,
        "presion": datos["boxlib", "pressure"].d,
        # componente radial de la velocidad: proyección sobre la dirección hacia fuera
        "velocidad_s": (u * x + v * y + w * z) / s,
    }


def perfil_radial(s, q, volumen, ancho_bin):
    """Media y dispersión de q, ponderadas por volumen, en bins de s.

    El bin k contiene las celdas con k·ancho <= s < (k+1)·ancho.
    Devuelve un diccionario con, para cada bin:
      s_centro  : centro del bin,
      s_medio   : s medio de sus celdas (ponderado por volumen); es mejor
                  abscisa que el centro porque las celdas no se reparten por igual,
      media     : media de q ponderada por volumen,
      dispersion: desviación típica de q ponderada por volumen,
      n_celdas  : número de celdas.
    Los bins sin celdas tienen NaN.
    """
    indice = np.floor(s / ancho_bin).astype(int)
    n_bins = indice.max() + 1

    # np.bincount suma los pesos de las celdas que caen en cada bin
    volumen_bin = np.bincount(indice, weights=volumen, minlength=n_bins)
    n_celdas = np.bincount(indice, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        media = np.bincount(indice, weights=volumen * q, minlength=n_bins) / volumen_bin
        s_medio = np.bincount(indice, weights=volumen * s, minlength=n_bins) / volumen_bin
        desviacion2 = (np.bincount(indice, weights=volumen * (q - media[indice]) ** 2,
                                   minlength=n_bins) / volumen_bin)
    vacio = n_celdas == 0
    media[vacio] = np.nan
    s_medio[vacio] = np.nan
    desviacion2[vacio] = np.nan
    return {
        "s_centro": (np.arange(n_bins) + 0.5) * ancho_bin,
        "s_medio": s_medio,
        "media": media,
        "dispersion": np.sqrt(desviacion2),
        "n_celdas": n_celdas,
    }


def main():
    parser = argparse.ArgumentParser(description="Perfil radial de un plotfile 2D RZ.")
    parser.add_argument("plotfile")
    args = parser.parse_args()
    ruta = Path(args.plotfile)

    yt.set_log_level(40)
    ds = yt.load(str(ruta))
    if ds.dimensionality == 3:
        celdas = celdas_cartesianas(ds)
        ancho = celdas["dx"].min()
    else:
        celdas = celdas_rz(ds)
        ancho = min(celdas["dr"].min(), celdas["dz"].min())
    print(f"t = {float(ds.current_time.d):g}, {len(celdas['s'])} celdas, bins de anchura {ancho:g}")

    fig, ejes = plt.subplots(3, 1, sharex=True, figsize=(6, 8))
    for eje, (clave, etiqueta) in zip(ejes, [("densidad", r"$\rho$"), ("presion", r"$p$"),
                                             ("velocidad_s", r"$u_s$")]):
        perfil = perfil_radial(celdas["s"], celdas[clave], celdas["volumen"], ancho)
        eje.plot(perfil["s_medio"], perfil["media"], "-", linewidth=1)
        eje.fill_between(perfil["s_medio"], perfil["media"] - perfil["dispersion"],
                         perfil["media"] + perfil["dispersion"], alpha=0.3,
                         label="± dispersión")
        eje.set_ylabel(etiqueta)
        eje.grid(alpha=0.3)
    ejes[0].legend(fontsize=8)
    ejes[-1].set_xlabel(r"$s = \sqrt{r^2 + z^2}$")
    geometria = "3D cartesiano" if ds.dimensionality == 3 else "2D RZ"
    ejes[0].set_title(f"Promedio radial ({geometria}), t = {float(ds.current_time.d):g}")
    fig.tight_layout()
    salida = CARPETA_RESULTADOS / f"perfil_radial_{ruta.parent.name}_{ruta.name}.png"
    salida.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(salida, dpi=150)
    print(f"Figura guardada en: {salida}")


if __name__ == "__main__":
    main()
