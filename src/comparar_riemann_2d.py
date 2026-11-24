"""Compara el caso 2D n64 con dos resolvedores de Riemann de Castro.

Uso:
    python src/comparar_riemann_2d.py

  - 2d_rz_n64_L0:          castro.riemann_solver = 0 (Colella-Glaz-Ferguson, el
                           valor por defecto, el mismo que en 1D)
  - 2d_rz_n64_L0_riemann1: castro.riemann_solver = 1 (Colella-Glaz, el que trae
                           inputs.2d.sph_in_cylcoords)
El resto de opciones es idéntico (ver comando.txt de cada carpeta).

Compara el L1 relativo de volumen (de convergencia_2d.py), el radio del choque
por direcciones (de radio_choque_2d.py) y el tiempo de ejecución.
Guarda results/comparacion_riemann_2d.csv.
"""

import csv
from pathlib import Path

from convergencia_2d import VARIABLES, analizar_caso_2d
from ejecutar_casos import CARPETA_RUNS, FICHERO_TIEMPO
from radio_choque_2d import DIRECCIONES, analizar_caso

CARPETA_RESULTADOS = Path(__file__).resolve().parent.parent / "results"
CASOS = {"2d_rz_n64_L0": 0, "2d_rz_n64_L0_riemann1": 1}


def main():
    filas = []
    for nombre, resolvedor in CASOS.items():
        tiempo = float((CARPETA_RUNS / nombre / FICHERO_TIEMPO).read_text())
        caso = {"caso": nombre, "n_cell": 64, "max_level": 0, "tiempo_ejecucion_s": tiempo}
        l1 = analizar_caso_2d(caso)
        radio_final = analizar_caso(nombre)[-1]  # último plotfile, t = 0.01
        fila = {"caso": nombre, "riemann_solver": resolvedor, "tiempo_ejecucion_s": tiempo,
                "E_explosion": l1["E_explosion"]}
        for var in VARIABLES:
            fila[f"L1rel_vol_{var}"] = l1[f"L1rel_vol_{var}"]
        for direccion in DIRECCIONES:
            fila[f"R_{direccion}"] = radio_final[f"R_{direccion}"]
            fila[f"error_neto_rel_{direccion}"] = radio_final[f"error_neto_rel_{direccion}"]
        fila["R_exacto"] = radio_final["R_exacto"]
        filas.append(fila)

    with open(CARPETA_RESULTADOS / "comparacion_riemann_2d.csv", "w", newline="") as fichero:
        escritor = csv.DictWriter(fichero, fieldnames=list(filas[0]))
        escritor.writeheader()
        escritor.writerows(filas)

    print("2D RZ, n_cell = 64, t = 0.01:")
    for clave in list(filas[0])[1:]:
        valores = [f[clave] for f in filas]
        if isinstance(valores[0], float):
            cambio = (valores[1] - valores[0]) / abs(valores[0]) if valores[0] else float("nan")
            print(f"  {clave:28s} {valores[0]:12.5g} {valores[1]:12.5g}   ({cambio:+.1%})")
        else:
            print(f"  {clave:28s} {valores[0]:>12} {valores[1]:>12}")


if __name__ == "__main__":
    main()
