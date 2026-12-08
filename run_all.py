"""Regenera todas las figuras y CSV del trabajo a partir de las simulaciones de runs/.

Uso:
    python run_all.py              # tests + análisis + comprobación de las figuras del informe
    python run_all.py --simular    # antes lanza con Castro los casos que falten (hasta ~75 min)
    python run_all.py --sin-tests  # se salta los tests (solo para depurar)

Pasos:
  0. Tests (pytest). Si alguno falla, se para.
  1. Con --simular: lanza los casos sin plotfile final (los terminados se saltan;
     no se borra nada). Avisa antes del tiempo estimado.
     Sin --simular: comprueba que estén todos los casos y, si falta alguno, se para.
  2. Ejecuta los scripts de análisis de src/ en orden (convergencia_3d.py usa
     el CSV de convergencia_2d.py) y se para en el primero que falle.
  3. Comprueba que existen todas las figuras que cita report/informe.tex
     con \\includegraphics.

Castro se busca en $CASTRO_HOME (por defecto ~/software/Castro).
Termina con código 0 si todo ha ido bien y 1 si algo ha fallado o falta.
"""

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
CARPETA_SRC = RAIZ / "src"
INFORME = RAIZ / "report" / "informe.tex"
EXTENSIONES_FIGURA = (".pdf", ".png", ".jpg", ".jpeg", ".eps")

# Caso de prueba inicial (Castro con el inputs.1d.sph original, sin cambios)
CASO_PRUEBA = "prueba_1d_sph"
# Caso 2D con el otro resolvedor de Riemann: (n_cell, max_level, dimensión, sufijo, cambios)
CASO_RIEMANN = (64, 0, 2, "riemann1", ["castro.riemann_solver=1"])
# Caso 1D n1024 con un plotfile cada 0.0001 (diagrama espacio-tiempo); tarda segundos
CASO_ESPACIO_TIEMPO = (1024, 0, 1, "espaciotiempo", ["amr.plot_per=0.0001"])


# ---------- Funciones puras: figuras citadas en el informe ----------

def quitar_comentarios(texto_tex):
    """Quita los comentarios de LaTeX (desde un % que no sea \\% hasta el final de la línea)."""
    return re.sub(r"(?<!\\)%.*", "", texto_tex)


def figuras_citadas(texto_tex):
    """Nombres de las figuras de cada \\includegraphics[...]{nombre}, en orden y sin repetir."""
    nombres = re.findall(r"\\includegraphics\s*(?:\[[^\]]*\])?\s*\{([^}]*)\}",
                         quitar_comentarios(texto_tex))
    return list(dict.fromkeys(n.strip() for n in nombres))


def carpetas_de_figuras(texto_tex, carpeta_tex):
    """Carpetas donde LaTeX busca las figuras: la del .tex y las de \\graphicspath."""
    carpetas = [Path(carpeta_tex)]
    bloque = re.search(r"\\graphicspath\s*\{((?:\s*\{[^}]*\})+)\s*\}", quitar_comentarios(texto_tex))
    if bloque:
        carpetas += [Path(carpeta_tex) / c for c in re.findall(r"\{([^}]*)\}", bloque.group(1))]
    return carpetas


def buscar_figura(nombre, carpetas):
    """Ruta de la figura si existe en alguna carpeta (probando extensiones si no la lleva)."""
    candidatos = [nombre] if Path(nombre).suffix else [nombre + ext for ext in EXTENSIONES_FIGURA]
    for carpeta in carpetas:
        for candidato in candidatos:
            if (carpeta / candidato).is_file():
                return carpeta / candidato
    return None


def figuras_que_faltan(ruta_tex):
    """(figuras citadas, figuras que no se encuentran) de un fichero .tex."""
    texto = Path(ruta_tex).read_text(encoding="utf-8")
    citadas = figuras_citadas(texto)
    carpetas = carpetas_de_figuras(texto, Path(ruta_tex).parent)
    return citadas, [n for n in citadas if buscar_figura(n, carpetas) is None]


# ---------- Casos de Castro que usa el análisis ----------

def casos_necesarios():
    """Lista de (carpeta del caso, cómo lanzarlo) de todas las simulaciones del trabajo."""
    sys.path.insert(0, str(CARPETA_SRC))
    import arranque_t0_1d
    import deposito_energia
    import ejecutar_casos as ec

    casos = []
    for dimension in (1, 2, 3):
        for n_cell, nivel in sorted(ec.lista_casos(dimension), key=lambda c: c[0]):
            casos.append((ec.CARPETA_RUNS / ec.nombre_caso(n_cell, nivel, dimension),
                          (n_cell, nivel, dimension, "", [])))
    for extra in (CASO_RIEMANN, CASO_ESPACIO_TIEMPO):
        n_cell, nivel, dimension, sufijo, _ = extra
        casos.append((ec.CARPETA_RUNS / ec.nombre_caso(n_cell, nivel, dimension, sufijo), extra))
    for caso in deposito_energia.casos_deposito():
        carpeta = ec.CARPETA_RUNS / caso["caso"]
        if carpeta not in [c for c, _ in casos]:  # r_init = 0.01 son los casos de siempre
            casos.append((carpeta, (caso["n_cell"], 0, caso["dimension"], caso["sufijo"],
                                    caso["cambios"])))
    for caso in arranque_t0_1d.casos_arranque():
        casos.append((ec.CARPETA_RUNS / caso["caso"],
                      (caso["n_cell"], 0, 1, caso["sufijo"], caso["cambios"])))
    casos.append((ec.CARPETA_RUNS / CASO_PRUEBA, None))
    return casos


def tiempo_registrado(carpeta):
    """Tiempo que tardó el caso la última vez (tiempo_ejecucion.txt, que está en Git), o None."""
    fichero = Path(carpeta) / "tiempo_ejecucion.txt"
    try:
        return float(fichero.read_text())
    except (OSError, ValueError):
        return None


# ---------- Pasos ----------

def ejecutar(descripcion, argumentos):
    """Ejecuta `python argumentos...` desde la raíz. Devuelve True si termina bien."""
    print(f"\n=== {descripcion}", flush=True)
    inicio = time.perf_counter()
    resultado = subprocess.run([sys.executable, *argumentos], cwd=RAIZ)
    print(f"--- {descripcion}: {time.perf_counter() - inicio:.1f} s", flush=True)
    if resultado.returncode != 0:
        print(f"ERROR en «{descripcion}» (código {resultado.returncode}).")
    return resultado.returncode == 0


def ejecutar_caso_prueba(ec):
    """Castro 1D con el inputs.1d.sph original, en runs/prueba_1d_sph."""
    carpeta = ec.CARPETA_RUNS / CASO_PRUEBA
    carpeta.mkdir(parents=True, exist_ok=True)
    inputs = carpeta / "inputs.1d.sph"
    inputs.write_bytes((ec.CASTRO_SEDOV / "inputs.1d.sph").read_bytes())
    with open(carpeta / "castro.log", "w") as log:
        subprocess.run([str(ec.CONFIGURACION[1]["ejecutable"]), inputs.name], cwd=carpeta,
                       stdout=log, stderr=subprocess.STDOUT, check=True)


def simular(casos):
    """Lanza con Castro los casos que no han terminado. Devuelve True si todos terminan."""
    import ejecutar_casos as ec

    pendientes = [(c, como) for c, como in casos if not ec.caso_terminado(c)]
    if not pendientes:
        print("Todas las simulaciones están terminadas; no se lanza nada.")
        return True
    faltan_ejecutables = [str(ec.CONFIGURACION[d]["ejecutable"]) for d in (1, 2, 3)
                          if not ec.CONFIGURACION[d]["ejecutable"].is_file()]
    if faltan_ejecutables:
        print("No encuentro los ejecutables de Castro (revisa CASTRO_HOME y compila, ver README):")
        print("\n".join(f"  {e}" for e in faltan_ejecutables))
        return False

    tiempos = [tiempo_registrado(c) for c, _ in pendientes]
    total = sum(t for t in tiempos if t is not None)
    print(f"Se van a lanzar {len(pendientes)} simulaciones. Tiempo estimado (de ejecuciones "
          f"anteriores): {total / 60:.0f} min.")
    print("  El 3D n128 tarda por sí solo unos 42 min con 6 hilos (OpenMP) y unos 2 GB de RAM.")
    for (carpeta, _), t in zip(pendientes, tiempos):
        print(f"  {carpeta.name:30s} {'?' if t is None else f'{t:8.1f} s'}")

    for carpeta, como in pendientes:
        print(f"\n=== Castro: {carpeta.name}", flush=True)
        inicio = time.perf_counter()
        if como is None:
            ejecutar_caso_prueba(ec)
        else:
            ec.ejecutar_caso(*como)
        print(f"--- {carpeta.name}: {time.perf_counter() - inicio:.1f} s", flush=True)
        if not ec.caso_terminado(carpeta):
            print(f"ERROR: {carpeta.name} no ha llegado al tiempo final (mira su castro.log).")
            return False
    return True


def comprobar_casos(casos):
    """True si todos los casos tienen su plotfile final."""
    import ejecutar_casos as ec

    faltan = [c.name for c, _ in casos if not ec.caso_terminado(c)]
    if faltan:
        print(f"Faltan {len(faltan)} simulaciones (sin plotfile final):")
        print("\n".join(f"  {n}" for n in faltan))
        print("Lánzalas con: python run_all.py --simular")
        return False
    print(f"Las {len(casos)} simulaciones necesarias están terminadas.")
    return True


def pasos_de_analisis():
    """(descripción, argumentos de python) de cada script de análisis, en orden."""
    import ejecutar_casos as ec

    prueba = ec.ultimo_plotfile(ec.CARPETA_RUNS / CASO_PRUEBA)
    final_2d = ec.ultimo_plotfile(ec.CARPETA_RUNS / "2d_rz_n256_L0")
    pasos = [(f"Resumen de casos {d}D", ["src/ejecutar_casos.py", "--solo-resumen",
                                         "--dimension", str(d)]) for d in (1, 2, 3)]
    pasos += [
        ("Perfiles 1D del caso de prueba", ["src/plot_perfil_1d.py", str(prueba)]),
        ("Comparación 1D con la exacta", ["src/comparar_1d.py", str(prueba)]),
        ("Convergencia 1D", ["src/convergencia_1d.py"]),
        ("Radio del choque 1D", ["src/radio_choque_1d.py"]),
        ("Diagrama espacio-tiempo 1D", ["src/espacio_tiempo_1d.py"]),
        ("Convergencia 2D (y 1D con la misma métrica)", ["src/convergencia_2d.py"]),
        ("Radio del choque 2D", ["src/radio_choque_2d.py"]),
        ("Comparación de resolvedores de Riemann 2D", ["src/comparar_riemann_2d.py"]),
        ("Promedio radial 2D (n256)", ["src/promedio_radial.py", str(final_2d)]),
        ("Depósito de energía", ["src/deposito_energia.py"]),
        ("Arranque de la explosión y t0 efectivo (1D)", ["src/arranque_t0_1d.py"]),
        ("Convergencia 3D", ["src/convergencia_3d.py"]),
        ("Radio del choque 3D", ["src/radio_choque_3d.py"]),
        ("Corte de la densidad 3D (n128)", ["src/corte_densidad_3d.py"]),
    ]
    return pasos


def comprobar_figuras_informe(ruta_tex=INFORME):
    """True si existen todas las figuras citadas (o si no hay informe, con un aviso)."""
    print(f"\n=== Figuras de {os.path.relpath(ruta_tex, RAIZ)}")
    if not ruta_tex.is_file():
        print(f"AVISO: no encuentro {ruta_tex}; no se comprueban las figuras.")
        return True
    citadas, faltan = figuras_que_faltan(ruta_tex)
    if faltan:
        print(f"FALTAN {len(faltan)} de {len(citadas)} figuras citadas:")
        print("\n".join(f"  {n}" for n in faltan))
        return False
    print(f"Están las {len(citadas)} figuras citadas.")
    return True


def main():
    parser = argparse.ArgumentParser(description="Regenera todas las figuras y CSV del trabajo.")
    parser.add_argument("--simular", action="store_true",
                        help="lanza antes con Castro las simulaciones que falten (hasta ~75 min)")
    parser.add_argument("--sin-tests", action="store_true", help="no ejecuta los tests")
    args = parser.parse_args()
    inicio = time.perf_counter()

    if not args.sin_tests and not ejecutar("Tests", ["-m", "pytest", "-q"]):
        return 1

    casos = casos_necesarios()
    if args.simular:
        if not simular(casos):
            return 1
    elif not comprobar_casos(casos):
        return 1

    for descripcion, argumentos in pasos_de_analisis():
        if not ejecutar(descripcion, argumentos):
            return 1

    todo_bien = comprobar_figuras_informe()
    print(f"\nTiempo total: {(time.perf_counter() - inicio) / 60:.1f} min. "
          f"{'Todo correcto.' if todo_bien else 'Faltan figuras del informe.'}")
    return 0 if todo_bien else 1


if __name__ == "__main__":
    sys.exit(main())
