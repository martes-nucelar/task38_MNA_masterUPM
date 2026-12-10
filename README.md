# Task 38 — Onda de choque de Sedov–Taylor con Castro

Trabajo individual del máster en Métodos Numéricos Avanzados (UPM).

## Objetivo
Validar el código hidrodinámico [Castro](https://github.com/AMReX-Astro/Castro) comparándolo con la
solución exacta de Sedov (gas ideal con γ = 1,4) en tres geometrías:
- 1D esférica, dominio [0, 1];
- 2D cilíndrica (RZ), dominio [0, 0,5]²;
- 3D cartesiana, dominio [0,25, 0,75]³ (lado 0,5, explosión en el centro). Por eso n = 128 da
  dx = 1/256, y el AMR 3D (base n = 16, dx = 1/32, más 3 niveles) llega a la misma celda fina, 1/256.

Se estudian los perfiles, el radio del choque R(t), el error L1 frente a la resolución y a los
niveles de AMR, y la conservación de la energía. Castro se usa sin modificar; todo el análisis
está hecho en Python.

## Estructura
| Carpeta / fichero | Contenido |
|---|---|
| `src/` | Scripts de Python: lanzar los casos (`ejecutar_casos.py`), solución exacta (`sedov_exacta.py`) y análisis |
| `tests/` | Tests (pytest) |
| `results/` | Figuras (PNG) y tablas (CSV) |
| `runs/` | Una carpeta por simulación. En Git solo están `comando.txt`, el `inputs` y `tiempo_ejecucion.txt`; los plotfiles y checkpoints (unos 3,2 GB) no se suben |
| `report/` | Informe (`informe.tex` y el PDF compilado, `informe.pdf`), registro de uso de Claude (`claude_log.md`) y notas de los parámetros |
| `run_all.py` | Regenera todos los resultados con un solo comando |

## Requisitos

### Castro 26.10
Castro, AMReX y Microphysics en su versión 26.10:

| Repositorio | Etiqueta | Commit |
|---|---|---|
| Castro | 26.10 | `371ba40de0ef71963fa8f185d45c7d54e84ec041` |
| AMReX (`external/amrex`) | 26.10 | `015c14b65715b277fbc54706ebe7455b196d2254` |
| Microphysics (`external/Microphysics`) | 26.10 | `99b9b47cdb6d0d459deefeacdd4d78639bbd5f93` |

Además hacen falta:
- g++ (se usó la versión 13.3);
- `make`;
- el paquete `python-is-python3`, porque los scripts de compilación de Castro llaman a `python`.

No hace falta MPI.

```bash
sudo apt install build-essential python-is-python3
git clone --recursive --branch 26.10 https://github.com/AMReX-Astro/Castro.git ~/software/Castro
cd ~/software/Castro/Exec/hydro_tests/Sedov
make DIM=1 USE_MPI=FALSE -j4                 # -> Castro1d.gnu.ex
make DIM=2 USE_MPI=FALSE -j4                 # -> Castro2d.gnu.ex
make DIM=3 USE_MPI=FALSE USE_OMP=TRUE -j4    # -> Castro3d.gnu.OMP.ex (OpenMP)
```

Estas son las opciones exactas que usamos. Se pueden comprobar con `./Castro3d.gnu.OMP.ex --describe`.

**Otra ruta para Castro.** Por defecto los scripts buscan Castro en `~/software/Castro`. Si está en
otro sitio, indica su raíz con la variable de entorno `CASTRO_HOME`:
```bash
export CASTRO_HOME=/ruta/a/Castro
```
La usan `src/ejecutar_casos.py` y `run_all.py`. Castro usa una variable con el mismo nombre al
compilar, así que conviene que apunte a la misma carpeta.

### Entorno de Python (3.12)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
`requirements.txt` fija las versiones usadas: numpy, scipy, matplotlib, yt y pytest, y ExactPack
instalado desde un commit concreto de git.

## Simulaciones
```bash
python run_all.py --simular
```
Lanza las simulaciones que no tengan su plotfile final y después hace todo el análisis. Las que ya
están terminadas se saltan; no se borra nada. Antes de empezar muestra el tiempo estimado.

También se pueden lanzar por partes:
- `python src/ejecutar_casos.py --dimension 1` (también `2` o `3`);
- `python src/deposito_energia.py --ejecutar`.

Tiempos medidos en un portátil con Intel Core i7-11390H (4 núcleos, 8 hilos) y 15 GB de RAM;
el 3D con 6 hilos OpenMP:

| Bloque | Casos | Tiempo |
|---|---|---|
| 1D esférico (n = 32 … 1024 y AMR) | 9 | 3 s |
| 2D RZ (n = 16 … 256 y AMR) | 8 | 3 min |
| 3D cartesiano (n = 16 … 128 y AMR) | 7 | 59 min (n128: 42 min) |
| Depósito de energía y resolvedor de Riemann | 9 | 11 min |
| Extra: espacio-tiempo (1D n1024, un plotfile cada 0.0001), arranque y t0 (1D n1024, r_init = 0.03 y 0.06, un plotfile cada 0.0001) y prueba inicial (`prueba_1d_sph`) | 4 | 5 s |
| **Total** | **37** | **≈ 73 min** |

Los tiempos son la suma de los `tiempo_ejecucion.txt` de cada carpeta de `runs/`. La prueba inicial
no tiene ese fichero (se lanzó a mano, antes de `ejecutar_casos.py`); su tiempo, 0,25 s, es el de
CPU que anota Castro en `sedov_1d_sph_plt00130/job_info`.

**Memoria y hilos del 3D.**
- `ejecutar_casos.py` fija `OMP_NUM_THREADS=6`. En este procesador son más hilos que núcleos físicos (4), así que el reparto de trabajo entre hilos no es ideal, y los tiempos del 3D dependen de la máquina.
- El caso n128 (128³ = 2,1 millones de celdas) usa unos 2 GB de RAM. Es una estimación: Castro no anota la memoria en su log.
- Un caso n256 no es viable en un portátil: tendría 8 veces más celdas (unos 16 GB) y el doble de pasos, unas 11 h.

## Regenerar figuras y tablas
```bash
python run_all.py
```
Sin `--simular` no lanza Castro. Hace lo siguiente:
1. Ejecuta los tests.
2. Comprueba que están todas las simulaciones.
3. Ejecuta los scripts de análisis en orden.
4. Comprueba que existen todas las figuras que cita `report/informe.tex`.

Si algo falla o falta, se para y termina con código 1. Con las simulaciones ya hechas, la última ejecución tardó
6,8 min (la mayor parte, el 3D, el depósito de energía y el arranque).

## Informe y registro de uso de Claude
- Informe: `report/informe.tex`, y compilado en `report/informe.pdf`. Las figuras se toman de `results/`.
- Registro de uso de Claude (prompts, errores detectados y cómo se corrigieron): `report/claude_log.md`.

## Resultados principales
El error L1 es relativo y ponderado por volumen: ∑|q − q_exacta|·V / ∑|q_exacta|·V, sumando las celdas con s ≤ 1,25 R (s = radio esférico, R = radio exacto del choque).

1. **Energía.** La energía total se conserva a precisión de máquina (cambio relativo de 1e-13 a 1e-15). La única excepción es el 3D más grueso (n = 16, sin AMR): el choque está tan repartido que su parte delantera llega al borde del dominio, sale un poco de gas y se pierde un 3e-5 de la energía. La energía depositada depende de la malla (0,82–1,05), así que cada caso se compara con la exacta de su energía real.
2. **Error L1 de la densidad en la malla más fina.** 0,094 en 1D (dx = 1/1024), 0,125 en 2D (dx = 1/512) y 0,165 en 3D (dx = 1/256). Con la misma celda (dx = 1/256): 1D 0,199, 2D 0,180 y 3D 0,165; el 3D no tiene más error.
3. **Orden de convergencia en mallas finas.** En 1D, de 256 a 1024 celdas (tabla de convergencia del informe): ≈ 0,5 en densidad (0,45–0,61), porque el error se concentra en el pico del choque; ≈ 0,8 en presión (0,72–0,80) y ≈ 1 en velocidad (0,86–0,97). En 2D y 3D la densidad también baja con orden ≈ 0,5.
4. **AMR.** Iguala el error de la malla uniforme con la misma celda fina. En el 3D más fino tarda 3,5 veces menos (722 s frente a 2498 s, con 6 hilos); en 1D no se gana nada.
5. **Anisotropía.** En la diagonal el choque va por detrás que en los ejes: un 11 % del radio con dx = 1/128 y un 3 % con dx = 1/256, igual en 2D que en 3D. Es un efecto del esquema numérico que se reduce al refinar.
