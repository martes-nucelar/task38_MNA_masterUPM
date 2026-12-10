# Task 38 — Sedov–Taylor blast wave en Castro

Trabajo individual del máster (Métodos Numéricos Avanzados, UPM). Objetivo: validar Castro frente a la
solución exacta de Sedov en 1D esférica, 2D cilíndrica y 3D cartesiana (perfiles, radio del choque R(t),
error L1 frente a resolución y niveles de AMR, conservación de la energía).

## Rutas
- Proyecto: /home/marta/PycharmProjects/task38_MNA_masterUPM
- Castro: /home/marta/software/Castro (se puede cambiar con la variable de entorno CASTRO_HOME)
- Problema Sedov: $CASTRO_HOME/Exec/hydro_tests/Sedov
- Informe: report/informe.tex (v3). Registro de uso de Claude: report/claude_log.md (tabla: sin `|` dentro de las celdas)

## Versiones
- Castro, AMReX y Microphysics 26.10 (etiquetas comprobadas con git; commits en el README)
- Ejecutables: Castro1d.gnu.ex y Castro2d.gnu.ex (USE_MPI=FALSE); Castro3d.gnu.OMP.ex (USE_MPI=FALSE USE_OMP=TRUE)
- Python 3.12 en .venv; versiones exactas en requirements.txt (yt, numpy, scipy, matplotlib, pytest, ExactPack desde git)

## Reglas
- Todo el análisis en Python. Castro se ejecuta tal cual, sin modificar.
- Los parámetros del problema van en el fichero inputs con prefijo `problem.` (no hay probin).
- gamma = 1.4 (eos.eos_gamma en los tres inputs). La solución exacta debe usar el mismo valor.
- Tests antes de fiarse de un resultado. Un commit por cada paso que funcione.
- Código en src/, tests en tests/ (pytest), figuras y tablas en results/. Nada se escribe dentro de ~/software/Castro.
- No ejecutar `git push`: lo hace la usuaria.
- Los plotfiles (*_plt*), checkpoints (*_chk*), castro.log, *_diag.out y los .log de runs/ no se suben a Git.

## Cómo se ejecuta todo
- `python run_all.py`: tests, comprueba las 37 simulaciones, regenera todo results/ y comprueba las
  figuras que cita report/informe.tex (unos 7 min).
- `python run_all.py --simular`: antes lanza las simulaciones que falten (todas: unos 73 min). No borra nada.

## Scripts de src/
- `ejecutar_casos.py`: lanza los casos de Castro (`--dimension 1/2/3`, `--solo-resumen`) y escribe results/casos_*d.csv.
- `sedov_exacta.py`: solución exacta y R(t) con ExactPack. `calcular_xi0.py`: imprime ξ0 (1,0328 para γ = 1,4).
- `plot_perfil_1d.py`, `comparar_1d.py`: perfiles 1D de un plotfile y comparación con la exacta.
- `convergencia_1d.py`: L1 frente a dx en 1D (exacta promediada por volumen), coste y error local.
- `radio_choque_1d.py`: R(t) con un localizador por umbral, descontando el sesgo del localizador.
- `promedio_radial.py`: perfil frente al radio esférico de un plotfile 2D RZ o 3D (media y dispersión por volumen).
- `convergencia_2d.py`: L1 relativo de volumen (s ≤ 1,25 R) en 1D y 2D. `convergencia_3d.py`: lo mismo en 3D y la figura 1D/2D/3D.
- `radio_choque_2d.py`: R(t) en eje, ecuador y diagonal. `radio_choque_3d.py`: R(t) en conos de 6° alrededor de ejes y diagonales.
- `comparar_riemann_2d.py`: riemann_solver 0 frente a 1 en 2D n64. `deposito_energia.py`: efecto de r_init (celda, 0,01, 0,03).
- `espacio_tiempo_1d.py`: densidad en el plano (r, t) del 1D n1024 con R(t) exacto. `corte_densidad_3d.py`: densidad en el plano z = 0,5 del 3D n128 (media de las dos capas centrales).
- `arranque_t0_1d.py`: R(t) y t0 efectivo en 1D n1024 con r_init = 0,03 y 0,06 frente a R_exacto(t) y R_exacto(t + t0).

## Casos simulados (t final = 0,01; serie A uniforme, serie B AMR)
- 1D esférica, dominio [0, 1]: A n = 32…1024; B n = 32 con max_level 0–3.
- 2D RZ, dominio [0, 0,5]²: A n = 16…256; B n = 16 con max_level 0–3. Además, n64 con riemann_solver=1.
- 3D cartesiana, dominio [0,25, 0,75]³ (explosión en el centro), 6 hilos OpenMP: A n = 16…128; B n = 16 con max_level 0–3.
  El n128 tarda 42 min y usa unos 2 GB de RAM; n256 no es viable.
- Depósito de energía: r_init = celda y 0,03 en 1D (n256, n1024) y 2D (n64, n256).
- Prueba inicial: runs/prueba_1d_sph (inputs.1d.sph original).
- Espacio-tiempo: runs/1d_sph_n1024_L0_espaciotiempo (como 1d_sph_n1024_L0, con amr.plot_per=0.0001: 101 plotfiles).
- Arranque: runs/1d_sph_n1024_L0_rinit_0p03_fino y _rinit_0p06_fino (r_init = 0,03 y 0,06, amr.plot_per=0.0001).

## Opciones numéricas comunes
- PPM (ppm_type=1), flattening, riemann_solver=0 (en 2D y 3D se fuerzan por línea de comandos), CFL 0,5.
- max_step=1000000; un plotfile cada 0,001 (0,002 en los casos 3D grandes).
- E = 1, ρ0 = 1, p_ambient = 1e-5, r_init = 0,01.

## Resultados principales
- Energía conservada a precisión de máquina, salvo en el 3D n16 sin AMR (el choque llega al borde del dominio, sale un poco de gas y se pierde un 3e-5 de la energía); la energía depositada depende de la malla (0,82–1,05), así que se compara con la exacta de la energía real.
- L1 de la densidad en la malla más fina: 0,094 en 1D (dx = 1/1024), 0,125 en 2D (1/512) y 0,165 en 3D (1/256). Con la misma celda, el 3D no tiene más error.
- Orden de convergencia en mallas finas (1D, 256 a 1024 celdas, tabla del informe): ≈ 0,5 en densidad (0,45–0,61), ≈ 0,8 en presión (0,72–0,80) y ≈ 1 en velocidad (0,86–0,97). En 2D y 3D la densidad también baja con orden ≈ 0,5.
- AMR: el mismo error que la malla uniforme; en el 3D más fino tarda 3,5 veces menos (722 s frente a 2498 s).
- Anisotropía: en la diagonal el choque va por detrás que en los ejes, un 11 % del radio con dx = 1/128 y un 3 % con dx = 1/256, igual en 2D y en 3D (efecto del esquema, que se reduce al refinar).

## Cómo trabajar conmigo
- Soy principiante en CFD y sé algo de Python: explica en castellano, con frases sencillas, qué hace cada parte del código.
- Antes de escribir código, propón un plan y espera a que lo apruebe.
- Comentarios del código claros y breves; nombres de variables descriptivos.
