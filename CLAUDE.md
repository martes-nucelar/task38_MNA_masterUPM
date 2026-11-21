# Task 38 — Sedov–Taylor blast wave en Castro

Trabajo individual del máster (Métodos Numéricos Avanzados, UPM). Objetivo: validar Castro frente a la
solución exacta de Sedov en 1D esférica, 2D cilíndrica y 3D cartesiana (perfiles, radio del choque R(t),
error L1 frente a resolución y niveles de AMR, conservación de la energía).

## Rutas
- Proyecto: /home/marta/PycharmProjects/task38_MNA_masterUPM
- Castro: /home/marta/software/Castro
- Problema Sedov: /home/marta/software/Castro/Exec/hydro_tests/Sedov

## Versiones
- Castro 26.10, AMReX 26.10, Microphysics 26.10 (según la salida de make)
- Python 3.12 en .venv del proyecto; yt, numpy, scipy, matplotlib, pytest, ExactPack

## Reglas
- Todo el análisis en Python. Castro se ejecuta tal cual, sin modificar.
- Los parámetros del problema van en el fichero inputs con prefijo `problem.` (no hay probin).
- gamma = 1.4 (eos.eos_gamma en inputs.1d.sph, comprobado con grep). La solución exacta debe usar el mismo valor.
- Tests antes de fiarse de un resultado. Un commit por cada paso que funcione.
- Código en src/, tests en tests/ (pytest), figuras y tablas en results/. Nada se escribe dentro de ~/software/Castro.
- No ejecutar `git push`: lo hace la usuaria.

## Simulaciones
- Ejecutable 1D: /home/marta/software/Castro/Exec/hydro_tests/Sedov/Castro1d.gnu.ex (compilado con USE_MPI=FALSE)
- Las simulaciones se ejecutan dentro de runs/<nombre_del_caso>/
- Primera prueba: runs/prueba_1d_sph (plotfiles sedov_1d_sph_plt00000 y sedov_1d_sph_plt00130, t final = 0.01)
- Los plotfiles (*_plt*) y checkpoints (*_chk*) no se suben a Git.

## Cómo trabajar conmigo
- Soy principiante en CFD y sé algo de Python: explica en castellano, con frases sencillas, qué hace cada parte del código.
- Antes de escribir código, propón un plan y espera a que lo apruebe.
- Comentarios del código claros y breves; nombres de variables descriptivos.