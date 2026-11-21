# Task 38 — Sedov–Taylor blast wave en Castro

## Rutas
- Proyecto: /home/marta/PycharmProjects/task38_MNA_masterUPM
- Castro: /home/marta/software/Castro
- Problema Sedov: /home/marta/software/Castro/Exec/hydro_tests/Sedov

## Versiones
- Castro: (pegar aquí el resultado de `git rev-parse HEAD`)
- AMReX: 015c14b65715b277fbc54706ebe7455b196d2254
- Microphysics: 99b9b47cdb6d0d459deefeacdd4d78639bbd5f93

## Reglas
- Todo el análisis en Python. Castro se ejecuta tal cual, sin modificar.
- Los parámetros del problema van en el fichero inputs con prefijo `problem.` (no hay probin).
- gamma = 1.4 (eos.eos_gamma), igual que las soluciones de referencia.
- Tests antes de fiarse de un resultado. Un commit por cada paso que funcione.