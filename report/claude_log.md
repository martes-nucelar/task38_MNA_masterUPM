# Registro de uso de Claude

Herramientas: Claude (chat en claude.ai) para orientación e instalación; Claude Code en PyCharm para el código.
Versión de Castro usada: 26.10 (AMReX 26.10, Microphysics 26.10).

| Fecha | Prompt (resumen) | Qué produjo Claude | Error encontrado | Cómo se detectó | Solución |
|---|---|---|---|---|---|
| 2026-11-21 | Pasos para instalar y compilar el problema Sedov de Castro (chat) | Comando `make DIM=1 -j4`, copiado de la hoja de la tarea | El GNUmakefile de Sedov activa MPI por defecto y MPI no estaba instalado; la compilación se paró con "Unknown mpi wrapper" | Al ejecutar el comando, make se detuvo con ese mensaje | Compilar sin MPI: `make DIM=1 USE_MPI=FALSE -j4` |
| 2026-11-21 | Mismo paso, segundo intento (chat) | Instrucciones de compilación que no mencionaban dependencias de Python | No avisó de que los scripts de compilación de Castro llaman a `python` y Ubuntu 24.04 solo tiene `python3` | make falló con "/usr/bin/env: 'python': No such file or directory" (error 127) | `sudo apt install python-is-python3` y recompilar |

## Notas (no son errores de Claude)
- La hoja de la tarea menciona ficheros `probin`, pero en Castro 26.10 no existen: los parámetros del problema van en el fichero `inputs` (prefijo `problem.`). Comprobado con `ls` en Exec/hydro_tests/Sedov.