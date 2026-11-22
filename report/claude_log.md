# Registro de uso de Claude

Herramientas: Claude (chat en claude.ai) para orientación e instalación; Claude Code en PyCharm para el código.
Versión de Castro usada: 26.10 (AMReX 26.10, Microphysics 26.10).

| Fecha | Prompt (resumen) | Qué produjo Claude | Error encontrado | Cómo se detectó | Solución |
|---|---|---|---|---|---|
| 2026-11-21 | Pasos para instalar y compilar el problema Sedov de Castro (chat) | Comando `make DIM=1 -j4`, copiado de la hoja de la tarea | El GNUmakefile de Sedov activa MPI por defecto y MPI no estaba instalado; la compilación se paró con "Unknown mpi wrapper" | Al ejecutar el comando, make se detuvo con ese mensaje | Compilar sin MPI: `make DIM=1 USE_MPI=FALSE -j4` |
| 2026-11-21 | Mismo paso, segundo intento (chat) | Instrucciones de compilación que no mencionaban dependencias de Python | No avisó de que los scripts de compilación de Castro llaman a `python` y Ubuntu 24.04 solo tiene `python3` | make falló con "/usr/bin/env: 'python': No such file or directory" (error 127) | `sudo apt install python-is-python3` y recompilar |
| 2026-11-21 | Por qué se subió .idea/ al repositorio (chat) | Diagnóstico: "seguramente tu .gitignore no tiene la línea .idea/" | Diagnóstico falso: el .gitignore sí la tenía. La causa real es que PyCharm ("Create Git repository") había añadido .idea/ a Git antes de crear el .gitignore, y .gitignore no afecta a ficheros ya añadidos | `cat .gitignore` mostraba la línea `.idea/` | `git rm -r --cached .idea` y commit |
| 2026-11-21 | Arreglar "claude: command not found" tras instalar Claude Code (chat) | Añadir ~/.local/bin al PATH en ~/.bashrc y después reactivar el .venv | Reactivar el venv restaura el PATH guardado en la primera activación y deshace el cambio, así que el comando seguía sin encontrarse | `claude --version` seguía fallando aunque `ls ~/.local/bin/claude` mostraba que el programa existe | Abrir una terminal nueva, que lee el .bashrc corregido antes de activar el venv |
| 2026-11-22 | Plan del script de perfiles 1D, comprobación física del radio del choque (Claude Code) | "Sedov da R ≈ 1.15·(E t²/ρ₀)^(1/5) ≈ 0.18" para γ = 1.4 | El coeficiente 1.15 corresponde a γ = 5/3. Para γ = 1.4 en esférica ξ₀ = 1.0328 (R(0.01) = 0.164): error del 11 % en el radio de referencia | Comparación con una predicción hecha antes (ξ₀ ≈ 1.03 para γ = 1.4); confirmado con ExactPack (alpha = 0.85107, ξ₀ = 1.0328) | Se pidió no meter coeficientes en el código y calcular R(t) con ExactPack |
| 2026-11-22 | Preparar la petición para comparar Castro con la solución exacta (chat) | Instrucción de promediar la solución exacta en cada celda con una media simple de varios puntos | En coordenadas esféricas Castro guarda promedios de volumen (peso r²), no medias simples; la comparación habría sido injusta justo en el choque | Claude Code lo señaló al planificar y preguntó qué promedio usar | Promedio ponderado por volumen (∫q·r²dr / ∫r²dr) y un test adicional con peso r² calculado a mano |

## Notas (no son errores de Claude)
- La hoja de la tarea menciona ficheros `probin`, pero en Castro 26.10 no existen: los parámetros del problema van en el fichero `inputs` (prefijo `problem.`). Comprobado con `ls` en Exec/hydro_tests/Sedov.


