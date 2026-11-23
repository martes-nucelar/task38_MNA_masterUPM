# Parámetros del fichero inputs.1d.sph (Castro 26.10, problema Sedov)

Fichero original: ~/software/Castro/Exec/hydro_tests/Sedov/inputs.1d.sph
Primera ejecución: runs/prueba_1d_sph (2026-11-21), 130 pasos hasta t = 0.01.
Todas las magnitudes son adimensionales.

## Tiempo de simulación
| Parámetro | Valor | Significado |
|---|---|---|
| stop_time | 0.01 | Instante final de la simulación |
| max_step | 500 | Número máximo de pasos de tiempo (para lo que llegue antes) |

## Geometría y malla
| Parámetro | Valor | Significado |
|---|---|---|
| geometry.coord_sys | 2 | Coordenadas: 0 = cartesianas, 1 = cilíndricas (r-z), 2 = esféricas (solo r) |
| geometry.prob_lo / prob_hi | 0 / 1 | Dominio de cálculo: r de 0 (centro) a 1 |
| geometry.is_periodic | 0 | Sin contornos periódicos |
| amr.n_cell | 32 | Celdas de la malla base: Δr = 1/32 ≈ 0.031 |

## Condiciones de contorno
| Parámetro | Valor | Significado |
|---|---|---|
| castro.lo_bc | 3 | Simetría en r = 0 (centro de la explosión) |
| castro.hi_bc | 2 | Salida libre (outflow) en r = 1 |

## Física y método numérico
| Parámetro | Valor | Significado |
|---|---|---|
| castro.do_hydro | 1 | Resuelve las ecuaciones de Euler (fluido compresible) |
| castro.do_react | 0 | Sin reacciones |
| castro.ppm_type | 1 | Reconstrucción PPM (método parabólico por partes) |
| eos.eos_gamma | 1.4 | Gas ideal con γ = cp/cv = 1.4. La solución exacta debe usar el mismo γ |
| eos.eos_assume_neutral | 1 | Gas neutro (no ionizado), afecta al cálculo de la temperatura |

## Paso de tiempo
| Parámetro | Valor | Significado |
|---|---|---|
| castro.cfl | 0.5 | Número de Courant: la onda más rápida avanza como mucho media celda por paso (estabilidad) |
| castro.init_shrink | 0.01 | El primer paso es 100 veces menor de lo normal (arranque violento) |
| castro.change_max | 1.1 | Un paso de tiempo puede crecer como máximo un 10 % respecto al anterior |

## Refinamiento adaptativo (AMR)
| Parámetro | Valor | Significado |
|---|---|---|
| amr.max_level | 3 | Hasta 3 niveles por encima de la malla base |
| amr.ref_ratio | 2 2 2 2 | Cada nivel tiene celdas 2 veces más pequeñas. Celda más fina: 1/(32·2³) = 1/256 ≈ 0.004 |
| amr.regrid_int | 2 | Cada 2 pasos se recalcula dónde refinar (el choque se mueve) |
| amr.blocking_factor | 8 | Las zonas refinadas tienen tamaños múltiplos de 8 celdas |
| amr.max_grid_size | 256 | Tamaño máximo de cada bloque de malla |
| amr.refinement_indicators | denerr dengrad presserr pressgrad | Criterios de refinamiento (abajo) |
| refine.denerr / presserr | value_greater = 3 | Refina donde densidad > 3 o presión > 3 |
| refine.dengrad / pressgrad | gradient = 0.01 | Refina donde la densidad o la presión cambian bruscamente entre celdas vecinas. PENDIENTE: confirmar en la documentación si es salto absoluto o relativo |

## Salidas
| Parámetro | Valor | Significado |
|---|---|---|
| amr.plot_file | sedov_1d_sph_plt | Prefijo de los plotfiles (las "fotos" de la solución) |
| amr.plot_int | 1000 | Un plotfile cada 1000 pasos → solo hubo inicial y final. Para medir R(t) hay que guardar muchos más |
| amr.derive_plot_vars | ALL | Guarda también variables derivadas (presión, velocidad, etc.) |
| amr.check_file / check_int | sedov_1d_sph_chk / 1000 | Checkpoints para poder reanudar una simulación |
| castro.sum_interval | 1 | Cada paso imprime sumas globales (masa, energía): útil para comprobar la conservación |
| castro.v, amr.v | 1 | Nivel de detalle de los mensajes en pantalla |

## Parámetros del problema de Sedov
| Parámetro | Valor | Significado |
|---|---|---|
| problem.exp_energy | 1.0 | Energía de la explosión, E |
| problem.dens_ambient | 1.0 | Densidad del gas en reposo, ρ0 |
| problem.p_ambient | 1e-5 | Presión del gas en reposo: casi cero, porque Sedov supone un gas frío |
| problem.r_init | 0.01 | Radio de la esfera donde se deposita la energía inicial |
| problem.nsub | 10 | Subdivisiones por celda para calcular qué fracción de cada celda cae dentro de r_init. PENDIENTE: confirmar en la documentación o el código fuente |

Observación: r_init = 0.01 es menor que una celda de la malla base (0.031) y ocupa unas 2-3 celdas del nivel más fino.

## Valores esperados (para validar)
- Radio del choque: R(t) = ξ0·(E·t²/ρ0)^(1/5), con ξ0 ≈ 1.03 para γ = 1.4 en esférica (PENDIENTE: confirmar con ExactPack). En t = 0.01: R ≈ 0.16.
- Salto de densidad en un choque fuerte: ρ/ρ0 = (γ+1)/(γ-1) = 6. El código dará algo menos porque el pico se suaviza en la malla.

## Observación: energía inicial depositada (pendiente de estudiar)
- En runs/prueba_1d_sph/grid_diag.out, la energía total en t = 0 es 1.0477 en vez de E = 1 (+4.8 %).
- Hipótesis: r_init = 0.01 es menor que una celda y el reparto de la energía en las celdas no da exactamente E.
- Si es así, R esperado = 1.0328·(1.0477·t²)^(1/5) ≈ 0.1652 en t = 0.01, más cerca del 0.166 de Castro.
- Comprobar: ¿cambia la energía inicial con n_cell y max_level?

- RESULTADO (23 nov): la energía inicial depende de la resolución: 0.824 (dr = 1/32, 1/64), 1.048 (1/128, 1/256), 0.988 (1/512, 1/1024).
- Causa (según Claude Code, VERIFICAR en el código de Castro: fichero ... líneas ...): Castro deposita la densidad de energía E/(4/3·π·r_init³) solo en las subceldas (dx/nsub) cuyo centro cae dentro de r_init, así que el volumen que recibe energía no es exactamente el de la esfera.
- Consecuencia: comparamos con la exacta usando E real (error del esquema) y E = 1 (error total).
- Causa (VERIFICADO en Castro 26.10, Exec/hydro_tests/Sedov/problem_initialize_state_data.H, línea 74): `if (dist <= r_init*r_init) pert = true;` → una subcelda (dx/nsub) recibe la energía solo si su centro está dentro de r_init (todo o nada). La energía por volumen es E/(4/3·π·r_init³) (problem_initialize.H, líneas 115 y 122), así que la energía total depositada es E·(r_dep/r_init)³. Comprobado a mano para dx = 1/32 … 1/512.

## Parte 1D
- Castro conserva la energía total a precisión de máquina (|ΔE| < 10⁻¹⁵).
- La energía inicial depositada depende de la resolución (0,82–1,05) por el criterio “todo o nada” de la línea 74. Hay que comparar con la solución exacta de la E real.
- Con E real, los errores L1 convergen con orden ≈ 1 (velocidad), ≈ 0,8 (presión) y ≈ 0,5 (densidad) en mallas finas. El 85 % del error de densidad está en el choque.
- El choque numérico se adelanta ≈ 1,5 celdas finas. El error de R converge con orden 1 (3,7 % → 0,87 %) y el exponente tiende a 0,4 (0,378 → 0,395).
- El AMR (n = 32 + L niveles) da el mismo error que la malla uniforme con la misma celda fina, pero en 1D no ahorra tiempo.