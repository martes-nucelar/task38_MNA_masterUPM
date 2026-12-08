"""Arranque de la explosión: ¿se observa el adelanto que predice t0?

Uso:
    python src/arranque_t0_1d.py              # analiza
    python src/arranque_t0_1d.py --ejecutar   # antes lanza los casos que falten

Casos: 1D esférico n1024, r_init = 0.03 y 0.06, con un plotfile cada 0.0001
(mismas opciones que 1d_sph_n1024_L0).

La explosión empieza con radio r_dep, no en un punto. Se parece a una explosión
puntual que empezó un tiempo t0 antes, con R_exacto(t0) = r_dep:
    t0 = (r_dep/xi0)^(5/2) · (rho0/E)^(1/2)
y entonces el choque estaría en R_exacto(t + t0) en vez de en R_exacto(t).

Unidades: problema adimensional.
"""

import ejecutar_casos as ec

N_CELL = 1024
PLOT_PER_FINO = 0.0001
R_INITS = (0.03, 0.06)


def casos_arranque():
    """Los dos casos del experimento: r_init, sufijo, cambios y nombre de la carpeta."""
    casos = []
    for r_init in R_INITS:
        sufijo = f"rinit_{f'{r_init:g}'.replace('.', 'p')}_fino"
        casos.append({
            "r_init": r_init, "n_cell": N_CELL, "sufijo": sufijo,
            "cambios": [f"problem.r_init={r_init!r}", f"amr.plot_per={PLOT_PER_FINO!r}"],
            "caso": ec.nombre_caso(N_CELL, 0, 1, sufijo),
        })
    return casos
