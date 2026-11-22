"""Imprime la constante de Sedov xi0 = R / (E t^2 / rho0)^(1/5) en esférica.

Uso:
    python src/calcular_xi0.py
"""

from sedov_exacta import radio_choque

GAMMA = 1.4
ENERGIA = 1.0
DENSIDAD_AMBIENTE = 1.0


def calcular_xi0(t):
    """xi0 a partir del radio del choque exacto en el tiempo t."""
    radio = radio_choque(t, ENERGIA, DENSIDAD_AMBIENTE, GAMMA, "esferica")
    return float(radio / (ENERGIA * t**2 / DENSIDAD_AMBIENTE) ** 0.2)


if __name__ == "__main__":
    # xi0 no debe depender del tiempo: lo calculamos en dos tiempos distintos
    for t in (0.01, 1.0):
        print(f"gamma = {GAMMA}, esférica, t = {t:g}:  xi0 = {calcular_xi0(t):.6f}")
