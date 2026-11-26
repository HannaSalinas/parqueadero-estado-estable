"""Cálculo del número de réplicas con la fórmula del curso.

Con n0 réplicas iniciales se calcula el error relativo de la media:
    ER0 = t(α/2, n0-1)·S / (√n0 · X̄)
y el número de réplicas para llegar al error objetivo ER*:
    n = n0 · (ER0 / ER*)²
Como t depende de n, también se calcula el método t iterativo: el menor n
con t(α/2, n-1)·S / (√n · X̄) ≤ ER*, usando la S de las réplicas iniciales.
Se toma el mayor de los dos y nunca menos de n0.
"""

import math

from scipy import stats

from parqueadero import parametros as par
from parqueadero.metricas import intervalo_t

N_MAXIMO = 100_000


def n_t_iterativo(media, desv, *, er_objetivo=par.ER_OBJETIVO,
                  confianza=par.CONFIANZA):
    """Menor n que cumple el error relativo con el valor t de n-1 grados."""
    for num in range(2, N_MAXIMO + 1):
        t_critico = stats.t.ppf(1 - (1 - confianza) / 2, num - 1)
        if t_critico * desv / (math.sqrt(num) * media) <= er_objetivo:
            return num
    return N_MAXIMO


def calcular(valores, *, er_objetivo=par.ER_OBJETIVO,
             confianza=par.CONFIANZA):
    """Réplicas necesarias a partir de las réplicas iniciales.

    Args:
        valores: la variable de respuesta (Wq) en cada réplica inicial.

    Returns:
        Diccionario con n0, media, de, t, me, ER0, n por fórmula, n por t
        iterativo y n requerido.
    """
    resumen = intervalo_t(valores, confianza)
    num = resumen["n"]
    n_formula = math.ceil(num * (resumen["er"] / er_objetivo) ** 2)
    n_iter = n_t_iterativo(resumen["media"], resumen["de"],
                           er_objetivo=er_objetivo, confianza=confianza)
    return {
        "n0": num,
        "media": resumen["media"],
        "de": resumen["de"],
        "t": resumen["t"],
        "me": resumen["me"],
        "er0": resumen["er"],
        "n_formula": n_formula,
        "n_t_iterativo": n_iter,
        "n_requerido": max(num, n_formula, n_iter),
    }
