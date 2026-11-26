"""Criterios de decisión de la guía para P3.

Cada métrica se clasifica en tres niveles:
  * aceptable: por debajo del límite aceptable;
  * intermedio: entre el límite aceptable y el crítico;
  * crítico: por encima del límite crítico.
La utilización es aceptable entre 60 % y 85 % y crítica por encima de 90 %;
por debajo de 60 % se marca como "subutilizado", que no se cuenta como
cumplido pero tampoco implica agregar cajeros.

Regla de decisión: la configuración con menos cajeros que cumpla los cuatro
criterios de servicio (Wq, W, Lq y P(espera > 5 min)) y no tenga ningún
criterio crítico.
"""

from parqueadero import parametros as par

ACEPTABLE = "aceptable"
INTERMEDIO = "intermedio"
CRITICO = "crítico"
SUBUTILIZADO = "subutilizado"


def nivel_servicio(valor, aceptable, critico):
    """Nivel de una métrica de servicio (menor es mejor)."""
    if valor < aceptable:
        return ACEPTABLE
    if valor > critico:
        return CRITICO
    return INTERMEDIO


def nivel_utilizacion(rho):
    """Nivel de la utilización del cajero."""
    if rho > par.RHO_CRITICO:
        return CRITICO
    if rho > par.RHO_ACEPTABLE:
        return INTERMEDIO
    if rho < par.RHO_MINIMO:
        return SUBUTILIZADO
    return ACEPTABLE


def evaluar(metricas):
    """Evalúa una configuración con los cinco criterios.

    Args:
        metricas: diccionario con wq, w, lq, p_espera y rho (medias).

    Returns:
        Diccionario con el nivel de cada criterio, cuántos se cumplen (de 5),
        cuántos de servicio se cumplen (de 4), si hay alguno crítico y si
        cumple la regla de decisión.
    """
    niveles = {clave: nivel_servicio(metricas[clave], aceptable, critico)
               for clave, _, aceptable, critico in par.CRITERIOS_SERVICIO}
    niveles["rho"] = nivel_utilizacion(metricas["rho"])
    servicio = sum(niveles[clave] == ACEPTABLE
                   for clave, *_ in par.CRITERIOS_SERVICIO)
    hay_critico = CRITICO in niveles.values()
    return {
        "wq": metricas["wq"],
        "niveles": niveles,
        "cumple_total": sum(nivel == ACEPTABLE for nivel in niveles.values()),
        "cumple_servicio": servicio,
        "hay_critico": hay_critico,
        "cumple_regla": servicio == len(par.CRITERIOS_SERVICIO)
        and not hay_critico,
    }


def recomendar(evaluaciones):
    """Configuración con menos cajeros que cumple la regla de decisión.

    Args:
        evaluaciones: lista de (Configuracion, evaluación) de una demanda.

    Returns:
        La Configuracion elegida o None si ninguna cumple. Entre las que
        tienen el mismo número de cajeros prefiere la de menor Wq, que es el
        criterio principal para comparar formas de asignación.
    """
    candidatas = [(config.cajeros, ev["wq"], config)
                  for config, ev in evaluaciones if ev["cumple_regla"]]
    return min(candidatas, key=lambda c: c[:2])[2] if candidatas else None
