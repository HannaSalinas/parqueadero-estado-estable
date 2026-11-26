"""Versión vectorizada con la recursión de Lindley (verificación).

Con filas independientes y asignación aleatoria, el cajero de cada usuario
no depende del estado del sistema, así que cada cajero es una cola de un
servidor y la espera cumple la recursión de Lindley:

    Wq(1) = 0
    Wq(n+1) = max(0, Wq(n) + S(n) - T(n+1))

donde S(n) es el servicio del usuario n y T(n+1) el tiempo entre su llegada
y la del siguiente en ese mismo cajero. Si X(n) = S(n) - T(n+1) y C es la
suma acumulada de X con C(1) = 0, la solución cerrada es

    Wq(n) = C(n) - min(C(1), ..., C(n)),

que NumPy calcula sin ciclos con cumsum y minimum.accumulate. Esta versión
no comparte código con el simulador de eventos, por eso sirve para
verificarlo: las dos deben dar las mismas esperas.
"""

import numpy as np

from parqueadero import parametros as par


def esperas_lindley(llegadas, servicios):
    """Esperas en fila de una cola de un servidor, en orden de llegada."""
    llegadas = np.asarray(llegadas, dtype=float)
    servicios = np.asarray(servicios, dtype=float)
    if llegadas.size == 0:
        return np.empty(0)
    incrementos = servicios[:-1] - np.diff(llegadas)
    acumulada = np.concatenate(([0.0], np.cumsum(incrementos)))
    return acumulada - np.minimum.accumulate(acumulada)


def esperas_lindley_matriz(llegadas, servicios):
    """Lindley sobre una matriz: cada fila es una cola independiente.

    Las filas pueden tener distinta longitud si se rellenan al final con
    cualquier valor: la espera del usuario n solo depende de los anteriores,
    así que el relleno no altera las esperas reales.
    """
    llegadas = np.asarray(llegadas, dtype=float)
    servicios = np.asarray(servicios, dtype=float)
    incrementos = servicios[:, :-1] - np.diff(llegadas, axis=1)
    ceros = np.zeros((llegadas.shape[0], 1))
    acumulada = np.concatenate((ceros, np.cumsum(incrementos, axis=1)),
                               axis=1)
    return acumulada - np.minimum.accumulate(acumulada, axis=1)


def cajeros_aleatorios(azar, num_cajeros):
    """Cajero de cada usuario con asignación aleatoria (vectorizado)."""
    return np.minimum((azar * num_cajeros).astype(np.int64), num_cajeros - 1)


def simular_lindley(usuarios, num_cajeros):
    """Esperas y cajeros con asignación aleatoria, sin simular eventos.

    Arma una matriz con una fila por cajero (rellenada al final) y aplica
    Lindley a todas las filas a la vez.

    Returns:
        Tupla (espera, cajero), en el orden de llegada de los usuarios.
    """
    cajero = cajeros_aleatorios(usuarios.azar, num_cajeros)
    orden = np.argsort(cajero, kind="stable")  # por cajero y por llegada
    conteo = np.bincount(cajero, minlength=num_cajeros)
    largo = max(int(conteo.max()), 1)
    columna = np.arange(len(cajero)) - np.repeat(
        np.concatenate(([0], np.cumsum(conteo)[:-1])), conteo)
    llegadas = np.zeros((num_cajeros, largo))
    servicios = np.zeros((num_cajeros, largo))
    llegadas[cajero[orden], columna] = usuarios.llegada[orden]
    servicios[cajero[orden], columna] = usuarios.servicio[orden]
    matriz = esperas_lindley_matriz(llegadas, servicios)
    espera = np.empty(len(cajero))
    espera[orden] = matriz[cajero[orden], columna]
    return espera, cajero


def validar_configuracion(usuarios, num_cajeros, resultado):
    """Diferencia máxima entre las esperas de eventos y las de Lindley."""
    if resultado.asignacion != par.ALEATORIA:
        raise ValueError("Lindley solo aplica a la asignación aleatoria")
    espera, cajero = simular_lindley(usuarios, num_cajeros)
    return {
        "mismos_cajeros": bool(np.array_equal(cajero, resultado.cajero)),
        "dif_max": float(np.max(np.abs(espera - resultado.espera))),
    }
