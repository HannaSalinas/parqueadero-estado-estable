"""Generación de los usuarios de una corrida.

Cada réplica tiene su propia SeedSequence, derivada de
np.random.default_rng(SEMILLA) con spawn. La réplica i recibe siempre la
misma semilla, sin importar cuántas réplicas se corran en total, así que las
n0 réplicas iniciales son las primeras de la corrida final.

Dentro de una réplica hay cuatro flujos independientes (tipo, llegada,
servicio y asignación). Todas las configuraciones (número de cajeros y forma
de asignación) usan los mismos usuarios: son números aleatorios comunes, y
las diferencias entre configuraciones no se deben al azar de la muestra.
Las dos demandas comparten los flujos de tipo, servicio y asignación; solo
cambia cómo se escalan los tiempos entre llegadas.
"""

from dataclasses import dataclass

import numpy as np

from parqueadero import parametros as par


@dataclass(frozen=True)
class Usuarios:
    """Usuarios de una corrida, en orden de llegada.

    Attributes:
        tipo: índice del tipo (0 rápido, 1 normal, 2 lento, 3 muy lento).
        llegada: instante de llegada (min), creciente.
        servicio: duración de la interacción con el cajero (min).
        azar: número uniforme en [0, 1) para elegir cajero.
    """

    tipo: np.ndarray
    llegada: np.ndarray
    servicio: np.ndarray
    azar: np.ndarray

    def __len__(self):
        return len(self.llegada)


def semillas_replicas(num_replicas, semilla=par.SEMILLA):
    """SeedSequence de cada réplica, derivadas de default_rng(semilla)."""
    raiz = np.random.default_rng(semilla).bit_generator.seed_seq
    return raiz.spawn(num_replicas)


def flujos(semilla_replica, cuantos=4):
    """Semillas hijas fijas de una réplica (tipo, llegada, servicio, azar).

    No se usa semilla_replica.spawn() porque spawn cambia el estado del
    objeto: llamarlo dos veces da hijas distintas, y las dos demandas
    dejarían de compartir los números aleatorios. Aquí las hijas se arman
    con la misma entropía y la clave de la réplica más (k,), que es lo que
    haría el primer spawn.
    """
    return [np.random.SeedSequence(semilla_replica.entropy,
                                   spawn_key=semilla_replica.spawn_key + (k,))
            for k in range(cuantos)]


def desde_arreglos(llegada, servicio, tipo=None, azar=None):
    """Arma un objeto Usuarios a partir de listas (útil en las pruebas)."""
    llegada = np.asarray(llegada, dtype=float)
    num = len(llegada)
    return Usuarios(
        tipo=np.zeros(num, dtype=np.int8) if tipo is None
        else np.asarray(tipo, dtype=np.int8),
        llegada=llegada,
        servicio=np.asarray(servicio, dtype=float),
        azar=np.zeros(num) if azar is None else np.asarray(azar, dtype=float),
    )


def sortear_tipos(uniformes, proporcion=par.PROPORCION):
    """Convierte uniformes en tipos con el método de la transformada inversa."""
    acumulada = np.cumsum(proporcion)
    tipos = np.searchsorted(acumulada, uniformes, side="right")
    return np.minimum(tipos, len(proporcion) - 1).astype(np.int8)


def generar(semilla_replica, demanda, num_usuarios=par.N_USUARIOS, *,
            proporcion=par.PROPORCION, media_servicio=par.MEDIA_SERVICIO,
            media_llegada=par.MEDIA_LLEGADA):
    """Genera los usuarios de una réplica para una demanda.

    En la demanda normal (D1) cada usuario nuevo sortea su tipo y luego su
    tiempo hasta la llegada con la media de llegada de su tipo y su servicio
    con la media de servicio de su tipo. En la hora pico (D2) el tiempo entre
    llegadas es exponencial con la tasa total fija y el tipo se sortea igual.

    Args:
        semilla_replica: SeedSequence de la réplica.
        demanda: par.Demanda.
        num_usuarios: usuarios de la corrida.
        proporcion, media_servicio, media_llegada: parámetros por tipo; se
            pueden cambiar para el análisis de sensibilidad.

    Returns:
        Usuarios.
    """
    flujo_tipo, flujo_llegada, flujo_servicio, flujo_azar = (
        np.random.default_rng(hijo) for hijo in flujos(semilla_replica))
    tipo = sortear_tipos(flujo_tipo.random(num_usuarios), proporcion)
    exp_llegada = flujo_llegada.standard_exponential(num_usuarios)
    if demanda.llegadas == "por_tipo":
        entre_llegadas = exp_llegada * media_llegada[tipo]
    else:
        entre_llegadas = exp_llegada / demanda.tasa
    servicio = flujo_servicio.standard_exponential(num_usuarios) \
        * media_servicio[tipo]
    return Usuarios(tipo=tipo, llegada=np.cumsum(entre_llegadas),
                    servicio=servicio, azar=flujo_azar.random(num_usuarios))
