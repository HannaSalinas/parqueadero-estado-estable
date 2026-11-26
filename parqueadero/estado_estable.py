"""Estado estable y eliminación del estado transitorio.

Tres métodos sobre la serie de esperas en fila (Wq) por usuario:

1. Método del curso (principal), técnica del promedio sobre una variable:
   media acumulada después de cada usuario, media general y bandas
   alrededor de la media general. El sistema es estable cuando la media
   acumulada queda dentro de las bandas y no vuelve a salir; los valores
   iniciales fuera de las bandas se eliminan.
   Ajuste: las bandas son media ± desviación estándar de la serie de medias
   acumuladas. Con media ± varianza (la forma literal) el ancho de la banda
   tiene unidades al cuadrado y cambia con la unidad de medida: con esperas
   menores de un minuto la banda es diminuta y el corte cae casi al final;
   con esperas de decenas de minutos la banda es enorme y el corte cae al
   inicio. La forma literal se conserva para compararla.
2. Método de la guía: medias móviles de ventana 50, varianza móvil de esas
   medias y corte en argmin(varianza) + ventana. Se traduce tal cual para
   compararlo: el mínimo de la varianza puede caer en cualquier parte de la
   corrida, así que el corte puede quedar muy tarde.
3. Método de Welch (validación): promedia las réplicas usuario por usuario,
   suaviza con una media móvil centrada y busca dónde la curva llega a una
   banda de ±5 % alrededor de la media estable. Se reportan dos reglas:
   la primera entrada en la banda y la primera entrada que se mantiene
   dentro de la banda durante una ventana de usuarios seguidos (la oficial
   de Welch, para que el ruido no lo haga cortar antes de tiempo).
"""

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from parqueadero import parametros as par


def media_acumulada(serie):
    """Media de los primeros k valores, para k = 1, ..., n."""
    serie = np.asarray(serie, dtype=float)
    return np.cumsum(serie) / np.arange(1, len(serie) + 1)


def _primer_indice_estable(fuera):
    """Primer índice a partir del cual ningún valor queda fuera."""
    indices = np.flatnonzero(fuera)
    return int(indices[-1] + 1) if indices.size else 0


BANDA_DESVIACION = "desviacion"   # media ± desviación estándar (oficial)
BANDA_VARIANZA = "varianza"       # media ± varianza (forma literal)


@dataclass
class CorteCurso:
    """Resultado del método del curso."""

    acumulada: np.ndarray
    media: float
    ancho: float
    banda: str
    corte: int

    @property
    def banda_inferior(self):
        """Límite inferior de la banda."""
        return self.media - self.ancho

    @property
    def banda_superior(self):
        """Límite superior de la banda."""
        return self.media + self.ancho


def metodo_curso(serie, banda=BANDA_DESVIACION):
    """Técnica del promedio sobre una variable (método del curso).

    Args:
        serie: valores de la variable en orden (Wq de cada usuario o su
            promedio entre réplicas).
        banda: BANDA_DESVIACION (media ± s de las medias acumuladas) o
            BANDA_VARIANZA (media ± s², la forma literal).

    Returns:
        CorteCurso con la media acumulada, la media general, el ancho de la
        banda y el corte (usuarios iniciales a eliminar).
    """
    acumulada = media_acumulada(serie)
    media = float(np.mean(serie))
    varianza = float(np.var(acumulada, ddof=1))
    if banda == BANDA_DESVIACION:
        ancho = float(np.sqrt(varianza))
    elif banda == BANDA_VARIANZA:
        ancho = varianza
    else:
        raise ValueError(f"banda desconocida: {banda}")
    fuera = np.abs(acumulada - media) > ancho
    return CorteCurso(acumulada, media, ancho, banda,
                      _primer_indice_estable(fuera))


@dataclass
class CorteGuia:
    """Resultado del método de la guía."""

    promedios: np.ndarray
    varianzas: np.ndarray
    corte: int


def metodo_guia(serie, ventana=par.VENTANA_GUIA):
    """Traducción vectorizada de determinar_estado_estable de la guía.

    La guía calcula len(datos) - ventana medias móviles y luego
    len(promedios) - ventana varianzas móviles (en ambos ciclos queda fuera
    la última ventana posible); el corte es argmin(varianzas) + ventana.
    """
    serie = np.asarray(serie, dtype=float)
    promedios = sliding_window_view(serie, ventana)[:-1].mean(axis=1)
    varianzas = sliding_window_view(promedios, ventana)[:-1].var(axis=1)
    return CorteGuia(promedios, varianzas, int(np.argmin(varianzas)) + ventana)


def media_movil_welch(promedio, ventana):
    """Media móvil de Welch con ventana w sobre la serie promediada.

    Para i ≤ w (en base 1) promedia los 2i - 1 primeros valores; para
    i > w promedia los 2w + 1 valores centrados en i. Se calcula hasta
    i = m - w.
    """
    promedio = np.asarray(promedio, dtype=float)
    largo = len(promedio) - ventana
    suma = np.concatenate(([0.0], np.cumsum(promedio)))
    indices = np.arange(1, largo + 1)
    radio = np.minimum(indices - 1, ventana)
    return (suma[indices + radio] - suma[indices - radio - 1]) \
        / (2 * radio + 1)


@dataclass
class CorteWelch:
    """Resultado del método de Welch.

    Attributes:
        promedio: serie promediada entre réplicas.
        movil: media móvil de Welch.
        referencia: media estable (promedio de la segunda mitad de movil).
        tolerancia: ancho relativo de la banda.
        sostener: usuarios seguidos que la curva debe quedarse en la banda.
        corte_primera: primera entrada en la banda.
        corte: primera entrada que se mantiene `sostener` usuarios (oficial).
    """

    promedio: np.ndarray
    movil: np.ndarray
    referencia: float
    tolerancia: float
    sostener: int
    corte_primera: int
    corte: int


def _primera_racha(dentro, largo):
    """Primer índice donde empieza una racha de `largo` valores True."""
    if largo <= 1:
        indices = np.flatnonzero(dentro)
        return int(indices[0]) if indices.size else len(dentro)
    rachas = sliding_window_view(dentro, largo).all(axis=1)
    indices = np.flatnonzero(rachas)
    return int(indices[0]) if indices.size else len(dentro)


def metodo_welch(matriz, ventana=par.VENTANA_WELCH,
                 tolerancia=par.TOLERANCIA_WELCH,
                 sostener=par.SOSTENER_WELCH):
    """Método de Welch sobre una matriz réplicas × usuarios.

    La media estable de referencia es el promedio de la curva suavizada en
    su segunda mitad; la banda es referencia·(1 ± tolerancia).
    """
    promedio = np.asarray(matriz, dtype=float).mean(axis=0)
    movil = media_movil_welch(promedio, ventana)
    referencia = float(movil[len(movil) // 2:].mean())
    dentro = np.abs(movil - referencia) <= tolerancia * abs(referencia)
    return CorteWelch(promedio, movil, referencia, tolerancia, sostener,
                      _primera_racha(dentro, 1),
                      _primera_racha(dentro, sostener))


def cortes_por_replica(matriz, ventana=par.VENTANA_GUIA):
    """Cortes del método del curso y de la guía en cada réplica."""
    return [(metodo_curso(fila).corte, metodo_guia(fila, ventana).corte)
            for fila in np.asarray(matriz, dtype=float)]
