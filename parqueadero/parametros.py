"""Parámetros del problema del parqueadero del centro comercial Supercentro.

Todos los tiempos están en minutos y siguen una distribución exponencial.
Los valores salen de la tabla de la guía del laboratorio:

    Tipo        Media de servicio   Media de llegada   Proporción
    Rápido              1                  3              25 %
    Normal              3                  3              20 %
    Lento               4                  5              27,5 %
    Muy lento           6                  7              27,5 %

El enunciado solo dice que el 55 % de los usuarios son lentos o muy lentos;
la guía reparte ese 55 % en partes iguales (27,5 % y 27,5 %).
"""

from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------
# Tipos de usuario
# ---------------------------------------------------------------------------
TIPOS = ("rapido", "normal", "lento", "muy_lento")
NOMBRES_TIPO = {
    "rapido": "Rápido",
    "normal": "Normal",
    "lento": "Lento",
    "muy_lento": "Muy lento",
}
MEDIA_SERVICIO = np.array([1.0, 3.0, 4.0, 6.0])
MEDIA_LLEGADA = np.array([3.0, 3.0, 5.0, 7.0])
PROPORCION = np.array([0.25, 0.20, 0.275, 0.275])

# ---------------------------------------------------------------------------
# Experimento
# ---------------------------------------------------------------------------
SEMILLA = 2026
N_USUARIOS = 20_000      # usuarios por corrida (simulación no terminal)
N_INICIAL = 10           # réplicas iniciales n0
ER_OBJETIVO = 0.05       # error relativo objetivo para Wq
CONFIANZA = 0.95
VENTANA_GUIA = 50        # ventana de las medias móviles del código de la guía
VENTANA_WELCH = 500      # ventana w del método de Welch
TOLERANCIA_WELCH = 0.05  # banda relativa alrededor de la media estable
SOSTENER_WELCH = 500     # usuarios seguidos dentro de la banda (Welch)
UMBRAL_ESPERA = 5.0      # minutos para P(espera > 5 min)


@dataclass(frozen=True)
class Demanda:
    """Forma de generar las llegadas.

    Attributes:
        codigo: D1 o D2.
        nombre: nombre corto para tablas y figuras.
        llegadas: "por_tipo" si el tiempo hasta la llegada usa la media de
            llegada del tipo del usuario que llega (una sola fila de
            llegadas, como en la actividad 2-M3); "poisson" si la tasa total
            es fija y el tipo se sortea aparte.
        tasa: tasa total de llegadas (usuarios/min) cuando llegadas es
            "poisson"; en "por_tipo" no se usa.
    """

    codigo: str
    nombre: str
    llegadas: str
    tasa: float = 0.0


# Suma de las tasas de los cuatro tipos: 1/3 + 1/3 + 1/5 + 1/7 usuarios/min.
TASA_HORA_PICO = float(np.sum(1.0 / MEDIA_LLEGADA))

D1 = Demanda("D1", "Demanda normal", "por_tipo")
D2 = Demanda("D2", "Hora pico", "poisson", TASA_HORA_PICO)
DEMANDAS = {"D1": D1, "D2": D2}

# ---------------------------------------------------------------------------
# Asignación de usuarios a cajeros
# ---------------------------------------------------------------------------
ALEATORIA = "aleatoria"   # cajero al azar (uniforme), fila propia
CORTA = "corta"           # fila más corta al llegar, fila propia
UNICA = "unica"           # una fila compartida por todos los cajeros
ASIGNACIONES = (ALEATORIA, CORTA, UNICA)
NOMBRES_ASIGNACION = {
    ALEATORIA: "Aleatoria",
    CORTA: "Fila más corta",
    UNICA: "Fila única",
}


@dataclass(frozen=True)
class Configuracion:
    """Una combinación de demanda, número de cajeros y asignación."""

    demanda: str
    cajeros: int
    asignacion: str

    @property
    def codigo(self):
        """Código corto, por ejemplo D1-3-aleatoria."""
        return f"{self.demanda}-{self.cajeros}-{self.asignacion}"


# Número de cajeros que se evalúan en cada demanda. En D1 se incluye 1 cajero
# como referencia; en D2 se sube hasta encontrar los que cumplen los criterios.
CAJEROS_POR_DEMANDA = {"D1": (1, 2, 3, 4), "D2": (3, 4, 5, 6, 7)}
CONFIGURACIONES = tuple(
    Configuracion(dem, num, asig)
    for dem, cajeros in CAJEROS_POR_DEMANDA.items()
    for num in cajeros
    for asig in ASIGNACIONES
)
BASE = Configuracion("D1", 3, ALEATORIA)

# ---------------------------------------------------------------------------
# Criterios de decisión de la guía (P3)
# ---------------------------------------------------------------------------
# Cada criterio: (clave de la métrica, nombre, límite aceptable, límite
# crítico). Entre ambos límites el nivel es "intermedio".
CRITERIOS_SERVICIO = (
    ("wq", "Wq (min)", 3.0, 5.0),
    ("w", "W (min)", 5.0, 8.0),
    ("lq_fila", "Lq por fila (usuarios)", 3.0, 5.0),
    ("p_espera", "P(espera > 5 min)", 0.10, 0.20),
)
# Utilización: aceptable entre 60 % y 85 %, crítica por encima de 90 %.
RHO_MINIMO = 0.60
RHO_ACEPTABLE = 0.85
RHO_CRITICO = 0.90


def momentos_mezcla(proporcion=PROPORCION, medias=MEDIA_SERVICIO):
    """Media, segundo momento y CV² de una mezcla de exponenciales.

    Para una exponencial de media m: E[X] = m y E[X²] = 2m².
    """
    media = float(np.dot(proporcion, medias))
    segundo = float(np.dot(proporcion, 2.0 * medias ** 2))
    cv2 = (segundo - media ** 2) / media ** 2
    return media, segundo, cv2


def tasa_llegadas(demanda, proporcion=PROPORCION, medias=MEDIA_LLEGADA):
    """Tasa total de llegadas λ (usuarios/min) de una demanda."""
    if demanda.llegadas == "poisson":
        return demanda.tasa
    return 1.0 / float(np.dot(proporcion, medias))
