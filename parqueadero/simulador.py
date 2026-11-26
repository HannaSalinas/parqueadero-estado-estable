"""Simulación de eventos discretos de los cajeros de una salida.

Hay dos eventos: la llegada de un usuario y el fin de su pago en un cajero.
La lista de eventos futuros es un montículo binario (heapq): sacar el evento
más próximo cuesta O(log n). Cada fila es una deque, que saca al primero en
O(1).

Reglas del modelo:
  * La atención del cajero es inmediata: si el cajero está libre, el usuario
    empieza a pagar en el instante en que llega. Lo que varía es el tiempo
    que tarda el usuario en digitar la placa y pagar (su servicio).
  * Asignación "aleatoria": el usuario elige un cajero al azar (uniforme) y
    hace su fila; no cambia de fila ni se va (M/M/1 independientes).
  * Asignación "corta": el usuario elige el cajero con menos personas
    (en fila más la que está pagando); los empates se resuelven al azar.
    Después tampoco cambia de fila.
  * Asignación "unica": todos los cajeros comparten una fila; el primero de
    la fila pasa al cajero que se libere. Si hay varios cajeros libres al
    llegar, elige uno al azar.
  * Disciplina FIFO y capacidad ilimitada. Si una salida y una llegada
    coinciden en el tiempo, primero se libera el cajero.
"""

import heapq
import itertools
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from parqueadero import parametros as par
from parqueadero.usuarios import Usuarios

# Prioridad de los eventos cuando coinciden en el tiempo.
SALIDA = 0
LLEGADA = 1


@dataclass
class Resultado:
    """Resultado de una corrida en una configuración.

    Attributes:
        usuarios: los usuarios simulados.
        num_cajeros: cajeros de la salida.
        asignacion: forma de asignar cajero.
        cajero: cajero que atendió a cada usuario.
        inicio: instante en que empieza a pagar.
        salida: instante en que termina y se va.
        area_fila: integral en el tiempo del número de usuarios en fila
            (todas las filas), calculada durante la simulación.
        area_sistema: integral del número de usuarios en el sistema.
        traza: lista de eventos si se pidió (para depurar y probar).
    """

    usuarios: Usuarios
    num_cajeros: int
    asignacion: str
    cajero: np.ndarray
    inicio: np.ndarray
    salida: np.ndarray
    area_fila: float
    area_sistema: float
    traza: list = field(default_factory=list)

    @property
    def espera(self):
        """Tiempo en fila de cada usuario (Wq individual)."""
        return self.inicio - self.usuarios.llegada

    @property
    def sistema(self):
        """Tiempo total en el sistema de cada usuario (W individual)."""
        return self.salida - self.usuarios.llegada


def cajero_aleatorio(azar, num_cajeros):
    """Cajero elegido al azar con probabilidad uniforme."""
    return min(int(azar * num_cajeros), num_cajeros - 1)


def _elegir_entre(opciones, azar):
    """Elige una opción al azar (uniforme) de una lista no vacía."""
    return opciones[min(int(azar * len(opciones)), len(opciones) - 1)]


class _Estado:
    """Estado del sistema durante la simulación."""

    def __init__(self, num_cajeros, asignacion, traza):
        self.num_cajeros = num_cajeros
        self.asignacion = asignacion
        compartida = deque()
        self.filas = [compartida] * num_cajeros if asignacion == par.UNICA \
            else [deque() for _ in range(num_cajeros)]
        self.ocupado = [False] * num_cajeros
        # Personas en la fila propia de cada cajero más la que está pagando
        # (solo se usa con filas independientes).
        self.en_cajero = [0] * num_cajeros
        self.en_fila = 0
        self.en_sistema = 0
        self.reloj = 0.0
        self.area_fila = 0.0
        self.area_sistema = 0.0
        self.traza = [] if traza else None

    def avanzar(self, tiempo):
        """Mueve el reloj y acumula las áreas bajo las curvas de fila."""
        delta = tiempo - self.reloj
        self.area_fila += delta * self.en_fila
        self.area_sistema += delta * self.en_sistema
        self.reloj = tiempo

    def elegir_cajero(self, azar):
        """Cajero (o fila) al que va un usuario que acaba de llegar."""
        if self.asignacion == par.ALEATORIA:
            return cajero_aleatorio(azar, self.num_cajeros)
        if self.asignacion == par.CORTA:
            menor = min(self.en_cajero)
            empatados = [k for k, num in enumerate(self.en_cajero)
                         if num == menor]
            return _elegir_entre(empatados, azar)
        # Fila única: si hay cajeros libres va a uno de ellos; si no, a la
        # fila compartida (todas las entradas de self.filas son la misma).
        libres = [k for k, ocupado in enumerate(self.ocupado) if not ocupado]
        return _elegir_entre(libres, azar) if libres else 0

    def anotar(self, evento, usuario, cajero):
        """Guarda un evento en la traza, si se pidió."""
        if self.traza is not None:
            self.traza.append((self.reloj, evento, usuario, cajero,
                               self.en_fila, self.en_sistema))


def simular(usuarios, num_cajeros, asignacion=par.ALEATORIA, traza=False):
    """Simula una corrida con todos los usuarios hasta que el último sale.

    Args:
        usuarios: Usuarios en orden de llegada.
        num_cajeros: número de cajeros.
        asignacion: par.ALEATORIA, par.CORTA o par.UNICA.
        traza: si es True guarda cada evento (tiempo, evento, usuario,
            cajero, usuarios en fila, usuarios en el sistema).

    Returns:
        Resultado.
    """
    if asignacion not in par.ASIGNACIONES:
        raise ValueError(f"asignación desconocida: {asignacion}")
    num = len(usuarios)
    llegada, servicio, azar = usuarios.llegada, usuarios.servicio, usuarios.azar
    cajero = np.full(num, -1, dtype=np.int16)
    inicio = np.full(num, np.nan)
    salida = np.full(num, np.nan)
    estado = _Estado(num_cajeros, asignacion, traza)
    contador = itertools.count()  # desempata eventos simultáneos
    eventos = []

    def empezar(usuario, caja):
        """El usuario empieza a pagar en el cajero."""
        estado.ocupado[caja] = True
        cajero[usuario] = caja
        inicio[usuario] = estado.reloj
        salida[usuario] = estado.reloj + servicio[usuario]
        heapq.heappush(eventos, (salida[usuario], SALIDA, next(contador),
                                 usuario, caja))
        estado.anotar("inicio", usuario, caja)

    if num:
        heapq.heappush(eventos, (llegada[0], LLEGADA, next(contador), 0, -1))
    while eventos:
        tiempo, tipo_evento, _, usuario, caja = heapq.heappop(eventos)
        estado.avanzar(tiempo)
        if tipo_evento == LLEGADA:
            if usuario + 1 < num:
                heapq.heappush(eventos, (llegada[usuario + 1], LLEGADA,
                                         next(contador), usuario + 1, -1))
            caja = estado.elegir_cajero(azar[usuario])
            estado.en_sistema += 1
            if asignacion != par.UNICA:
                estado.en_cajero[caja] += 1
            if estado.ocupado[caja]:
                estado.filas[caja].append(usuario)
                estado.en_fila += 1
                # En la fila única todavía no se sabe qué cajero lo atenderá.
                estado.anotar("llegada", usuario,
                              -1 if asignacion == par.UNICA else caja)
            else:
                estado.anotar("llegada", usuario, caja)
                empezar(usuario, caja)
        else:
            estado.ocupado[caja] = False
            estado.en_sistema -= 1
            if asignacion != par.UNICA:
                estado.en_cajero[caja] -= 1
            estado.anotar("salida", usuario, caja)
            fila = estado.filas[caja]
            if fila:
                estado.en_fila -= 1
                empezar(fila.popleft(), caja)
    return Resultado(usuarios, num_cajeros, asignacion, cajero, inicio,
                     salida, estado.area_fila, estado.area_sistema,
                     estado.traza or [])
