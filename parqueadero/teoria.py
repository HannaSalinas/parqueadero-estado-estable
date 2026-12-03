"""Resultados teóricos para validar la simulación.

* M/M/1: llegadas Poisson y servicio exponencial. Es el modelo que pide la
  guía, pero aquí es una aproximación, porque el servicio de un cajero es
  una mezcla de cuatro exponenciales (CV² ≠ 1).
* M/G/1 (Pollaczek-Khinchine): llegadas Poisson y servicio general. En la
  hora pico (D2) con asignación aleatoria cada cajero es exactamente M/G/1:
  separar al azar un proceso de Poisson da procesos de Poisson.
* GI/G/1 (Kingman): en la demanda normal (D1) las llegadas no son Poisson,
  porque el tiempo hasta la llegada depende del tipo; se usa como
  aproximación con el CV² de las llegadas a cada cajero.
* M/M/c y M/G/c (Erlang C y Lee-Longton) para la fila única.
"""

import math

import numpy as np

from parqueadero import parametros as par


def mm1(lam, mu, umbral=par.UMBRAL_ESPERA):
    """Métricas de la cola M/M/1. Si ρ ≥ 1 las colas son infinitas."""
    rho = lam / mu
    if rho >= 1:
        return {"rho": rho, "l": math.inf, "lq": math.inf, "w": math.inf,
                "wq": math.inf, "p0": 0.0, "p_espera": 1.0}
    return {
        "rho": rho,
        "l": rho / (1 - rho),
        "lq": rho ** 2 / (1 - rho),
        "w": 1 / (mu - lam),
        "wq": rho / (mu - lam),
        "p0": 1 - rho,
        # P(Wq > t) = ρ·e^{-(μ-λ)t}
        "p_espera": rho * math.exp(-(mu - lam) * umbral),
    }


def mg1(lam, media_servicio, segundo_momento):
    """Pollaczek-Khinchine: Wq = λ·E[S²] / (2(1-ρ))."""
    rho = lam * media_servicio
    if rho >= 1:
        return {"rho": rho, "l": math.inf, "lq": math.inf, "w": math.inf,
                "wq": math.inf}
    espera = lam * segundo_momento / (2 * (1 - rho))
    return {"rho": rho, "wq": espera, "w": espera + media_servicio,
            "lq": lam * espera, "l": lam * (espera + media_servicio)}


def kingman(lam, media_servicio, cv2_llegadas, cv2_servicio):
    """Aproximación de Kingman para GI/G/1."""
    rho = lam * media_servicio
    if rho >= 1:
        return {"rho": rho, "wq": math.inf, "w": math.inf}
    espera = rho / (1 - rho) * (cv2_llegadas + cv2_servicio) / 2 \
        * media_servicio
    return {"rho": rho, "wq": espera, "w": espera + media_servicio,
            "lq": lam * espera, "l": lam * (espera + media_servicio)}


def erlang_c(num_servidores, carga):
    """Probabilidad de esperar en M/M/c (carga = λ/μ)."""
    rho = carga / num_servidores
    if rho >= 1:
        return 1.0
    suma = sum(carga ** k / math.factorial(k) for k in range(num_servidores))
    ultimo = carga ** num_servidores / math.factorial(num_servidores) \
        / (1 - rho)
    return ultimo / (suma + ultimo)


def mgc(lam, media_servicio, cv2_servicio, num_servidores):
    """M/G/c aproximado (Lee-Longton): Wq ≈ Wq(M/M/c)·(1 + CV²)/2."""
    carga = lam * media_servicio
    rho = carga / num_servidores
    if rho >= 1:
        return {"rho": rho, "wq": math.inf, "w": math.inf}
    espera_mmc = erlang_c(num_servidores, carga) * media_servicio \
        / (num_servidores - carga)
    espera = espera_mmc * (1 + cv2_servicio) / 2
    return {"rho": rho, "wq": espera, "w": espera + media_servicio,
            "lq": lam * espera, "l": lam * (espera + media_servicio)}


def cv2_llegadas_d1(proporcion=par.PROPORCION, medias=par.MEDIA_LLEGADA):
    """CV² del tiempo entre llegadas de la demanda normal (mezcla)."""
    return par.momentos_mezcla(proporcion, medias)[2]


def cv2_separado(cv2, num_cajeros):
    """CV² de las llegadas a un cajero cuando se reparten al azar.

    Si cada llegada va a un cajero con probabilidad p = 1/c, el tiempo entre
    llegadas a ese cajero es una suma geométrica de tiempos originales y su
    CV² es p·CV² + (1 - p).
    """
    prob = 1.0 / num_cajeros
    return prob * cv2 + (1 - prob)


def por_cajero(demanda, num_cajeros, *, proporcion=par.PROPORCION,
               media_servicio=par.MEDIA_SERVICIO,
               media_llegada=par.MEDIA_LLEGADA):
    """Valores teóricos de un cajero con asignación aleatoria.

    Returns:
        Diccionario con λ por cajero, E[S], CV² de servicio y de llegadas y
        las predicciones M/M/1, M/G/1 y Kingman.
    """
    lam = par.tasa_llegadas(demanda, proporcion, media_llegada) / num_cajeros
    media, segundo, cv2_s = par.momentos_mezcla(proporcion, media_servicio)
    cv2_a = 1.0 if demanda.llegadas == "poisson" \
        else par.momentos_mezcla(proporcion, media_llegada)[2]
    return {
        "lambda": lam,
        "servicio": media,
        "cv2_servicio": cv2_s,
        "cv2_llegadas": cv2_separado(cv2_a, num_cajeros),
        "mm1": mm1(lam, 1 / media),
        "mg1": mg1(lam, media, segundo),
        "kingman": kingman(lam, media, cv2_separado(cv2_a, num_cajeros),
                           cv2_s),
    }


def carga_total(demanda, proporcion=par.PROPORCION,
                media_servicio=par.MEDIA_SERVICIO,
                media_llegada=par.MEDIA_LLEGADA):
    """Carga ofrecida λ·E[S] (cajeros ocupados en promedio)."""
    return par.tasa_llegadas(demanda, proporcion, media_llegada) \
        * float(np.dot(proporcion, media_servicio))


def rho_por_tipo(media_servicio=par.MEDIA_SERVICIO,
                 media_llegada=par.MEDIA_LLEGADA):
    """ρ de cada tipo si tuviera un cajero propio: E[S] / E[A] del tipo.

    Es el cálculo de la guía. Con un cajero dedicado por tipo, el tipo
    normal tendría ρ = 3/3 = 1 y su fila crecería sin límite. En este
    modelo los cuatro tipos comparten los cajeros, así que la condición de
    estabilidad es sobre la carga total: carga_total(demanda) / c < 1.
    """
    return np.asarray(media_servicio, dtype=float) \
        / np.asarray(media_llegada, dtype=float)


def lectura_por_tipo():
    """La lectura descartada: un proceso de Poisson independiente por tipo.

    Returns:
        Diccionario con la tasa total, las proporciones que resultarían, la
        carga total y ρ con 3 cajeros.
    """
    tasas = 1.0 / par.MEDIA_LLEGADA
    total = float(tasas.sum())
    carga = float(np.dot(tasas, par.MEDIA_SERVICIO))
    return {"tasa": total, "proporciones": tasas / total, "carga": carga,
            "rho_3": carga / 3}
