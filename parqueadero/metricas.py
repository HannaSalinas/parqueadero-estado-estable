"""Métricas de desempeño de una corrida e intervalos de confianza.

Las métricas por usuario (Wq, W, P(espera > 5 min)) se promedian sobre los
usuarios que quedan después del corte del transitorio. Las métricas en el
tiempo (Lq, L, ρ) se calculan en la ventana [llegada del primer usuario
conservado, llegada del último usuario]: cada usuario aporta el tramo de su
espera, de su estancia o de su pago que cae dentro de la ventana.
"""

import numpy as np
from scipy import stats

from parqueadero import parametros as par


def solape(inicio, fin, desde, hasta):
    """Duración de cada intervalo [inicio, fin] dentro de [desde, hasta]."""
    return np.clip(np.minimum(fin, hasta) - np.maximum(inicio, desde),
                   0.0, None)


def _medias(resultado, seleccion, umbral):
    """Medias por usuario de un grupo de usuarios (índices)."""
    if len(seleccion) == 0:
        return dict.fromkeys(("wq", "w", "servicio", "p_espera"), np.nan)
    espera = resultado.espera[seleccion]
    return {
        "wq": float(espera.mean()),
        "w": float(resultado.sistema[seleccion].mean()),
        "servicio": float(resultado.usuarios.servicio[seleccion].mean()),
        "p_espera": float((espera > umbral).mean()),
    }


def resumir(resultado, corte=0, umbral=par.UMBRAL_ESPERA):
    """Métricas de una corrida a partir del usuario `corte`.

    Args:
        resultado: simulador.Resultado.
        corte: número de usuarios iniciales que se eliminan (transitorio).
        umbral: minutos para la probabilidad de esperar más que eso.

    Returns:
        Tupla (global, por_tipo, por_cajero): un diccionario y dos listas
        de diccionarios.
    """
    usu = resultado.usuarios
    if not 0 <= corte < len(usu) - 1:
        raise ValueError("el corte debe dejar al menos dos usuarios")
    desde, hasta = usu.llegada[corte], usu.llegada[-1]
    duracion = hasta - desde
    en_fila = solape(usu.llegada, resultado.inicio, desde, hasta).sum()
    en_sistema = solape(usu.llegada, resultado.salida, desde, hasta)
    pagando = solape(resultado.inicio, resultado.salida, desde, hasta)
    conservados = np.arange(corte, len(usu))
    num = len(conservados)
    # Con filas independientes la fila que ve el usuario es Lq/c; con la
    # fila única es la fila completa.
    filas = 1 if resultado.asignacion == par.UNICA else resultado.num_cajeros

    glob = {
        "n": num,
        "duracion": duracion,
        "lambda": (num - 1) / duracion,
        **_medias(resultado, conservados, umbral),
        "p_esperar": float((resultado.espera[conservados] > 0).mean()),
        "lq": float(en_fila / duracion),
        "lq_fila": float(en_fila / duracion / filas),
        "l": float(en_sistema.sum() / duracion),
        "rho": float(pagando.sum() / (resultado.num_cajeros * duracion)),
    }
    por_tipo = []
    for indice, nombre in enumerate(par.TIPOS):
        seleccion = conservados[usu.tipo[conservados] == indice]
        por_tipo.append({
            "tipo": nombre,
            "n": len(seleccion),
            "proporcion": len(seleccion) / num,
            **_medias(resultado, seleccion, umbral),
            # Número promedio de usuarios de este tipo en el sistema (en el
            # tiempo), sumando todos los cajeros.
            "l": float(en_sistema[usu.tipo == indice].sum() / duracion),
        })
    por_cajero = []
    for indice in range(resultado.num_cajeros):
        seleccion = conservados[resultado.cajero[conservados] == indice]
        por_cajero.append({
            "cajero": indice + 1,
            "n": len(seleccion),
            **_medias(resultado, seleccion, umbral),
            "rho": float(pagando[resultado.cajero == indice].sum()
                         / duracion),
        })
    return glob, por_tipo, por_cajero


def intervalo_t(valores, confianza=par.CONFIANZA):
    """Media, desviación e intervalo t de Student sobre réplicas.

    Las réplicas son independientes, así que la t de Student aplica. No se
    usa sobre las observaciones de una misma corrida porque están
    autocorrelacionadas.

    Returns:
        Diccionario con n, media, de, t, me (margen de error), li, ls y er
        (error relativo me/media).
    """
    datos = np.asarray(valores, dtype=float)
    datos = datos[~np.isnan(datos)]
    num = len(datos)
    media = float(datos.mean()) if num else np.nan
    if num < 2:
        return {"n": num, "media": media, "de": np.nan, "t": np.nan,
                "me": np.nan, "li": np.nan, "ls": np.nan, "er": np.nan}
    desv = float(datos.std(ddof=1))
    t_critico = float(stats.t.ppf(1 - (1 - confianza) / 2, num - 1))
    margen = t_critico * desv / np.sqrt(num)
    return {"n": num, "media": media, "de": desv, "t": t_critico,
            "me": margen, "li": media - margen, "ls": media + margen,
            "er": margen / media if media else np.nan}
