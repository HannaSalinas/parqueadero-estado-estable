"""Ejecución de las réplicas en todas las configuraciones.

Cada réplica genera sus usuarios una sola vez por demanda y los pasa por
todas las configuraciones de esa demanda (números aleatorios comunes). Las
réplicas se reparten entre procesos con multiprocessing; cada una depende
solo de su semilla, así que el resultado no cambia con el número de
procesos.
"""

from multiprocessing import Pool

import numpy as np
import pandas as pd

from parqueadero import parametros as par
from parqueadero import usuarios as gen
from parqueadero.metricas import intervalo_t, resumir
from parqueadero.simulador import simular

METRICAS = ("wq", "w", "lq", "lq_fila", "l", "rho", "p_espera",
            "p_esperar", "servicio", "lambda")


def _corte_de(cortes, etiqueta, config):
    """Corte que corresponde a una configuración."""
    valor = cortes[etiqueta]
    return valor.get(config.codigo, valor.get("*", 0)) \
        if isinstance(valor, dict) else int(valor)


def correr_replica(indice, semilla, configuraciones, cortes, series,
                   num_usuarios=par.N_USUARIOS):
    """Simula una réplica en todas las configuraciones.

    Args:
        indice: número de la réplica (desde 1).
        semilla: SeedSequence de la réplica.
        configuraciones: Configuraciones a simular.
        cortes: {etiqueta: corte}; el corte es un entero o un diccionario
            {código de configuración o "*": entero}.
        series: códigos de configuración de los que se guarda la espera de
            cada usuario (para el estado estable).
        num_usuarios: usuarios por corrida.

    Returns:
        Tupla (filas globales, filas por tipo, filas por cajero, series).
    """
    usuarios = {}
    globales, tipos, cajeros, guardadas = [], [], [], {}
    for config in configuraciones:
        if config.demanda not in usuarios:
            usuarios[config.demanda] = gen.generar(
                semilla, par.DEMANDAS[config.demanda], num_usuarios)
        resultado = simular(usuarios[config.demanda], config.cajeros,
                            config.asignacion)
        if config.codigo in series:
            guardadas[config.codigo] = (resultado.espera.astype(np.float32),
                                        resultado.sistema.astype(np.float32))
        llave = {"replica": indice, "configuracion": config.codigo,
                 "demanda": config.demanda, "cajeros": config.cajeros,
                 "asignacion": config.asignacion}
        for etiqueta in cortes:
            corte = _corte_de(cortes, etiqueta, config)
            glob, por_tipo, por_cajero = resumir(resultado, corte)
            base = {**llave, "corte": etiqueta, "usuarios_eliminados": corte}
            globales.append({**base, **glob})
            tipos.extend({**base, **fila} for fila in por_tipo)
            cajeros.extend({**base, **fila} for fila in por_cajero)
    return globales, tipos, cajeros, guardadas


def _tarea(argumentos):
    """Envoltura para Pool.imap."""
    return correr_replica(*argumentos)


def correr(num_replicas, configuraciones=par.CONFIGURACIONES, cortes=None,
           series=(), *, semilla=par.SEMILLA, num_usuarios=par.N_USUARIOS,
           procesos=None):
    """Corre las réplicas y junta los resultados.

    Returns:
        Diccionario con los DataFrames "global", "tipo" y "cajero" y
        "series": {código: (matriz de esperas, matriz de tiempos en el
        sistema)} con una fila por réplica.
    """
    cortes = cortes or {"sin_corte": 0}
    semillas = gen.semillas_replicas(num_replicas, semilla)
    tareas = [(i + 1, semillas[i], tuple(configuraciones), cortes,
               tuple(series), num_usuarios) for i in range(num_replicas)]
    if procesos == 1:
        salidas = [_tarea(t) for t in tareas]
    else:
        with Pool(procesos) as grupo:
            salidas = list(grupo.imap(_tarea, tareas))
    return _juntar(salidas, series)


def _juntar(salidas, series):
    """Junta las salidas de las réplicas en DataFrames y matrices."""
    globales, tipos, cajeros = [], [], []
    acumuladas = {codigo: ([], []) for codigo in series}
    for glob, tipo, cajero, guardadas in salidas:
        globales.extend(glob)
        tipos.extend(tipo)
        cajeros.extend(cajero)
        for codigo, (espera, sistema) in guardadas.items():
            acumuladas[codigo][0].append(espera)
            acumuladas[codigo][1].append(sistema)
    return {
        "global": pd.DataFrame(globales),
        "tipo": pd.DataFrame(tipos),
        "cajero": pd.DataFrame(cajeros),
        "series": {codigo: (np.vstack(esp), np.vstack(sis))
                   for codigo, (esp, sis) in acumuladas.items() if esp},
    }


def resumen(datos, grupos=("corte", "configuracion", "demanda", "cajeros",
                           "asignacion"), metricas=METRICAS,
            confianza=par.CONFIANZA):
    """Media e intervalo t por grupo para cada métrica.

    Args:
        datos: DataFrame con una fila por réplica y grupo.

    Returns:
        DataFrame con columnas <métrica>, <métrica>_li, <métrica>_ls,
        <métrica>_de y <métrica>_er, más n (réplicas).
    """
    grupos = [g for g in grupos if g in datos.columns]
    metricas = [m for m in metricas if m in datos.columns]
    filas = []
    for llave, bloque in datos.groupby(grupos, sort=False):
        fila = dict(zip(grupos, llave if isinstance(llave, tuple)
                        else (llave,)))
        fila["n"] = len(bloque)
        for metrica in metricas:
            ic = intervalo_t(bloque[metrica], confianza)
            fila[metrica] = ic["media"]
            fila[f"{metrica}_de"] = ic["de"]
            fila[f"{metrica}_li"] = ic["li"]
            fila[f"{metrica}_ls"] = ic["ls"]
            fila[f"{metrica}_er"] = ic["er"]
        filas.append(fila)
    return pd.DataFrame(filas)
