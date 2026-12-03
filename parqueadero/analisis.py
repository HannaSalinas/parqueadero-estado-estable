"""Análisis de los resultados: estado estable, P1 a P5 y validación."""

import time

import numpy as np
import pandas as pd
from scipy import stats

from parqueadero import criterios, replicas, teoria
from parqueadero import estado_estable as ee
from parqueadero import parametros as par
from parqueadero import usuarios as gen
from parqueadero.lindley import esperas_lindley, simular_lindley
from parqueadero.metricas import intervalo_t
from parqueadero.simulador import simular

# Configuración en la que se calcula el corte oficial: la estable más
# congestionada (D2 con 4 cajeros, ρ ≈ 0,91). Las demás se estabilizan
# antes, así que el mismo corte les queda holgado.
CONFIG_CORTE = par.Configuracion("D2", 4, par.ALEATORIA)
CONFIG_INESTABLE = par.Configuracion("D2", 3, par.ALEATORIA)


def es_estable(config):
    """True si la utilización teórica por cajero es menor que 1."""
    return teoria.carga_total(par.DEMANDAS[config.demanda]) \
        / config.cajeros < 1


def configs_estables(configuraciones=par.CONFIGURACIONES):
    """Configuraciones con estado estable."""
    return [c for c in configuraciones if es_estable(c)]


def tabla_estabilidad():
    """Condición de estabilidad ρ = λ·E[S] / c < 1 de cada escenario.

    Se verifica antes de simular: solo las configuraciones con ρ < 1 se
    analizan en estado estable. La asignación no cambia ρ, así que hay una
    fila por demanda y número de cajeros.
    """
    filas = []
    for dem, cajeros in par.CAJEROS_POR_DEMANDA.items():
        demanda = par.DEMANDAS[dem]
        lam = par.tasa_llegadas(demanda)
        carga = teoria.carga_total(demanda)
        for num in cajeros:
            rho = carga / num
            filas.append({
                "demanda": dem, "cajeros": num, "lambda": lam,
                "media_servicio": float(np.dot(par.PROPORCION,
                                               par.MEDIA_SERVICIO)),
                "carga": carga, "rho": rho, "estable": bool(rho < 1),
            })
    return pd.DataFrame(filas)


def cola_dedicada(indice_tipo, n_usuarios=20_000, n_replicas=30,
                  tramos=10, semilla=par.SEMILLA):
    """Wq por tramos si un tipo tuviera su propio cajero (M/M/1).

    Llegadas y servicios exponenciales con las medias del tipo, esperas con
    la recursión de Lindley y promedio entre réplicas. Sirve para mostrar
    qué pasa con ρ = 1 (tipo normal): la espera no se estabiliza.
    """
    rng = np.random.default_rng(semilla)
    media_llegada = par.MEDIA_LLEGADA[indice_tipo]
    media_servicio = par.MEDIA_SERVICIO[indice_tipo]
    esperas = np.empty((n_replicas, n_usuarios))
    for i in range(n_replicas):
        llegadas = np.cumsum(rng.exponential(media_llegada, n_usuarios))
        servicios = rng.exponential(media_servicio, n_usuarios)
        esperas[i] = esperas_lindley(llegadas, servicios)
    return crecimiento_inestable(esperas, tramos)


def tabla_estabilidad_por_tipo(**kwargs):
    """ρ por tipo con cajero dedicado y Wq al inicio y al final de la corrida.

    Compara la Wq simulada en el último tramo con la de M/M/1: si ρ < 1
    deben coincidir; si ρ ≥ 1 la teoría da infinito y la Wq sigue subiendo.
    """
    filas = []
    for k, tipo in enumerate(par.TIPOS):
        rho = float(teoria.rho_por_tipo()[k])
        tramos = cola_dedicada(k, **kwargs)
        teorica = teoria.mm1(1 / par.MEDIA_LLEGADA[k],
                             1 / par.MEDIA_SERVICIO[k])["wq"]
        filas.append({
            "tipo": tipo, "media_servicio": par.MEDIA_SERVICIO[k],
            "media_llegada": par.MEDIA_LLEGADA[k], "rho_dedicado": rho,
            "estable_dedicado": bool(rho < 1), "wq_teorica": teorica,
            "wq_primer_tramo": float(tramos["wq"].iloc[0]),
            "wq_ultimo_tramo": float(tramos["wq"].iloc[-1]),
        })
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# Estado estable
# ---------------------------------------------------------------------------
def tabla_cortes(series, codigos):
    """Cortes de los métodos para varias configuraciones.

    Args:
        series: {código: (matriz de esperas, matriz de tiempos)}.
        codigos: configuraciones que entran en la tabla.

    Returns:
        DataFrame con la media de Wq y los cortes: curso literal (± varianza)
        y ajustado (± desviación) sobre la serie promediada, la mediana y el
        máximo de los cortes por réplica, la guía y Welch con sus dos reglas.
    """
    filas = []
    for codigo in codigos:
        esperas = series[codigo][0].astype(float)
        promedio = esperas.mean(axis=0)
        literal = ee.metodo_curso(promedio, ee.BANDA_VARIANZA)
        ajustado = ee.metodo_curso(promedio)
        por_rep_lit = [ee.metodo_curso(f, ee.BANDA_VARIANZA).corte
                       for f in esperas]
        por_rep_aj = [ee.metodo_curso(f).corte for f in esperas]
        guia = [ee.metodo_guia(f).corte for f in esperas]
        welch = ee.metodo_welch(esperas)
        filas.append({
            "configuracion": codigo,
            "replicas": len(esperas),
            "wq_medio": float(esperas.mean()),
            "ancho_varianza": literal.ancho,
            "corte_curso_literal": literal.corte,
            "ancho_desviacion": ajustado.ancho,
            "corte_curso_ajustado": ajustado.corte,
            "curso_literal_rep_mediana": int(np.median(por_rep_lit)),
            "curso_literal_rep_max": int(np.max(por_rep_lit)),
            "curso_ajustado_rep_mediana": int(np.median(por_rep_aj)),
            "guia_rep_mediana": int(np.median(guia)),
            "guia_rep_min": int(np.min(guia)),
            "guia_rep_max": int(np.max(guia)),
            "corte_guia_promedio": ee.metodo_guia(promedio).corte,
            "welch_primera": welch.corte_primera,
            "welch_sostenida": welch.corte,
        })
    return pd.DataFrame(filas)


def corte_oficial(series, codigo=CONFIG_CORTE.codigo):
    """Corte del método del curso (ajustado) en la configuración de corte."""
    return ee.metodo_curso(series[codigo][0].astype(float).mean(axis=0))


def cortes_guia_mediana(esperas):
    """Mediana de los cortes del método de la guía en las réplicas."""
    return float(np.median([ee.metodo_guia(f).corte
                            for f in np.asarray(esperas, dtype=float)]))


def medias_despues(esperas, corte):
    """Wq de cada réplica sin los primeros `corte` usuarios."""
    return np.asarray(esperas, dtype=float)[:, corte:].mean(axis=1)


def compatibilidad(esperas, cortes):
    """Compara las medias de Wq después de varios cortes.

    Args:
        esperas: matriz réplicas × usuarios.
        cortes: {nombre: corte}; el primero es la referencia.

    Returns:
        DataFrame con la media e IC después de cada corte y la diferencia
        pareada con la referencia (IC y valor p). Son compatibles si el IC
        de la diferencia contiene el 0.
    """
    nombres = list(cortes)
    referencia = medias_despues(esperas, cortes[nombres[0]])
    filas = []
    for nombre in nombres:
        medias = medias_despues(esperas, cortes[nombre])
        ic = intervalo_t(medias)
        dif = intervalo_t(medias - referencia)
        valor_p = float(stats.ttest_rel(medias, referencia).pvalue) \
            if nombre != nombres[0] else np.nan
        filas.append({
            "corte": nombre, "usuarios_eliminados": cortes[nombre],
            "wq": ic["media"], "wq_li": ic["li"], "wq_ls": ic["ls"],
            "dif": dif["media"], "dif_li": dif["li"], "dif_ls": dif["ls"],
            "valor_p": valor_p,
            "compatible": bool(nombre == nombres[0]
                               or dif["li"] <= 0 <= dif["ls"]),
        })
    return pd.DataFrame(filas)


def antes_despues(datos_global, codigos, metricas=("wq", "w", "lq", "rho")):
    """Medias con y sin el transitorio para varias configuraciones."""
    filas = []
    for codigo in codigos:
        bloque = datos_global[datos_global["configuracion"] == codigo]
        for etiqueta in ("sin_corte", "con_corte"):
            parte = bloque[bloque["corte"] == etiqueta]
            fila = {"configuracion": codigo, "corte": etiqueta,
                    "usuarios_eliminados": int(
                        parte["usuarios_eliminados"].iloc[0])}
            for metrica in metricas:
                ic = intervalo_t(parte[metrica])
                fila.update({metrica: ic["media"], f"{metrica}_li": ic["li"],
                             f"{metrica}_ls": ic["ls"],
                             f"{metrica}_er": ic["er"]})
            filas.append(fila)
    return pd.DataFrame(filas)


def crecimiento_inestable(esperas, tramos=10):
    """Wq promedio por tramos de la corrida en la configuración inestable."""
    esperas = np.asarray(esperas, dtype=float)
    limites = np.linspace(0, esperas.shape[1], tramos + 1).astype(int)
    return pd.DataFrame([{
        "desde": int(a) + 1, "hasta": int(b),
        "wq": float(esperas[:, a:b].mean()),
    } for a, b in zip(limites[:-1], limites[1:])])


# ---------------------------------------------------------------------------
# Réplicas
# ---------------------------------------------------------------------------
def wq_con_corte(series, codigos, corte):
    """Wq por réplica después del corte, para varias configuraciones."""
    return {codigo: medias_despues(series[codigo][0], corte)
            for codigo in codigos}


def tabla_replicas(valores_por_config):
    """Réplicas necesarias por configuración con la fórmula del curso."""
    return pd.DataFrame([{"configuracion": codigo,
                          **replicas.calcular(valores)}
                         for codigo, valores in valores_por_config.items()])


def convergencia(datos_global, codigo, etiqueta="con_corte"):
    """Media acumulada de Wq al agregar réplicas, con su IC del 95 %."""
    valores = datos_global[(datos_global["configuracion"] == codigo)
                           & (datos_global["corte"] == etiqueta)] \
        .sort_values("replica")["wq"].to_numpy()
    filas = []
    for num in range(2, len(valores) + 1):
        ic = intervalo_t(valores[:num])
        filas.append({"configuracion": codigo, "replicas": num,
                      "wq": ic["media"], "li": ic["li"], "ls": ic["ls"],
                      "er": ic["er"]})
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# P1, P2 y P3
# ---------------------------------------------------------------------------
def _filtro(datos, codigo, etiqueta="con_corte"):
    """Filas de una configuración con un corte."""
    return datos[(datos["configuracion"] == codigo)
                 & (datos["corte"] == etiqueta)]


def p1_cajeros(datos_cajero, codigo=par.BASE.codigo):
    """Tiempo promedio de atención por cajero (servicio, Wq y W).

    Returns:
        Tupla (tabla por cajero con media, desviación, mínimo, máximo e IC
        sobre réplicas; resultado del ANOVA de una vía sobre el servicio).
    """
    bloque = _filtro(datos_cajero, codigo)
    filas = []
    for cajero, parte in bloque.groupby("cajero"):
        fila = {"cajero": int(cajero), "usuarios": float(parte["n"].mean())}
        for metrica in ("servicio", "wq", "w", "rho"):
            ic = intervalo_t(parte[metrica])
            fila.update({
                metrica: ic["media"], f"{metrica}_de": ic["de"],
                f"{metrica}_min": float(parte[metrica].min()),
                f"{metrica}_max": float(parte[metrica].max()),
                f"{metrica}_li": ic["li"], f"{metrica}_ls": ic["ls"],
            })
        filas.append(fila)
    grupos = [parte["servicio"].to_numpy()
              for _, parte in bloque.groupby("cajero")]
    grupos_w = [parte["w"].to_numpy() for _, parte in bloque.groupby("cajero")]
    anova = {"f_servicio": float(stats.f_oneway(*grupos).statistic),
             "p_servicio": float(stats.f_oneway(*grupos).pvalue),
             "f_w": float(stats.f_oneway(*grupos_w).statistic),
             "p_w": float(stats.f_oneway(*grupos_w).pvalue)}
    return pd.DataFrame(filas), anova


def p2_tipos(datos_tipo, codigo=par.BASE.codigo):
    """Usuarios de cada tipo en la totalidad de cajeros.

    Returns:
        Tupla (tabla por tipo; prueba chi-cuadrado de las proporciones con
        el total de usuarios de todas las réplicas).
    """
    bloque = _filtro(datos_tipo, codigo)
    filas = []
    for indice, tipo in enumerate(par.TIPOS):
        parte = bloque[bloque["tipo"] == tipo]
        fila = {"tipo": tipo, "esperada": float(par.PROPORCION[indice])}
        for metrica in ("n", "proporcion", "l", "wq", "w", "servicio",
                        "p_espera"):
            ic = intervalo_t(parte[metrica])
            fila.update({metrica: ic["media"], f"{metrica}_li": ic["li"],
                         f"{metrica}_ls": ic["ls"]})
        filas.append(fila)
    totales = np.array([bloque.loc[bloque["tipo"] == t, "n"].sum()
                        for t in par.TIPOS])
    prueba = stats.chisquare(totales, par.PROPORCION * totales.sum())
    return pd.DataFrame(filas), {"chi2": float(prueba.statistic),
                                 "valor_p": float(prueba.pvalue),
                                 "usuarios": int(totales.sum())}


def tabla_criterios(resumen_con_corte, configuraciones=par.CONFIGURACIONES):
    """Evalúa cada configuración con los criterios de la guía.

    Las configuraciones sin estado estable (ρ ≥ 1) se marcan como
    inestables: no se reportan medias como si fueran estables y todos sus
    criterios cuentan como críticos.
    """
    filas = []
    for config in configuraciones:
        fila = {"configuracion": config.codigo, "demanda": config.demanda,
                "cajeros": config.cajeros, "asignacion": config.asignacion,
                "estable": es_estable(config)}
        if not fila["estable"]:
            niveles = dict.fromkeys(
                [c[0] for c in par.CRITERIOS_SERVICIO] + ["rho"],
                criterios.CRITICO)
            fila.update({f"nivel_{k}": v for k, v in niveles.items()})
            fila.update({"cumple_total": 0, "cumple_servicio": 0,
                         "hay_critico": True, "cumple_regla": False})
            filas.append(fila)
            continue
        medias = resumen_con_corte.set_index("configuracion").loc[
            config.codigo]
        ev = criterios.evaluar(medias)
        for metrica in ("wq", "w", "lq", "lq_fila", "p_espera", "rho"):
            fila.update({metrica: medias[metrica],
                         f"{metrica}_li": medias[f"{metrica}_li"],
                         f"{metrica}_ls": medias[f"{metrica}_ls"]})
        fila.update({f"nivel_{k}": v for k, v in ev["niveles"].items()})
        fila.update({k: ev[k] for k in ("cumple_total", "cumple_servicio",
                                        "hay_critico", "cumple_regla")})
        filas.append(fila)
    return pd.DataFrame(filas)


def recomendaciones(tabla):
    """Configuración recomendada por demanda según la regla de decisión."""
    salida = {}
    for demanda, bloque in tabla.groupby("demanda"):
        evaluaciones = [
            (par.Configuracion(f.demanda, int(f.cajeros), f.asignacion),
             {"wq": f.wq if f.estable else np.inf,
              "cumple_regla": bool(f.cumple_regla)})
            for f in bloque.itertuples()]
        salida[demanda] = criterios.recomendar(evaluaciones)
    return salida


def espera_por_tipo(datos_tipo, codigos):
    """Wq por tipo de usuario en varias configuraciones (con corte)."""
    filas = []
    for codigo in codigos:
        bloque = _filtro(datos_tipo, codigo)
        for tipo in par.TIPOS:
            parte = bloque[bloque["tipo"] == tipo]
            for metrica in ("wq", "p_espera"):
                ic = intervalo_t(parte[metrica])
                filas.append({"configuracion": codigo, "tipo": tipo,
                              "metrica": metrica, "media": ic["media"],
                              "li": ic["li"], "ls": ic["ls"]})
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# P4: calibración, verificación y validación
# ---------------------------------------------------------------------------
def calibracion(num_replicas, semilla=par.SEMILLA,
                num_usuarios=par.N_USUARIOS):
    """Compara las entradas simuladas con la tabla del enunciado.

    No hay datos reales del parqueadero, así que la calibración consiste en
    comprobar que el generador reproduce las medias y proporciones de la
    tabla (prueba t para medias, chi-cuadrado para proporciones y
    Kolmogorov-Smirnov para la forma exponencial).

    Returns:
        DataFrame con una fila por parámetro.
    """
    semillas = gen.semillas_replicas(num_replicas, semilla)
    normal = [gen.generar(s, par.D1, num_usuarios) for s in semillas]
    tipo = np.concatenate([u.tipo for u in normal])
    servicio = np.concatenate([u.servicio for u in normal])
    entre = np.concatenate([np.diff(u.llegada, prepend=0.0) for u in normal])
    pico = np.concatenate([np.diff(gen.generar(s, par.D2, num_usuarios)
                                   .llegada, prepend=0.0) for s in semillas])
    filas = []

    def agregar(parametro, datos, esperado, ks=True):
        filas.append({
            "parametro": parametro, "esperado": esperado,
            "simulado": float(datos.mean()), "n": len(datos),
            "error_relativo": float(datos.mean() / esperado - 1),
            "p_t": float(stats.ttest_1samp(datos, esperado).pvalue),
            "p_ks": float(stats.kstest(datos, "expon",
                                       args=(0, esperado)).pvalue)
            if ks else np.nan,
        })

    for indice, nombre in enumerate(par.TIPOS):
        agregar(f"servicio_{nombre}", servicio[tipo == indice],
                par.MEDIA_SERVICIO[indice])
        agregar(f"llegada_{nombre}", entre[tipo == indice],
                par.MEDIA_LLEGADA[indice])
    agregar("servicio_mezcla", servicio, par.momentos_mezcla()[0], ks=False)
    agregar("llegada_D1_mezcla", entre, 1 / par.tasa_llegadas(par.D1),
            ks=False)
    agregar("llegada_D2", pico, 1 / par.TASA_HORA_PICO)
    conteo = np.bincount(tipo, minlength=4)
    prueba = stats.chisquare(conteo, par.PROPORCION * conteo.sum())
    for indice, nombre in enumerate(par.TIPOS):
        filas.append({
            "parametro": f"proporcion_{nombre}",
            "esperado": float(par.PROPORCION[indice]),
            "simulado": float(conteo[indice] / conteo.sum()),
            "n": int(conteo.sum()),
            "error_relativo": float(conteo[indice] / conteo.sum()
                                    / par.PROPORCION[indice] - 1),
            "p_t": np.nan, "p_ks": np.nan,
            "p_chi2": float(prueba.pvalue),
        })
    return pd.DataFrame(filas)


def validar_lindley(num_replicas, configuraciones, semilla=par.SEMILLA,
                    num_usuarios=par.N_USUARIOS):
    """Compara el simulador de eventos con Lindley y mide sus tiempos."""
    semillas = gen.semillas_replicas(num_replicas, semilla)
    filas = []
    for config in configuraciones:
        dif, iguales, t_eventos, t_lindley = 0.0, True, 0.0, 0.0
        for semilla_rep in semillas:
            usu = gen.generar(semilla_rep, par.DEMANDAS[config.demanda],
                              num_usuarios)
            inicio = time.perf_counter()
            res = simular(usu, config.cajeros, par.ALEATORIA)
            t_eventos += time.perf_counter() - inicio
            inicio = time.perf_counter()
            espera, cajero = simular_lindley(usu, config.cajeros)
            t_lindley += time.perf_counter() - inicio
            dif = max(dif, float(np.max(np.abs(espera - res.espera))))
            iguales &= bool(np.array_equal(cajero, res.cajero))
        filas.append({"configuracion": config.codigo,
                      "replicas": num_replicas, "mismos_cajeros": iguales,
                      "dif_max": dif, "seg_eventos": t_eventos,
                      "seg_lindley": t_lindley,
                      "aceleracion": t_eventos / t_lindley})
    return pd.DataFrame(filas)


def teoria_vs_simulacion(datos_global):
    """Compara Wq, W, Lq y ρ simulados con M/M/1, P-K y Kingman.

    Se usan las configuraciones estables con asignación aleatoria (cada
    cajero es una cola de un servidor) y, como referencia, la fila única
    contra M/G/c. La prueba t es sobre las medias de las réplicas.
    """
    filas = []
    con_corte = datos_global[datos_global["corte"] == "con_corte"]
    for config in configs_estables():
        bloque = con_corte[con_corte["configuracion"] == config.codigo]
        demanda = par.DEMANDAS[config.demanda]
        if config.asignacion == par.ALEATORIA:
            predicho = teoria.por_cajero(demanda, config.cajeros)
            modelos = {"M/M/1": predicho["mm1"], "M/G/1 (P-K)":
                       predicho["mg1"], "Kingman": predicho["kingman"]}
        elif config.asignacion == par.UNICA:
            lam = par.tasa_llegadas(demanda)
            media, _, cv2 = par.momentos_mezcla()
            modelos = {"M/G/c (Lee-Longton)":
                       teoria.mgc(lam, media, cv2, config.cajeros)}
        else:
            continue
        for modelo, valores in modelos.items():
            for metrica in ("wq", "w"):
                ic = intervalo_t(bloque[metrica])
                esperado = valores[metrica]
                filas.append({
                    "configuracion": config.codigo, "modelo": modelo,
                    "metrica": metrica, "teorico": esperado,
                    "simulado": ic["media"], "li": ic["li"], "ls": ic["ls"],
                    "error_relativo": ic["media"] / esperado - 1,
                    "valor_p": float(stats.ttest_1samp(
                        bloque[metrica], esperado).pvalue),
                    "dentro_ic": bool(ic["li"] <= esperado <= ic["ls"]),
                })
    return pd.DataFrame(filas)


def sensibilidad(num_replicas, corte, semilla=par.SEMILLA,
                 num_usuarios=par.N_USUARIOS):
    """Respuesta de Wq a cambios de ±10 % en los parámetros.

    Usa la configuración base (D1, 3 cajeros, aleatoria) y la de hora pico
    con 5 cajeros aleatoria, calculadas con Lindley (verificado igual al
    simulador de eventos). Para cada caso compara con la teoría.
    """
    casos = {
        "Base": {},
        "Servicio −10 %": {"media_servicio": par.MEDIA_SERVICIO * 0.9},
        "Servicio +10 %": {"media_servicio": par.MEDIA_SERVICIO * 1.1},
        "Llegadas −10 % (más demanda)": {"media_llegada":
                                         par.MEDIA_LLEGADA * 0.9},
        "Llegadas +10 % (menos demanda)": {"media_llegada":
                                           par.MEDIA_LLEGADA * 1.1},
        "Lentos 20 % / muy lentos 35 %": {
            "proporcion": np.array([0.25, 0.20, 0.20, 0.35])},
        "Lentos 35 % / muy lentos 20 %": {
            "proporcion": np.array([0.25, 0.20, 0.35, 0.20])},
    }
    semillas = gen.semillas_replicas(num_replicas, semilla)
    filas = []
    for demanda, cajeros in (("D1", 3), ("D2", 5)):
        dem = par.DEMANDAS[demanda]
        for caso, cambios in casos.items():
            if demanda == "D2" and "media_llegada" in cambios:
                # En hora pico la tasa total se recalcula con las medias.
                dem_caso = par.Demanda("D2", dem.nombre, "poisson", float(
                    np.sum(1 / cambios["media_llegada"])))
            else:
                dem_caso = dem
            esperas = []
            for semilla_rep in semillas:
                usu = gen.generar(semilla_rep, dem_caso, num_usuarios,
                                  **cambios)
                esperas.append(simular_lindley(usu, cajeros)[0][corte:]
                               .mean())
            ic = intervalo_t(esperas)
            predicho = teoria.por_cajero(dem_caso, cajeros, **cambios)
            filas.append({
                "demanda": demanda, "cajeros": cajeros, "caso": caso,
                "rho": predicho["mg1"]["rho"], "wq": ic["media"],
                "li": ic["li"], "ls": ic["ls"],
                "wq_mg1": predicho["mg1"]["wq"],
                "wq_kingman": predicho["kingman"]["wq"],
            })
    tabla = pd.DataFrame(filas)
    base = tabla[tabla["caso"] == "Base"].set_index("demanda")["wq"]
    tabla["cambio_vs_base"] = tabla["wq"] / tabla["demanda"].map(base) - 1
    return tabla
