"""Estado estable, criterios de decisión y ejecución de réplicas."""

import numpy as np
import pytest

from parqueadero import analisis as an
from parqueadero import criterios
from parqueadero import estado_estable as ee
from parqueadero import parametros as par
from parqueadero.experimento import correr, resumen


# ---------------------------------------------------------------------------
# Estado estable
# ---------------------------------------------------------------------------
def test_media_acumulada():
    """Media de los primeros k valores."""
    np.testing.assert_allclose(ee.media_acumulada([2, 4, 6, 8]),
                               [2, 3, 4, 5])


def test_metodo_curso_con_transitorio():
    """El corte deja la media acumulada dentro de las bandas.

    La media acumulada arrastra el arranque (su sesgo baja como 1/k), así
    que el método corta después del transitorio real (200 valores): es
    conservador, pero nunca corta antes.
    """
    rng = np.random.default_rng(3)
    serie = np.concatenate((np.linspace(0, 1, 200),
                            1 + 0.05 * rng.standard_normal(5000)))
    res = ee.metodo_curso(serie)
    assert res.media == pytest.approx(serie.mean())
    assert res.ancho == pytest.approx(np.std(res.acumulada, ddof=1))
    literal = ee.metodo_curso(serie, ee.BANDA_VARIANZA)
    assert literal.ancho == pytest.approx(np.var(res.acumulada, ddof=1))
    assert 200 <= res.corte < len(serie) // 2
    dentro = res.acumulada[res.corte:]
    assert np.all((dentro >= res.banda_inferior)
                  & (dentro <= res.banda_superior))
    assert not (res.banda_inferior <= res.acumulada[res.corte - 1]
                <= res.banda_superior)


def test_metodo_curso_literal_depende_de_la_unidad():
    """Con la varianza el corte cambia al pasar de minutos a segundos."""
    rng = np.random.default_rng(4)
    serie = np.concatenate((np.linspace(0, 1, 200),
                            1 + 0.3 * rng.standard_normal(5000)))
    minutos = ee.metodo_curso(serie, ee.BANDA_VARIANZA).corte
    segundos = ee.metodo_curso(serie * 60, ee.BANDA_VARIANZA).corte
    assert minutos != segundos
    # Con la desviación estándar el corte no depende de la unidad.
    assert ee.metodo_curso(serie).corte == ee.metodo_curso(serie * 60).corte


def test_metodo_curso_banda_desconocida():
    """Una banda que no existe produce un error."""
    with pytest.raises(ValueError):
        ee.metodo_curso(np.ones(10), "otra")


def test_metodo_curso_sin_transitorio():
    """Una serie constante no tiene nada que eliminar."""
    assert ee.metodo_curso(np.ones(100)).corte == 0


def _guia_literal(datos, ventana):
    """Código de la guía tal como está escrito, con ciclos."""
    promedios = [np.mean(datos[i:i + ventana])
                 for i in range(len(datos) - ventana)]
    varianzas = [np.var(promedios[i:i + ventana])
                 for i in range(len(promedios) - ventana)]
    return int(np.argmin(varianzas)) + ventana, promedios, varianzas


def test_metodo_guia_igual_al_codigo_literal():
    """La versión vectorizada da lo mismo que los ciclos de la guía."""
    datos = np.random.default_rng(5).exponential(2.0, 700)
    corte, promedios, varianzas = _guia_literal(datos, 50)
    res = ee.metodo_guia(datos, 50)
    assert res.corte == corte
    np.testing.assert_allclose(res.promedios, promedios)
    np.testing.assert_allclose(res.varianzas, varianzas)


def test_metodo_guia_puede_cortar_tarde():
    """El argmin de la varianza cae donde la serie está más quieta."""
    rng = np.random.default_rng(8)
    serie = np.concatenate((np.linspace(0, 1, 100),
                            1 + rng.standard_normal(3000)))
    serie[2500:2700] = 1.0  # tramo quieto muy tarde
    assert ee.metodo_guia(serie).corte > 2400


def test_media_movil_welch():
    """Ventana creciente al inicio y centrada después."""
    serie = np.arange(1.0, 11.0)
    movil = ee.media_movil_welch(serie, 2)
    # i = 1: (1); i = 2: (1+2+3)/3; i = 3..8: centrada de 5 valores.
    np.testing.assert_allclose(movil, [1, 2, 3, 4, 5, 6, 7, 8])


def test_metodo_welch():
    """Promedia réplicas y corta donde la curva entra en la banda."""
    rng = np.random.default_rng(9)
    base = 1 - np.exp(-np.arange(4000) / 150)
    matriz = base + 0.3 * rng.standard_normal((20, 4000))
    res = ee.metodo_welch(matriz, ventana=50, tolerancia=0.05, sostener=200)
    np.testing.assert_allclose(res.promedio, matriz.mean(axis=0))
    assert res.referencia == pytest.approx(1.0, abs=0.02)
    # 1 - e^{-t/150} pasa 0,95 cerca de t = 450.
    assert 300 < res.corte_primera <= res.corte < 800


def test_welch_regla_sostenida_ignora_picos():
    """Un pico aislado dentro de la banda no cuenta como entrada sostenida."""
    curva = np.concatenate((np.zeros(100), [1.0], np.zeros(100),
                            np.ones(1000)))
    matriz = np.vstack([curva, curva])
    res = ee.metodo_welch(matriz, ventana=0, tolerancia=0.05, sostener=50)
    assert res.corte_primera == 100
    assert res.corte == 201


def test_cortes_por_replica():
    """Devuelve un par de cortes por réplica."""
    matriz = np.random.default_rng(2).exponential(1.0, (3, 500))
    assert len(ee.cortes_por_replica(matriz)) == 3


# ---------------------------------------------------------------------------
# Criterios de decisión
# ---------------------------------------------------------------------------
def test_niveles_de_servicio():
    """Aceptable por debajo, crítico por encima e intermedio en medio."""
    assert criterios.nivel_servicio(2.9, 3, 5) == criterios.ACEPTABLE
    assert criterios.nivel_servicio(4.0, 3, 5) == criterios.INTERMEDIO
    assert criterios.nivel_servicio(5.1, 3, 5) == criterios.CRITICO


def test_niveles_de_utilizacion():
    """Subutilizado < 60 % ≤ aceptable ≤ 85 % < intermedio ≤ 90 % < crítico."""
    assert criterios.nivel_utilizacion(0.26) == criterios.SUBUTILIZADO
    assert criterios.nivel_utilizacion(0.70) == criterios.ACEPTABLE
    assert criterios.nivel_utilizacion(0.88) == criterios.INTERMEDIO
    assert criterios.nivel_utilizacion(0.95) == criterios.CRITICO


def test_evaluar_y_regla():
    """Subutilizado no impide cumplir la regla; un crítico sí."""
    holgado = {"wq": 0.2, "w": 3.8, "lq_fila": 0.1, "p_espera": 0.01,
               "rho": 0.26}
    ev = criterios.evaluar(holgado)
    assert ev["cumple_servicio"] == 4 and ev["cumple_total"] == 4
    assert ev["cumple_regla"]
    saturado = {**holgado, "wq": 15.0}
    assert not criterios.evaluar(saturado)["cumple_regla"]
    en_rango = {**holgado, "rho": 0.76, "wq": 15.0}
    ev = criterios.evaluar(en_rango)
    assert ev["niveles"]["rho"] == criterios.ACEPTABLE
    assert ev["hay_critico"] and not ev["cumple_regla"]


def test_recomendar_el_menor_numero_de_cajeros():
    """Elige la configuración que cumple con menos cajeros y menor Wq."""
    def evaluacion(espera):
        return criterios.evaluar({"wq": espera, "w": 4, "lq_fila": 1,
                                  "p_espera": 0.05, "rho": 0.7})
    mal = criterios.evaluar({"wq": 9, "w": 12, "lq_fila": 6,
                             "p_espera": 0.4, "rho": 0.95})
    opciones = [(par.Configuracion("D2", 4, par.ALEATORIA), mal),
                (par.Configuracion("D2", 5, par.CORTA), evaluacion(1.2)),
                (par.Configuracion("D2", 5, par.UNICA), evaluacion(0.9)),
                (par.Configuracion("D2", 6, par.ALEATORIA), evaluacion(0.5))]
    elegida = criterios.recomendar(opciones)
    assert elegida == par.Configuracion("D2", 5, par.UNICA)
    assert criterios.recomendar([opciones[0]]) is None


# ---------------------------------------------------------------------------
# Ejecución de réplicas
# ---------------------------------------------------------------------------
def test_correr_y_resumir():
    """Una corrida corta produce filas por réplica, tipo y cajero."""
    configs = [par.Configuracion("D1", 3, par.ALEATORIA),
               par.Configuracion("D1", 3, par.UNICA)]
    datos = correr(3, configs, {"sin_corte": 0, "con_corte": {"*": 100}},
                   series=("D1-3-aleatoria",), num_usuarios=1000,
                   procesos=1)
    glob = datos["global"]
    assert len(glob) == 3 * 2 * 2
    assert set(glob["usuarios_eliminados"]) == {0, 100}
    assert len(datos["tipo"]) == len(glob) * 4
    assert len(datos["cajero"]) == len(glob) * 3
    assert datos["series"]["D1-3-aleatoria"][0].shape == (3, 1000)
    tabla = resumen(glob)
    assert len(tabla) == 4
    assert (tabla["n"] == 3).all()
    assert {"wq_li", "wq_ls", "wq_er"} <= set(tabla.columns)


def test_resultado_no_depende_de_los_procesos():
    """Correr en uno o en dos procesos da lo mismo."""
    configs = [par.Configuracion("D2", 5, par.CORTA)]
    uno = correr(2, configs, num_usuarios=500, procesos=1)["global"]
    dos = correr(2, configs, num_usuarios=500, procesos=2)["global"]
    np.testing.assert_allclose(uno["wq"], dos["wq"])


# ---------------------------------------------------------------------------
# Análisis
# ---------------------------------------------------------------------------
def test_estabilidad_de_las_configuraciones():
    """D2 con 3 cajeros es inestable; con 4 ya es estable."""
    assert not an.es_estable(par.Configuracion("D2", 3, par.ALEATORIA))
    assert an.es_estable(par.Configuracion("D2", 4, par.UNICA))
    assert an.es_estable(par.Configuracion("D1", 1, par.ALEATORIA))


def test_compatibilidad_de_cortes():
    """Con una serie estacionaria dos cortes dan medias compatibles."""
    matriz = np.random.default_rng(11).exponential(2.0, (15, 3000))
    tabla = an.compatibilidad(matriz, {"a": 100, "b": 400})
    assert tabla["compatible"].all()
    assert tabla.loc[0, "dif"] == 0
    np.testing.assert_allclose(tabla.loc[1, "wq"], matriz[:, 400:].mean())


def test_criterios_marcan_inestable():
    """La configuración inestable no recibe medias y no cumple la regla."""
    configs = [par.Configuracion("D2", 3, par.ALEATORIA),
               par.Configuracion("D2", 6, par.UNICA)]
    datos = correr(3, configs, {"con_corte": {"*": 200, "D2-3-aleatoria": 0}},
                   num_usuarios=2000, procesos=1)
    tabla = an.tabla_criterios(resumen(datos["global"]), configs)
    inestable = tabla.set_index("configuracion").loc["D2-3-aleatoria"]
    assert not inestable["estable"] and not inestable["cumple_regla"]
    assert np.isnan(inestable["wq"])
    assert inestable["nivel_wq"] == criterios.CRITICO


def test_crecimiento_inestable():
    """Los tramos cubren toda la corrida."""
    matriz = np.tile(np.arange(100.0), (2, 1))
    tabla = an.crecimiento_inestable(matriz, tramos=4)
    assert list(tabla["desde"]) == [1, 26, 51, 76]
    assert tabla["wq"].is_monotonic_increasing


# ---------------------------------------------------------------------------
# Condición de estabilidad
# ---------------------------------------------------------------------------
def test_tabla_estabilidad():
    """ρ = λ·E[S] / c; solo D2 con 3 cajeros tiene ρ ≥ 1."""
    tabla = an.tabla_estabilidad()
    assert len(tabla) == sum(len(c) for c in par.CAJEROS_POR_DEMANDA.values())
    np.testing.assert_allclose(tabla.rho,
                               tabla["lambda"] * tabla.media_servicio
                               / tabla.cajeros)
    inestables = tabla[~tabla.estable]
    assert list(zip(inestables.demanda, inestables.cajeros)) == [("D2", 3)]
    base = tabla[(tabla.demanda == "D1") & (tabla.cajeros == 3)]
    assert base.rho.iloc[0] == pytest.approx(0.2581, abs=1e-4)


def test_estabilidad_coincide_con_configuraciones():
    """Ninguna configuración inestable se analiza en estado estable."""
    tabla = an.tabla_estabilidad().set_index(["demanda", "cajeros"])
    for config in par.CONFIGURACIONES:
        assert an.es_estable(config) == \
            tabla.loc[(config.demanda, config.cajeros), "estable"]
    assert an.CONFIG_INESTABLE not in an.configs_estables()
    assert an.CONFIG_CORTE in an.configs_estables()


def test_estabilidad_por_tipo_con_cajero_propio():
    """Con un cajero por tipo, el normal (ρ = 3/3 = 1) no se estabiliza."""
    tabla = an.tabla_estabilidad_por_tipo(n_usuarios=8_000, n_replicas=20)
    np.testing.assert_allclose(tabla.rho_dedicado, [1 / 3, 1, 0.8, 6 / 7])
    normal = tabla.set_index("tipo").loc["normal"]
    assert not normal.estable_dedicado
    assert normal.wq_teorica == np.inf
    assert normal.wq_ultimo_tramo > 2 * normal.wq_primer_tramo
    estables = tabla[tabla.estable_dedicado]
    np.testing.assert_allclose(estables.wq_ultimo_tramo, estables.wq_teorica,
                               rtol=0.25)
