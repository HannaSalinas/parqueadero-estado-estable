"""Métricas, intervalos, réplicas, teoría y calibración de las entradas."""

import math

import numpy as np
import pytest
from scipy import stats

from parqueadero import parametros as par
from parqueadero import replicas, teoria
from parqueadero import usuarios as gen
from parqueadero.metricas import intervalo_t, resumir, solape
from parqueadero.simulador import simular


# ---------------------------------------------------------------------------
# Métricas de una corrida
# ---------------------------------------------------------------------------
def test_solape():
    """Tramo de cada intervalo dentro de la ventana."""
    np.testing.assert_allclose(
        solape(np.array([0, 2, 5, 9]), np.array([3, 4, 8, 12]), 2, 10),
        [1, 2, 3, 1])


def test_resumir_a_mano():
    """Métricas del caso de un cajero con llegadas 0, 1, 2 y servicio 2."""
    usu = gen.desde_arreglos([0, 1, 2, 6], [2, 2, 2, 1], tipo=[0, 1, 1, 3])
    glob, por_tipo, por_cajero = resumir(simular(usu, 1))
    assert glob["n"] == 4
    assert glob["wq"] == pytest.approx((0 + 1 + 2 + 0) / 4)
    assert glob["w"] == pytest.approx((2 + 3 + 4 + 1) / 4)
    # Ventana [0, 6]: en fila 1 + 2 = 3 min; pagando 6 min; en sistema
    # 2 + 3 + 4 + 0 = 9 min (el último llega en t = 6, fin de la ventana).
    assert glob["lq"] == pytest.approx(3 / 6)
    assert glob["rho"] == pytest.approx(6 / 6)
    assert glob["l"] == pytest.approx(9 / 6)
    assert glob["p_esperar"] == pytest.approx(0.5)
    assert por_tipo[1]["n"] == 2 and por_tipo[1]["wq"] == pytest.approx(1.5)
    assert por_tipo[2]["n"] == 0 and math.isnan(por_tipo[2]["wq"])
    assert por_cajero[0]["n"] == 4


def test_resumir_con_corte():
    """El corte elimina los primeros usuarios de las medias por usuario."""
    usu = gen.desde_arreglos([0, 1, 2, 6], [2, 2, 2, 1])
    glob, _, _ = resumir(simular(usu, 1), corte=2)
    assert glob["n"] == 2
    assert glob["wq"] == pytest.approx((2 + 0) / 2)
    # Ventana [2, 6]: en fila el tercero de 2 a 4.
    assert glob["lq"] == pytest.approx(2 / 4)
    with pytest.raises(ValueError):
        resumir(simular(usu, 1), corte=3)


def test_lq_por_fila():
    """Con filas propias Lq por fila es Lq/c; con fila única es Lq."""
    usu = gen.generar(gen.semillas_replicas(1)[0], par.D2, 2000)
    propia, _, _ = resumir(simular(usu, 4, par.ALEATORIA))
    unica, _, _ = resumir(simular(usu, 4, par.UNICA))
    assert propia["lq_fila"] == pytest.approx(propia["lq"] / 4)
    assert unica["lq_fila"] == pytest.approx(unica["lq"])


def test_little_en_la_ventana():
    """L ≈ λ·W y Lq ≈ λ·Wq en una corrida larga después del corte."""
    usu = gen.generar(gen.semillas_replicas(1)[0], par.D2, 20_000)
    glob, por_tipo, _ = resumir(simular(usu, 5), corte=2000)
    assert glob["lq"] == pytest.approx(glob["lambda"] * glob["wq"], rel=0.02)
    assert glob["l"] == pytest.approx(glob["lambda"] * glob["w"], rel=0.02)
    # La suma de L por tipo es L total.
    assert sum(t["l"] for t in por_tipo) == pytest.approx(glob["l"])


# ---------------------------------------------------------------------------
# Intervalos y réplicas
# ---------------------------------------------------------------------------
def test_intervalo_t_contra_scipy():
    """El intervalo coincide con el de scipy."""
    datos = np.array([2.1, 2.5, 1.9, 2.8, 2.2, 2.4])
    ic = intervalo_t(datos)
    li, ls = stats.t.interval(0.95, len(datos) - 1, loc=datos.mean(),
                              scale=stats.sem(datos))
    assert ic["li"] == pytest.approx(li)
    assert ic["ls"] == pytest.approx(ls)
    assert ic["er"] == pytest.approx((ls - li) / 2 / datos.mean())


def test_intervalo_t_con_un_dato():
    """Con un solo dato no hay intervalo."""
    assert math.isnan(intervalo_t([3.0])["me"])


def test_formula_de_replicas():
    """n = n0·(ER0/ER*)² y el t iterativo cumplen el error objetivo."""
    rng = np.random.default_rng(1)
    datos = rng.normal(10, 2, size=10)
    calculo = replicas.calcular(datos)
    er0 = calculo["er0"]
    assert calculo["n_formula"] == math.ceil(10 * (er0 / 0.05) ** 2)
    n_iter = calculo["n_t_iterativo"]
    t_n = stats.t.ppf(0.975, n_iter - 1)
    assert t_n * calculo["de"] / math.sqrt(n_iter) / calculo["media"] <= 0.05
    t_antes = stats.t.ppf(0.975, n_iter - 2)
    assert t_antes * calculo["de"] / math.sqrt(n_iter - 1) \
        / calculo["media"] > 0.05
    assert calculo["n_requerido"] >= max(10, calculo["n_formula"])


# ---------------------------------------------------------------------------
# Teoría
# ---------------------------------------------------------------------------
def test_mm1_ejemplo_de_la_guia():
    """Usuario rápido de la guía: λ = 1/3, μ = 1."""
    res = teoria.mm1(1 / 3, 1.0)
    assert res["l"] == pytest.approx(0.5)
    assert res["lq"] == pytest.approx(1 / 6)
    assert res["w"] == pytest.approx(1.5)
    assert res["wq"] == pytest.approx(0.5)
    assert res["p0"] == pytest.approx(2 / 3)


def test_mm1_inestable():
    """Con ρ ≥ 1 las colas son infinitas."""
    assert math.isinf(teoria.mm1(1 / 3, 1 / 3)["wq"])


def test_pk_se_reduce_a_mm1():
    """Con servicio exponencial (E[S²] = 2/μ²) P-K da lo mismo que M/M/1."""
    lam, media = 0.2, 3.0
    assert teoria.mg1(lam, media, 2 * media ** 2)["wq"] == pytest.approx(
        teoria.mm1(lam, 1 / media)["wq"])


def test_erlang_c():
    """Valor conocido: c = 2, carga 1 → P(esperar) = 1/3."""
    assert teoria.erlang_c(2, 1.0) == pytest.approx(1 / 3)
    # Con c = 1 es ρ.
    assert teoria.erlang_c(1, 0.4) == pytest.approx(0.4)


def test_momentos_de_la_mezcla():
    """E[S] = 3,6 min, E[A] = 4,65 min en la demanda normal."""
    media, segundo, cv2 = par.momentos_mezcla()
    assert media == pytest.approx(3.6)
    assert segundo == pytest.approx(32.7)
    assert cv2 == pytest.approx(32.7 / 3.6 ** 2 - 1)
    assert 1 / par.tasa_llegadas(par.D1) == pytest.approx(4.65)
    assert par.TASA_HORA_PICO == pytest.approx(1 / 3 + 1 / 3 + 1 / 5 + 1 / 7)


def test_cargas_y_lectura_descartada():
    """Cargas de las dos demandas y de la lectura por tipo."""
    assert teoria.carga_total(par.D1) == pytest.approx(3.6 / 4.65)
    assert teoria.carga_total(par.D2) / 3 > 1  # inestable con 3 cajeros
    descartada = teoria.lectura_por_tipo()
    assert descartada["proporciones"][0] == pytest.approx((1 / 3)
                                                          / descartada["tasa"])
    assert descartada["rho_3"] == pytest.approx(
        (1 / 3 + 1 + 4 / 5 + 6 / 7) / 3)


def test_cv2_separado():
    """Repartir al azar un proceso de Poisson deja CV² = 1."""
    assert teoria.cv2_separado(1.0, 3) == pytest.approx(1.0)
    assert teoria.cv2_separado(1.3, 1) == pytest.approx(1.3)


def test_cv2_separado_por_simulacion():
    """El CV² de las llegadas a un cajero coincide con p·CV² + 1 - p."""
    usu = gen.generar(gen.semillas_replicas(1)[0], par.D1, 200_000)
    llegadas = usu.llegada[np.minimum((usu.azar * 3).astype(int), 2) == 0]
    tiempos = np.diff(llegadas)
    cv2 = tiempos.var() / tiempos.mean() ** 2
    assert cv2 == pytest.approx(
        teoria.cv2_separado(teoria.cv2_llegadas_d1(), 3), rel=0.03)


# ---------------------------------------------------------------------------
# Calibración: las entradas simuladas reproducen la tabla del enunciado
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module", name="muestra")
def fixture_muestra():
    """Una corrida grande de cada demanda."""
    semilla = gen.semillas_replicas(1)[0]
    return {dem: gen.generar(semilla, par.DEMANDAS[dem], 200_000)
            for dem in ("D1", "D2")}


def test_proporciones_chi_cuadrado(muestra):
    """Las proporciones de tipos no difieren de 25/20/27,5/27,5."""
    conteo = np.bincount(muestra["D1"].tipo, minlength=4)
    _, valor_p = stats.chisquare(conteo, par.PROPORCION * conteo.sum())
    assert valor_p > 0.01


@pytest.mark.parametrize("indice", range(4))
def test_servicio_exponencial_por_tipo(muestra, indice):
    """El servicio de cada tipo es exponencial con la media de la tabla."""
    usu = muestra["D1"]
    servicio = usu.servicio[usu.tipo == indice]
    media = par.MEDIA_SERVICIO[indice]
    assert stats.ttest_1samp(servicio, media).pvalue > 0.01
    assert stats.kstest(servicio, "expon", args=(0, media)).pvalue > 0.01


@pytest.mark.parametrize("indice", range(4))
def test_llegada_exponencial_por_tipo(muestra, indice):
    """En D1 el tiempo hasta la llegada usa la media de llegada del tipo."""
    usu = muestra["D1"]
    entre = np.diff(usu.llegada, prepend=0.0)[usu.tipo == indice]
    media = par.MEDIA_LLEGADA[indice]
    assert stats.ttest_1samp(entre, media).pvalue > 0.01
    assert stats.kstest(entre, "expon", args=(0, media)).pvalue > 0.01


def test_llegadas_hora_pico(muestra):
    """En D2 el tiempo entre llegadas es exponencial con λ = suma de tasas."""
    entre = np.diff(muestra["D2"].llegada, prepend=0.0)
    media = 1 / par.TASA_HORA_PICO
    assert stats.ttest_1samp(entre, media).pvalue > 0.01
    assert stats.kstest(entre, "expon", args=(0, media)).pvalue > 0.01


def test_azar_uniforme(muestra):
    """El número para elegir cajero es uniforme en [0, 1)."""
    assert stats.kstest(muestra["D1"].azar, "uniform").pvalue > 0.01


# ---------------------------------------------------------------------------
# Validación rápida contra la teoría
# ---------------------------------------------------------------------------
def test_mm1_puro_contra_teoria():
    """Una cola M/M/1 pura (un tipo) reproduce Wq teórico."""
    rng = np.random.default_rng(7)
    lam, media = 0.25, 3.0  # ρ = 0,75; Wq teórico = 9 min
    esperas = []
    for _ in range(20):
        usu = gen.desde_arreglos(np.cumsum(rng.exponential(1 / lam, 20_000)),
                                 rng.exponential(media, 20_000))
        glob, _, _ = resumir(simular(usu, 1), corte=2000)
        esperas.append(glob["wq"])
    ic = intervalo_t(esperas)
    assert ic["li"] <= teoria.mm1(lam, 1 / media)["wq"] <= ic["ls"]


def test_hora_pico_contra_pollaczek_khinchine():
    """En D2 cada cajero con asignación aleatoria es M/G/1 exacto."""
    semillas = gen.semillas_replicas(12)
    esperas = []
    for semilla in semillas:
        usu = gen.generar(semilla, par.D2, 20_000)
        glob, _, _ = resumir(simular(usu, 6), corte=2000)
        esperas.append(glob["wq"])
    ic = intervalo_t(esperas)
    teorico = teoria.por_cajero(par.D2, 6)["mg1"]["wq"]
    assert ic["li"] <= teorico <= ic["ls"]
