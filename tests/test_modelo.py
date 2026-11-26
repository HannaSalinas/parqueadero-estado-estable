"""Verificación del simulador: casos a mano, trazas, invariantes y Lindley."""

import numpy as np
import pytest

from parqueadero import parametros as par
from parqueadero import usuarios as gen
from parqueadero.lindley import (esperas_lindley, esperas_lindley_matriz,
                                 simular_lindley)
from parqueadero.simulador import simular


@pytest.fixture(scope="module", name="lote")
def fixture_lote():
    """Usuarios de dos réplicas cortas por demanda."""
    semillas = gen.semillas_replicas(2)
    return {dem: [gen.generar(s, par.DEMANDAS[dem], 3000) for s in semillas]
            for dem in ("D1", "D2")}


# ---------------------------------------------------------------------------
# Casos hechos a mano
# ---------------------------------------------------------------------------
def test_un_cajero_a_mano():
    """Llegadas 0, 1, 2 con servicios de 2 min: esperan 0, 1 y 2 min."""
    usu = gen.desde_arreglos([0, 1, 2], [2, 2, 2])
    res = simular(usu, 1)
    np.testing.assert_allclose(res.inicio, [0, 2, 4])
    np.testing.assert_allclose(res.salida, [2, 4, 6])
    np.testing.assert_allclose(res.espera, [0, 1, 2])
    # El segundo usuario espera de 1 a 2 y el tercero de 2 a 4: el área
    # bajo la curva de la fila es 1 + 2 = 3.
    assert res.area_fila == pytest.approx(3.0)
    assert res.area_sistema == pytest.approx(res.sistema.sum())


def test_atencion_inmediata_si_el_cajero_esta_libre():
    """Si el cajero está libre el usuario empieza a pagar al llegar."""
    usu = gen.desde_arreglos([0, 5, 10], [1, 1, 1])
    res = simular(usu, 1)
    np.testing.assert_allclose(res.espera, 0)


def test_salida_antes_que_llegada_simultanea():
    """Si alguien sale justo cuando otro llega, el que llega no espera."""
    usu = gen.desde_arreglos([0, 2], [2, 1])
    res = simular(usu, 1)
    np.testing.assert_allclose(res.espera, [0, 0])


def test_asignacion_aleatoria_a_mano():
    """Con azar < 1/2 va al cajero 0 y con azar ≥ 1/2 al cajero 1."""
    usu = gen.desde_arreglos([0, 0.5, 1, 1.5], [3, 3, 3, 3],
                             azar=[0.1, 0.9, 0.2, 0.7])
    res = simular(usu, 2, par.ALEATORIA)
    np.testing.assert_array_equal(res.cajero, [0, 1, 0, 1])
    np.testing.assert_allclose(res.inicio, [0, 0.5, 3, 3.5])


def test_fila_mas_corta_a_mano():
    """El usuario va al cajero con menos personas; empates al azar."""
    # Tres usuarios casi juntos con dos cajeros: el primero elige al azar
    # entre los dos vacíos (azar 0.9 → cajero 1), el segundo va al vacío
    # (cajero 0) y el tercero empata (1 y 1) y el azar 0.2 lo manda al 0.
    usu = gen.desde_arreglos([0, 0.1, 0.2], [5, 5, 5],
                             azar=[0.9, 0.9, 0.2])
    res = simular(usu, 2, par.CORTA)
    np.testing.assert_array_equal(res.cajero, [1, 0, 0])
    np.testing.assert_allclose(res.inicio, [0, 0.1, 5.1])


def test_fila_unica_a_mano():
    """En la fila única el primero de la fila pasa al cajero que se libere."""
    usu = gen.desde_arreglos([0, 0, 1, 2], [4, 2, 3, 1],
                             azar=[0.0, 0.0, 0.0, 0.0])
    res = simular(usu, 2, par.UNICA)
    # Usuario 0 → cajero 0 (0 a 4); usuario 1 → cajero 1 (0 a 2);
    # usuario 2 espera y pasa al cajero 1 en t = 2 (2 a 5); usuario 3
    # espera y pasa al cajero 0 en t = 4.
    np.testing.assert_array_equal(res.cajero, [0, 1, 1, 0])
    np.testing.assert_allclose(res.inicio, [0, 0, 2, 4])
    np.testing.assert_allclose(res.espera, [0, 0, 1, 2])


def test_traza_de_eventos():
    """La traza registra llegadas, inicios y salidas en orden."""
    usu = gen.desde_arreglos([0, 1], [2, 2])
    res = simular(usu, 1, traza=True)
    eventos = [fila[:3] for fila in res.traza]
    assert eventos == [(0, "llegada", 0), (0, "inicio", 0),
                       (1, "llegada", 1), (2, "salida", 0),
                       (2, "inicio", 1), (4, "salida", 1)]
    # Columnas de estado: en fila y en sistema después de cada evento.
    assert [fila[4:] for fila in res.traza] == [
        (0, 1), (0, 1), (1, 2), (1, 1), (0, 1), (0, 0)]


def test_asignacion_desconocida():
    """Una asignación que no existe produce un error."""
    with pytest.raises(ValueError):
        simular(gen.desde_arreglos([0], [1]), 1, "otra")


# ---------------------------------------------------------------------------
# Invariantes
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("asignacion", par.ASIGNACIONES)
@pytest.mark.parametrize("demanda", ["D1", "D2"])
def test_invariantes(lote, demanda, asignacion):
    """Reglas que se deben cumplir en cualquier corrida."""
    usu = lote[demanda][0]
    cajeros = 4 if demanda == "D2" else 3
    res = simular(usu, cajeros, asignacion)
    # Todos atendidos una vez, por un cajero válido.
    assert np.all((res.cajero >= 0) & (res.cajero < cajeros))
    assert not np.isnan(res.salida).any()
    # Nadie empieza antes de llegar y el pago dura su servicio.
    assert np.all(res.espera >= -1e-12)
    np.testing.assert_allclose(res.salida - res.inicio, usu.servicio)
    for caja in range(cajeros):
        de_caja = np.flatnonzero(res.cajero == caja)
        orden = np.argsort(res.inicio[de_caja])
        inicios = res.inicio[de_caja][orden]
        salidas = res.salida[de_caja][orden]
        # Un cajero no atiende a dos usuarios a la vez.
        assert np.all(inicios[1:] >= salidas[:-1] - 1e-9)
        if asignacion != par.UNICA:
            # FIFO dentro de cada fila: se atiende en orden de llegada.
            assert np.all(np.diff(res.inicio[de_caja]) >= 0)
    if asignacion == par.UNICA:
        # FIFO en la fila compartida.
        assert np.all(np.diff(res.inicio) >= -1e-12)
    # Little sobre toda la corrida: el área bajo la curva de la fila es la
    # suma de las esperas, y la del sistema es la suma de los tiempos.
    assert res.area_fila == pytest.approx(res.espera.sum(), rel=1e-9)
    assert res.area_sistema == pytest.approx(res.sistema.sum(), rel=1e-9)


def test_fila_unica_nunca_deja_cajero_libre_con_fila(lote):
    """Con fila única nadie espera si algún cajero está libre."""
    usu = lote["D1"][0]
    res = simular(usu, 2, par.UNICA)
    for i in np.flatnonzero(res.espera > 0)[:300]:
        ocupados = np.sum((res.inicio <= usu.llegada[i])
                          & (res.salida > usu.llegada[i]))
        assert ocupados == 2


def test_un_cajero_da_lo_mismo_con_cualquier_asignacion(lote):
    """Con un solo cajero las tres asignaciones son la misma cola."""
    usu = lote["D1"][1]
    esperas = [simular(usu, 1, asig).espera for asig in par.ASIGNACIONES]
    np.testing.assert_allclose(esperas[0], esperas[1])
    np.testing.assert_allclose(esperas[0], esperas[2])


def test_fila_unica_espera_menos_que_aleatoria(lote):
    """Compartir la fila no puede empeorar la espera promedio aquí."""
    usu = lote["D2"][0]
    aleatoria = simular(usu, 5, par.ALEATORIA).espera.mean()
    unica = simular(usu, 5, par.UNICA).espera.mean()
    assert unica < aleatoria


# ---------------------------------------------------------------------------
# Comparación con la versión vectorizada (Lindley)
# ---------------------------------------------------------------------------
def test_lindley_a_mano():
    """Lindley da las mismas esperas del caso hecho a mano."""
    np.testing.assert_allclose(esperas_lindley([0, 1, 2], [2, 2, 2]),
                               [0, 1, 2])
    np.testing.assert_allclose(esperas_lindley([0, 5, 10], [1, 1, 1]), 0)
    assert esperas_lindley([], []).size == 0


def test_lindley_matriz_con_relleno():
    """El relleno al final no cambia las esperas reales."""
    llegadas = np.array([[0, 1, 2, 0], [0, 5, 0, 0]], dtype=float)
    servicios = np.array([[2, 2, 2, 0], [1, 1, 0, 0]], dtype=float)
    matriz = esperas_lindley_matriz(llegadas, servicios)
    np.testing.assert_allclose(matriz[0, :3], [0, 1, 2])
    np.testing.assert_allclose(matriz[1, :2], [0, 0])


@pytest.mark.parametrize("demanda,cajeros", [("D1", 1), ("D1", 2), ("D1", 3),
                                             ("D1", 4), ("D2", 4),
                                             ("D2", 5), ("D2", 3)])
def test_eventos_igual_a_lindley(lote, demanda, cajeros):
    """El simulador de eventos y Lindley dan las mismas esperas."""
    for usu in lote[demanda]:
        res = simular(usu, cajeros, par.ALEATORIA)
        espera, cajero = simular_lindley(usu, cajeros)
        np.testing.assert_array_equal(cajero, res.cajero)
        np.testing.assert_allclose(espera, res.espera, rtol=0, atol=1e-7)


# ---------------------------------------------------------------------------
# Semillas y números aleatorios comunes
# ---------------------------------------------------------------------------
def test_semillas_reproducibles():
    """La misma semilla da los mismos usuarios."""
    uno = gen.generar(gen.semillas_replicas(1)[0], par.D1, 500)
    dos = gen.generar(gen.semillas_replicas(1)[0], par.D1, 500)
    np.testing.assert_array_equal(uno.llegada, dos.llegada)
    np.testing.assert_array_equal(uno.servicio, dos.servicio)


def test_semilla_de_replica_no_depende_del_total():
    """La réplica 3 es la misma si se corren 5 o 50 réplicas."""
    corta = gen.semillas_replicas(5)[2]
    larga = gen.semillas_replicas(50)[2]
    uno = gen.generar(corta, par.D1, 200)
    dos = gen.generar(larga, par.D1, 200)
    np.testing.assert_array_equal(uno.llegada, dos.llegada)


def test_replicas_distintas():
    """Dos réplicas distintas no generan los mismos usuarios."""
    semillas = gen.semillas_replicas(2)
    uno = gen.generar(semillas[0], par.D1, 200)
    dos = gen.generar(semillas[1], par.D1, 200)
    assert not np.array_equal(uno.servicio, dos.servicio)


def test_numeros_comunes_entre_demandas():
    """D1 y D2 comparten tipo, servicio y azar; cambian las llegadas."""
    semilla = gen.semillas_replicas(1)[0]
    normal = gen.generar(semilla, par.D1, 500)
    pico = gen.generar(semilla, par.D2, 500)
    np.testing.assert_array_equal(normal.tipo, pico.tipo)
    np.testing.assert_array_equal(normal.servicio, pico.servicio)
    np.testing.assert_array_equal(normal.azar, pico.azar)
    # Mismo exponencial de base, escalado distinto.
    np.testing.assert_allclose(
        np.diff(normal.llegada, prepend=0) / par.MEDIA_LLEGADA[normal.tipo],
        np.diff(pico.llegada, prepend=0) * par.TASA_HORA_PICO)


def test_sorteo_de_tipos():
    """La transformada inversa respeta los cortes de las proporciones."""
    tipos = gen.sortear_tipos(np.array([0.0, 0.2499, 0.25, 0.4499, 0.45,
                                        0.7249, 0.7251, 0.9999]))
    np.testing.assert_array_equal(tipos, [0, 0, 1, 1, 2, 2, 3, 3])


def test_generar_no_altera_la_semilla():
    """Generar dos veces con la misma semilla da los mismos usuarios."""
    semilla = gen.semillas_replicas(1)[0]
    uno = gen.generar(semilla, par.D1, 300)
    dos = gen.generar(semilla, par.D1, 300)
    np.testing.assert_array_equal(uno.llegada, dos.llegada)
    # Las hijas coinciden con las del primer spawn de la semilla.
    copia = gen.semillas_replicas(1)[0]
    esperadas = [h.generate_state(2) for h in copia.spawn(4)]
    obtenidas = [h.generate_state(2) for h in gen.flujos(semilla)]
    np.testing.assert_array_equal(esperadas, obtenidas)
