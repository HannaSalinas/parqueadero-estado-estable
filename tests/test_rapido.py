"""Modo rápido: el estudio completo de punta a punta en pequeño."""

import sys

from parqueadero import __main__ as programa


def test_modo_rapido_genera_todo(tmp_path):
    """Una corrida mínima produce reporte, Excel, CSV y las 15 figuras."""
    ajustes = programa.Ajustes(num_usuarios=1500, n0=3, max_replicas=3,
                               dpi=50)
    ctx = programa.ejecutar(tmp_path / "salida", ajustes)
    salida = tmp_path / "salida"
    assert (salida / "reporte.txt").read_text(encoding="utf-8")
    assert (salida / "Contreras_Hanna_problemaParqueadero.xlsx").exists()
    assert len(list((salida / "figuras").glob("*.png"))) == 15
    assert (salida / "csv" / "criterios.csv").exists()
    assert ctx["replicas"] <= 3
    assert 0 < ctx["corte"] < 1500
    assert "1.500 usuarios por corrida" in (salida / "reporte.txt") \
        .read_text(encoding="utf-8")


def test_opcion_rapido_usa_otra_carpeta(monkeypatch):
    """--rapido escribe en resultados_rapido/ y no toca resultados/."""
    llamadas = []
    monkeypatch.setattr(programa, "ejecutar",
                        lambda salida, ajustes: llamadas.append(
                            (salida, ajustes)))
    monkeypatch.setattr(sys, "argv", ["parqueadero", "--rapido"])
    programa.main()
    monkeypatch.setattr(sys, "argv", ["parqueadero"])
    programa.main()
    assert len(llamadas) == 2
    rapida, ajustes_rapidos = llamadas[0]
    completa, ajustes_completos = llamadas[1]
    assert rapida == "resultados_rapido"
    assert ajustes_rapidos.num_usuarios < ajustes_completos.num_usuarios
    assert completa == "resultados"
    assert ajustes_completos.num_usuarios == 20_000
