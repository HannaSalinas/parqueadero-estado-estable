"""Programa principal: python -m parqueadero.

Pasos:
  1. Corrida piloto con n0 = 10 réplicas de 20 000 usuarios en todas las
     configuraciones, guardando la espera de cada usuario.
  2. Corte del transitorio con el método del curso (bandas ± desviación
     estándar) sobre la serie promediada de D2-4-aleatoria, la configuración
     estable más congestionada. Se compara con el método literal, el de la
     guía y Welch.
  3. Réplicas necesarias para ER < 5 % en Wq después del corte, en todas
     las configuraciones estables (se toma la mayor).
  4. Corrida final con ese número de réplicas. El corte se recalcula con
     las réplicas finales y se aplica a todas las configuraciones estables.
     Si alguna configuración no llega a ER < 5 %, se recalcula n y se
     vuelve a correr.
  5. Análisis (P1 a P5, criterios, validación), CSV, figuras y reporte.
"""

import argparse
import platform
import time
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from parqueadero import analisis as an
from parqueadero import graficas as gr
from parqueadero import parametros as par
from parqueadero import excel, reporte
from parqueadero.experimento import correr, resumen

# Configuraciones de la tabla de cortes de la corrida piloto.
CODIGOS_PILOTO = (par.BASE.codigo, "D1-1-aleatoria", "D2-5-aleatoria",
                  an.CONFIG_CORTE.codigo)
# Configuraciones de las que se guarda la serie en la corrida final.
CODIGOS_SERIES = CODIGOS_PILOTO + (an.CONFIG_INESTABLE.codigo,)
MAX_ITERACIONES = 3


@dataclass(frozen=True)
class Ajustes:
    """Tamaño de la corrida.

    La corrida completa usa los valores de parametros.py. El modo rápido
    usa corridas cortas y pocas réplicas para probar que todo funciona en
    menos de un minuto; sus cifras no son las del estudio.
    """

    num_usuarios: int = par.N_USUARIOS
    n0: int = par.N_INICIAL
    max_replicas: int = 2000
    procesos: int = None
    dpi: int = gr.DPI


RAPIDO = Ajustes(num_usuarios=2000, n0=3, max_replicas=4, dpi=100)


def _argumentos():
    """Opciones de la línea de comandos."""
    lector = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    lector.add_argument("--salida", default=None,
                        help="carpeta de resultados (por defecto resultados/"
                        " o resultados_rapido/ con --rapido)")
    lector.add_argument("--rapido", action="store_true",
                        help="corrida corta de prueba (menos de un minuto)")
    lector.add_argument("--procesos", type=int, default=None,
                        help="procesos en paralelo (por defecto, todos)")
    lector.add_argument("--max-replicas", type=int, default=2000,
                        help="tope de réplicas")
    return lector.parse_args()


def _cortes(corte):
    """Corte de cada configuración: ninguno en las inestables."""
    valores = {"*": corte}
    valores.update({c.codigo: 0 for c in par.CONFIGURACIONES
                    if not an.es_estable(c)})
    return {"sin_corte": 0, "con_corte": valores}


def piloto(ajustes):
    """Pasos 1 a 3: corrida piloto, corte y réplicas necesarias."""
    datos = correr(ajustes.n0, par.CONFIGURACIONES,
                   series=tuple(c.codigo for c in par.CONFIGURACIONES),
                   num_usuarios=ajustes.num_usuarios,
                   procesos=ajustes.procesos)
    corte = an.corte_oficial(datos["series"]).corte
    estables = [c.codigo for c in an.configs_estables()]
    tabla_rep = an.tabla_replicas(an.wq_con_corte(datos["series"], estables,
                                                  corte))
    return {
        "series": {k: datos["series"][k] for k in CODIGOS_SERIES},
        "cortes": an.tabla_cortes(datos["series"], CODIGOS_PILOTO),
        "cortes_todas": an.tabla_cortes(datos["series"], estables),
        "corte": corte,
        "replicas": tabla_rep,
    }


def corrida_final(num_replicas, ajustes):
    """Paso 4: corrida final, con recálculo de n si hace falta."""
    historial = []
    for _ in range(MAX_ITERACIONES):
        usadas = num_replicas
        series = correr(usadas, [_config(c) for c in CODIGOS_SERIES],
                        series=CODIGOS_SERIES,
                        num_usuarios=ajustes.num_usuarios,
                        procesos=ajustes.procesos)["series"]
        corte = an.corte_oficial(series).corte
        datos = correr(usadas, par.CONFIGURACIONES, _cortes(corte),
                       num_usuarios=ajustes.num_usuarios,
                       procesos=ajustes.procesos)
        tabla = resumen(datos["global"])
        con_corte = tabla[(tabla["corte"] == "con_corte")
                          & tabla["configuracion"].isin(
                              [c.codigo for c in an.configs_estables()])]
        valores = {f.configuracion: datos["global"][
            (datos["global"]["configuracion"] == f.configuracion)
            & (datos["global"]["corte"] == "con_corte")]["wq"].to_numpy()
            for f in con_corte.itertuples()}
        verificacion = an.tabla_replicas(valores)
        historial.append({"replicas": usadas, "corte": corte,
                          "er_max": float(con_corte["wq_er"].max()),
                          "config_er_max": con_corte.loc[
                              con_corte["wq_er"].idxmax(), "configuracion"],
                          "n_requerido": int(
                              verificacion["n_requerido"].max())})
        nuevo = min(int(verificacion["n_requerido"].max()),
                    ajustes.max_replicas)
        if con_corte["wq_er"].max() < par.ER_OBJETIVO or nuevo <= usadas:
            break
        num_replicas = nuevo
    return {"datos": datos, "series": series, "corte": corte,
            "resumen": tabla, "verificacion_replicas": verificacion,
            "historial": pd.DataFrame(historial),
            "replicas": usadas}


def _config(codigo):
    """Configuracion a partir de su código, por ejemplo D1-3-aleatoria."""
    demanda, cajeros, asignacion = codigo.split("-")
    return par.Configuracion(demanda, int(cajeros), asignacion)


def analizar(final, pil, ajustes=Ajustes()):
    """Paso 5: análisis de los resultados."""
    datos, series, corte = final["datos"], final["series"], final["corte"]
    tabla = final["resumen"]
    con_corte = tabla[tabla["corte"] == "con_corte"]
    crit = an.tabla_criterios(con_corte)
    recom = an.recomendaciones(crit)
    welch = an.ee.metodo_welch(series[an.CONFIG_CORTE.codigo][0])
    guia = int(an.cortes_guia_mediana(series[an.CONFIG_CORTE.codigo][0]))
    cortes_comp = {"Curso (± s)": corte, "Welch sostenida": welch.corte,
                   "Welch primera entrada": welch.corte_primera,
                   "Guía (mediana)": guia}
    tipos_codigos = [f"D1-3-{a}" for a in par.ASIGNACIONES]
    for demanda in ("D1", "D2"):
        if recom.get(demanda) and recom[demanda].codigo not in tipos_codigos:
            tipos_codigos.append(recom[demanda].codigo)
    tipos_codigos += [c for c in ("D2-5-aleatoria", "D2-5-unica")
                      if c not in tipos_codigos]
    estables_aleatorias = [c for c in an.configs_estables()
                           if c.asignacion == par.ALEATORIA]
    return {
        "corte": corte,
        "replicas": final["replicas"],
        "piloto": pil,
        "historial": final["historial"],
        "verificacion_replicas": final["verificacion_replicas"],
        "cortes_final": an.tabla_cortes(series, CODIGOS_PILOTO),
        "compatibilidad": {
            codigo: an.compatibilidad(series[codigo][0], cortes_comp)
            for codigo in (an.CONFIG_CORTE.codigo, par.BASE.codigo)},
        "antes_despues": an.antes_despues(
            datos["global"], [c.codigo for c in an.configs_estables()]),
        "inestable": an.crecimiento_inestable(
            series[an.CONFIG_INESTABLE.codigo][0]),
        "convergencia": {codigo: an.convergencia(datos["global"], codigo)
                         for codigo in (par.BASE.codigo,
                                        an.CONFIG_CORTE.codigo)},
        "resumen": tabla,
        "criterios": crit,
        "recomendaciones": recom,
        "p1": an.p1_cajeros(datos["cajero"]),
        "p2": an.p2_tipos(datos["tipo"]),
        "espera_tipo": an.espera_por_tipo(datos["tipo"], tipos_codigos),
        "teoria": an.teoria_vs_simulacion(datos["global"]),
        "calibracion": an.calibracion(final["replicas"],
                                      num_usuarios=ajustes.num_usuarios),
        "lindley": an.validar_lindley(
            ajustes.n0, estables_aleatorias + [an.CONFIG_INESTABLE],
            num_usuarios=ajustes.num_usuarios),
        "sensibilidad": an.sensibilidad(ajustes.n0, corte,
                                        num_usuarios=ajustes.num_usuarios),
        "num_usuarios": ajustes.num_usuarios,
        "n0": ajustes.n0,
        "dpi": ajustes.dpi,
        "datos": datos,
        "series": series,
        "versiones": _versiones(),
    }


def _versiones():
    """Versiones de Python y de las librerías."""
    paquetes = ("numpy", "pandas", "scipy", "matplotlib", "openpyxl",
                "pytest", "pylint")
    return {"python": platform.python_version(),
            **{p: version(p) for p in paquetes}}


def guardar(ctx, carpeta):
    """CSV, figuras y reporte."""
    carpeta = Path(carpeta)
    csv = carpeta / "csv"
    figuras = carpeta / "figuras"
    csv.mkdir(parents=True, exist_ok=True)
    figuras.mkdir(parents=True, exist_ok=True)
    tablas = {
        "piloto_cortes": ctx["piloto"]["cortes"],
        "piloto_cortes_todas": ctx["piloto"]["cortes_todas"],
        "piloto_replicas": ctx["piloto"]["replicas"],
        "replicas_iteraciones": ctx["historial"],
        "replicas_verificacion": ctx["verificacion_replicas"],
        "cortes_final": ctx["cortes_final"],
        "antes_despues": ctx["antes_despues"],
        "d2_3_inestable": ctx["inestable"],
        "resumen_configuraciones": ctx["resumen"],
        "criterios": ctx["criterios"],
        "p1_cajeros": ctx["p1"][0],
        "p2_tipos": ctx["p2"][0],
        "espera_por_tipo": ctx["espera_tipo"],
        "teoria_vs_simulacion": ctx["teoria"],
        "calibracion": ctx["calibracion"],
        "validacion_lindley": ctx["lindley"],
        "sensibilidad": ctx["sensibilidad"],
        "estabilidad": an.tabla_estabilidad(),
        "estabilidad_por_tipo": an.tabla_estabilidad_por_tipo(),
        "metricas_por_replica": ctx["datos"]["global"],
        "tipos_por_replica": ctx["datos"]["tipo"],
        "cajeros_por_replica": ctx["datos"]["cajero"],
    }
    for codigo, tabla in ctx["compatibilidad"].items():
        tablas[f"compatibilidad_{codigo}"] = tabla
    for codigo, tabla in ctx["convergencia"].items():
        tablas[f"convergencia_{codigo}"] = tabla
    for nombre, tabla in tablas.items():
        tabla.to_csv(csv / f"{nombre}.csv", index=False)

    series, corte = ctx["series"], ctx["corte"]
    gr.DPI = ctx.get("dpi", gr.DPI)
    gr.estado_estable_metodos(series, an.CONFIG_CORTE.codigo, figuras,
                              "fig01_estado_estable_D2-4-aleatoria")
    gr.estado_estable_metodos(series, par.BASE.codigo, figuras,
                              "fig02_estado_estable_D1-3-aleatoria")
    gr.comparacion_bandas(ctx["piloto"]["series"], CODIGOS_PILOTO, figuras,
                          "fig03_bandas_literal_vs_ajuste")
    gr.antes_despues(series, (par.BASE.codigo, an.CONFIG_CORTE.codigo),
                     corte, ctx["antes_despues"], figuras,
                     "fig04_antes_despues_transitorio")
    gr.inestable(series, an.CONFIG_INESTABLE.codigo, figuras,
                 "fig05_D2-3_sin_estado_estable")
    gr.convergencia(ctx["convergencia"], figuras,
                    "fig06_convergencia_replicas",
                    ctx.get("n0", par.N_INICIAL))
    gr.p1_cajeros(ctx["p1"][0], figuras, "fig07_p1_cajeros")
    gr.p2_tipos(ctx["p2"][0], figuras, "fig08_p2_tipos")
    gr.criterios(ctx["criterios"], "D1", figuras, "fig09_criterios_D1")
    gr.criterios(ctx["criterios"], "D2", figuras, "fig10_criterios_D2")
    gr.espera_por_tipo(ctx["espera_tipo"], figuras, "fig11_espera_por_tipo")
    gr.teoria_vs_simulacion(ctx["teoria"], figuras,
                            "fig12_teoria_vs_simulacion")
    gr.proceso_vcv(figuras, "fig13_proceso_vcv")
    gr.sensibilidad(ctx["sensibilidad"], figuras, "fig14_sensibilidad")
    gr.calibracion(ctx["calibracion"], figuras, "fig15_calibracion")
    (carpeta / "reporte.txt").write_text(reporte.texto(ctx),
                                         encoding="utf-8")
    excel.exportar(ctx, carpeta / excel.NOMBRE_ARCHIVO)


def ejecutar(salida, ajustes=Ajustes()):
    """Corre todo el estudio con unos ajustes y guarda los resultados."""
    inicio = time.time()
    print("1-3. Corrida piloto, corte y réplicas necesarias...")
    pil = piloto(ajustes)
    num = max(ajustes.n0, int(pil["replicas"]["n_requerido"].max()))
    num = min(num, ajustes.max_replicas)
    print(f"     corte piloto = {pil['corte']}, réplicas = {num}")
    print("4. Corrida final...")
    final = corrida_final(num, ajustes)
    print(f"     réplicas = {final['replicas']}, corte = {final['corte']}")
    print("5. Análisis, figuras y reporte...")
    ctx = analizar(final, pil, ajustes)
    ctx["segundos"] = time.time() - inicio
    guardar(ctx, salida)
    print(f"Listo en {(time.time() - inicio) / 60:.1f} min. Resultados en "
          f"{salida}/")
    return ctx


def main():
    """Lee las opciones y corre el estudio (completo o rápido)."""
    args = _argumentos()
    if args.rapido:
        ajustes = Ajustes(RAPIDO.num_usuarios, RAPIDO.n0,
                          RAPIDO.max_replicas, args.procesos, RAPIDO.dpi)
        salida = args.salida or "resultados_rapido"
    else:
        ajustes = Ajustes(max_replicas=args.max_replicas,
                          procesos=args.procesos)
        salida = args.salida or "resultados"
    return ejecutar(salida, ajustes)


if __name__ == "__main__":
    main()
