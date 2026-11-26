"""Exportación de resultados a Contreras_Hanna_problemaParqueadero.xlsx."""

import math

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from parqueadero import analisis as an
from parqueadero import parametros as par
from parqueadero import teoria

NOMBRE_ARCHIVO = "Contreras_Hanna_problemaParqueadero.xlsx"

_ENCABEZADO = Font(bold=True, color="FFFFFF")
_RELLENO = PatternFill("solid", fgColor="1F4E79")
_TITULO = Font(bold=True, size=12, color="1F4E79")
_NOTA = Font(italic=True, color="52514E")

# Nombres en español de las columnas que se exportan.
COLUMNAS = {
    "replica": "Réplica", "configuracion": "Configuración",
    "demanda": "Demanda", "cajeros": "Cajeros", "asignacion": "Asignación",
    "corte": "Corte", "usuarios_eliminados": "Usuarios eliminados",
    "n": "n", "duracion": "Duración de la ventana (min)",
    "lambda": "λ observada (usuarios/min)", "wq": "Wq (min)",
    "w": "W (min)", "servicio": "Servicio medio (min)",
    "p_espera": "P(espera > 5 min)", "p_esperar": "P(esperar)",
    "lq": "Lq total", "lq_fila": "Lq por fila", "l": "L", "rho": "ρ",
    "tipo": "Tipo", "proporcion": "Proporción", "cajero": "Cajero",
}


def _limpiar(valor):
    """Convierte tipos de NumPy a nativos y NaN o infinito a vacío."""
    if hasattr(valor, "item"):
        valor = valor.item()
    if isinstance(valor, float) and (math.isnan(valor) or math.isinf(valor)):
        return None
    return valor


def _titulo(hoja, fila, texto):
    """Título de sección; devuelve la fila siguiente."""
    hoja.cell(row=fila, column=1, value=texto).font = _TITULO
    return fila + 1


def _nota(hoja, fila, texto):
    """Nota en cursiva; devuelve la fila siguiente."""
    hoja.cell(row=fila, column=1, value=texto).font = _NOTA
    return fila + 1


def _tabla(hoja, fila, columnas, registros, formato="0.0000"):
    """Escribe una tabla y devuelve la fila siguiente (con un renglón libre)."""
    registros = list(registros)
    for col, titulo in enumerate(columnas, start=1):
        celda = hoja.cell(row=fila, column=col, value=titulo)
        celda.font = _ENCABEZADO
        celda.fill = _RELLENO
        celda.alignment = Alignment(horizontal="center", vertical="center",
                                    wrap_text=True)
    for desplazamiento, registro in enumerate(registros, start=1):
        for col, valor in enumerate(registro, start=1):
            celda = hoja.cell(row=fila + desplazamiento, column=col,
                              value=_limpiar(valor))
            if isinstance(celda.value, float):
                celda.number_format = formato
    return fila + len(registros) + 2


def _tabla_df(hoja, fila, datos, columnas=None, formato="0.0000"):
    """Escribe un DataFrame con los nombres de COLUMNAS."""
    datos = datos if columnas is None else datos[list(columnas)]
    titulos = [COLUMNAS.get(c, c) for c in datos.columns]
    return _tabla(hoja, fila, titulos, datos.itertuples(index=False),
                  formato)


def _ajustar(hoja, minimo=8, maximo=40):
    """Ajusta el ancho de las columnas al contenido."""
    anchos = {}
    for fila in hoja.iter_rows():
        for celda in fila:
            if celda.value is None:
                continue
            largo = 10 if isinstance(celda.value, float) \
                else len(str(celda.value))
            anchos[celda.column] = max(anchos.get(celda.column, 0), largo)
    for col, ancho in anchos.items():
        hoja.column_dimensions[get_column_letter(col)].width = max(
            minimo, min(maximo, ancho + 2))


def _hoja_parametros(libro, ctx):
    """Datos del enunciado, demandas, cargas y experimento."""
    hoja = libro.active
    hoja.title = "Parámetros"
    fila = _titulo(hoja, 1, "Tipos de usuario (minutos, exponenciales)")
    fila = _tabla(hoja, fila, ["Tipo", "Media de servicio", "Media de llegada",
                               "Proporción"],
                  [[par.NOMBRES_TIPO[t], par.MEDIA_SERVICIO[i],
                    par.MEDIA_LLEGADA[i], par.PROPORCION[i]]
                   for i, t in enumerate(par.TIPOS)], "0.000")
    fila = _nota(hoja, fila - 1, "El 55 % de lentos y muy lentos se reparte "
                 "27,5 % y 27,5 %, como en la guía.") + 1
    media, segundo, cv2_s = par.momentos_mezcla()
    fila = _titulo(hoja, fila, "Demandas")
    registros = []
    for codigo, dem in par.DEMANDAS.items():
        lam = par.tasa_llegadas(dem)
        registros.append([codigo, dem.nombre, 1 / lam, lam,
                          teoria.carga_total(dem)])
    fila = _tabla(hoja, fila, ["Código", "Nombre", "E[A] (min)",
                               "λ (usuarios/min)", "Carga λ·E[S]"],
                  registros)
    fila = _tabla(hoja, fila, ["E[S] (min)", "E[S²]", "CV² servicio",
                               "CV² llegadas D1"],
                  [[media, segundo, cv2_s, teoria.cv2_llegadas_d1()]])
    descartada = teoria.lectura_por_tipo()
    fila = _titulo(hoja, fila, "Lectura descartada: un proceso de Poisson "
                   "por tipo")
    fila = _tabla(hoja, fila, ["λ total", "Prop. rápido", "Prop. normal",
                               "Prop. lento", "Prop. muy lento", "Carga",
                               "ρ con 3 cajeros"],
                  [[descartada["tasa"], *descartada["proporciones"],
                    descartada["carga"], descartada["rho_3"]]])
    fila = _titulo(hoja, fila, "Utilización teórica por cajero")
    fila = _tabla(hoja, fila, ["Demanda", "Cajeros", "ρ", "Estable"],
                  [[dem, c, teoria.carga_total(par.DEMANDAS[dem]) / c,
                    "sí" if teoria.carga_total(par.DEMANDAS[dem]) / c < 1
                    else "no"]
                   for dem, cajeros in par.CAJEROS_POR_DEMANDA.items()
                   for c in cajeros])
    fila = _titulo(hoja, fila, "Experimento")
    _tabla(hoja, fila, ["Parámetro", "Valor"], [
        ["Semilla", par.SEMILLA],
        ["Usuarios por corrida", ctx.get("num_usuarios", par.N_USUARIOS)],
        ["Réplicas iniciales n0", ctx.get("n0", par.N_INICIAL)],
        ["Réplicas finales", ctx["replicas"]],
        ["Corte del transitorio (usuarios)", ctx["corte"]],
        ["Error relativo objetivo", par.ER_OBJETIVO],
        ["Confianza", par.CONFIANZA],
        ["Ventana de la guía", par.VENTANA_GUIA],
        ["Ventana de Welch", par.VENTANA_WELCH],
        ["Tolerancia de Welch", par.TOLERANCIA_WELCH],
        ["Usuarios seguidos en la banda (Welch)", par.SOSTENER_WELCH],
        *[[f"Versión de {k}", v] for k, v in ctx["versiones"].items()],
    ])
    _ajustar(hoja)


def _hoja_replicas_datos(libro, ctx):
    """Métricas de cada réplica y configuración."""
    hoja = libro.create_sheet("Datos por réplica")
    fila = _nota(hoja, 1, "Una fila por réplica, configuración y corte "
                 "(sin_corte: todos los usuarios; con_corte: sin el "
                 "transitorio). En D2-3 no hay estado estable.")
    columnas = ["replica", "configuracion", "corte", "usuarios_eliminados",
                "n", "wq", "w", "lq", "lq_fila", "l", "rho", "p_espera",
                "servicio", "lambda"]
    _tabla_df(hoja, fila + 1, ctx["datos"]["global"], columnas)
    _ajustar(hoja)
    hoja.freeze_panes = "C3"


def _hoja_resumen(libro, ctx):
    """Media e IC por configuración, con y sin corte."""
    hoja = libro.create_sheet("Resumen por configuración")
    tabla = ctx["resumen"]
    fila = 1
    for etiqueta, titulo in (("con_corte", "Sin el transitorio (con corte)"),
                             ("sin_corte", "Con el transitorio (todos los "
                                           "usuarios)")):
        fila = _titulo(hoja, fila, titulo)
        parte = tabla[tabla["corte"] == etiqueta]
        registros = []
        for f in parte.to_dict("records"):
            estable = an.es_estable(par.Configuracion(
                f["demanda"], int(f["cajeros"]), f["asignacion"]))
            registro = [f["configuracion"], f["n"],
                        "sí" if estable else "no (inestable)"]
            for m in ("wq", "w", "lq", "lq_fila", "rho", "p_espera"):
                registro += [f[m], f[f"{m}_li"], f[f"{m}_ls"]]
            registro.append(f["wq_er"])
            registros.append(registro)
        encabezados = ["Configuración", "Réplicas", "Estable"]
        for m in ("wq", "w", "lq", "lq_fila", "rho", "p_espera"):
            nombre = COLUMNAS[m]
            encabezados += [nombre, f"{nombre} IC inf.", f"{nombre} IC sup."]
        encabezados.append("ER de Wq")
        fila = _tabla(hoja, fila, encabezados, registros)
    _ajustar(hoja)


def _hoja_estado_estable(libro, ctx):
    """Cortes, compatibilidad, antes y después e inestabilidad."""
    hoja = libro.create_sheet("Estado estable")
    fila = _nota(hoja, 1, "Corte oficial: método del curso con bandas media "
                 "± desviación estándar de las medias acumuladas, sobre la "
                 f"serie promediada de {an.CONFIG_CORTE.codigo}: "
                 f"{ctx['corte']} usuarios.") + 1
    nombres = ["Configuración", "Réplicas", "Wq medio", "Ancho ± varianza",
               "Corte literal", "Ancho ± s", "Corte ajustado",
               "Literal por réplica (mediana)", "Literal por réplica (máx.)",
               "Ajustado por réplica (mediana)", "Guía (mediana)",
               "Guía (mín.)", "Guía (máx.)", "Guía sobre el promedio",
               "Welch primera entrada", "Welch sostenida"]
    for clave, titulo in ((ctx["piloto"]["cortes"], "Cortes en la corrida "
                           "piloto (n0 = 10)"),
                          (ctx["cortes_final"], "Cortes con las réplicas "
                           "finales")):
        fila = _titulo(hoja, fila, titulo)
        fila = _tabla(hoja, fila, nombres, clave.itertuples(index=False))
    for codigo, tabla in ctx["compatibilidad"].items():
        fila = _titulo(hoja, fila, f"Compatibilidad de las medias de Wq "
                       f"({codigo})")
        fila = _tabla(hoja, fila, ["Corte", "Usuarios eliminados", "Wq",
                                   "IC inf.", "IC sup.", "Diferencia",
                                   "Dif. IC inf.", "Dif. IC sup.", "Valor p",
                                   "Compatible"],
                      [[*r[:-1], "sí" if r[-1] else "no"]
                       for r in tabla.itertuples(index=False)])
    fila = _titulo(hoja, fila, "Antes y después de eliminar el transitorio")
    fila = _tabla_df(hoja, fila, ctx["antes_despues"])
    fila = _titulo(hoja, fila, f"{an.CONFIG_INESTABLE.codigo}: Wq por tramos "
                   "(sin estado estable)")
    _tabla(hoja, fila, ["Desde usuario", "Hasta usuario", "Wq (min)"],
           ctx["inestable"].itertuples(index=False), "0.0")
    _ajustar(hoja)


def _hoja_replicas(libro, ctx):
    """Cálculo del número de réplicas."""
    hoja = libro.create_sheet("Réplicas")
    fila = _nota(hoja, 1, "n = n0·(ER0/ER*)² y método t iterativo; ER* = 5 % "
                 "en Wq después del corte, IC del 95 %.") + 1
    fila = _titulo(hoja, fila, "Corrida piloto (n0 = 10)")
    fila = _tabla(hoja, fila, ["Configuración", "n0", "Wq medio", "S", "t",
                               "Margen de error", "ER0", "n fórmula",
                               "n t iterativo", "n requerido"],
                  ctx["piloto"]["replicas"].itertuples(index=False))
    fila = _titulo(hoja, fila, "Iteraciones de la corrida final")
    fila = _tabla(hoja, fila, ["Réplicas", "Corte", "ER máximo",
                               "Configuración con ER máximo",
                               "n requerido con la S final"],
                  ctx["historial"].itertuples(index=False))
    fila = _titulo(hoja, fila, "Verificación con las réplicas finales")
    _tabla(hoja, fila, ["Configuración", "n", "Wq medio", "S", "t",
                        "Margen de error", "ER", "n fórmula",
                        "n t iterativo", "n requerido"],
           ctx["verificacion_replicas"].itertuples(index=False))
    _ajustar(hoja)


def _hoja_p1_p2(libro, ctx):
    """P1 por cajero y P2 por tipo."""
    hoja = libro.create_sheet("P1 y P2")
    tabla, anova = ctx["p1"]
    fila = _titulo(hoja, 1, f"P1. Tiempos por cajero ({par.BASE.codigo})")
    columnas = ["cajero", "usuarios"]
    for m in ("servicio", "wq", "w", "rho"):
        columnas += [m, f"{m}_de", f"{m}_min", f"{m}_max", f"{m}_li",
                     f"{m}_ls"]
    fila = _tabla(hoja, fila, columnas,
                  tabla[columnas].itertuples(index=False))
    fila = _tabla(hoja, fila, ["F (servicio)", "p (servicio)", "F (W)",
                               "p (W)"],
                  [[anova["f_servicio"], anova["p_servicio"], anova["f_w"],
                    anova["p_w"]]])
    tabla, prueba = ctx["p2"]
    fila = _titulo(hoja, fila, "P2. Usuarios de cada tipo en la totalidad "
                   "de cajeros (por réplica)")
    fila = _tabla(hoja, fila, list(tabla.columns),
                  tabla.itertuples(index=False))
    _tabla(hoja, fila, ["χ²", "Valor p", "Usuarios"],
           [[prueba["chi2"], prueba["valor_p"], prueba["usuarios"]]])
    _ajustar(hoja)


def _hoja_criterios(libro, ctx):
    """Criterios de decisión y recomendación."""
    hoja = libro.create_sheet("Criterios")
    fila = _nota(hoja, 1, "Regla: la configuración con menos cajeros que "
                 "cumpla Wq, W, Lq por fila y P(espera > 5) en nivel "
                 "aceptable y no tenga ningún criterio crítico.") + 1
    registros = []
    for f in ctx["criterios"].to_dict("records"):
        if not f["estable"]:
            registros.append([f["configuracion"], "inestable (ρ > 1)",
                              *[None] * 11, 0, 0, "no"])
            continue
        registros.append([
            f["configuracion"], "estable",
            f["wq"], f["nivel_wq"], f["w"], f["nivel_w"], f["lq_fila"],
            f["nivel_lq_fila"], f["lq"], f["p_espera"], f["nivel_p_espera"],
            f["rho"], f["nivel_rho"], f["cumple_total"],
            f["cumple_servicio"], "sí" if f["cumple_regla"] else "no"])
    fila = _tabla(hoja, fila, ["Configuración", "Estado", "Wq (min)",
                               "Nivel Wq", "W (min)", "Nivel W",
                               "Lq por fila", "Nivel Lq", "Lq total",
                               "P(espera > 5)", "Nivel P", "ρ", "Nivel ρ",
                               "Cumple (de 5)", "Servicio (de 4)",
                               "Cumple la regla"], registros, "0.000")
    fila = _titulo(hoja, fila, "Configuración que elige la regla")
    _tabla(hoja, fila, ["Demanda", "Configuración"],
           [[par.DEMANDAS[d].nombre, c.codigo if c else "ninguna"]
            for d, c in ctx["recomendaciones"].items()])
    _ajustar(hoja)


def _hoja_validacion(libro, ctx):
    """Verificación, calibración, validación y sensibilidad."""
    hoja = libro.create_sheet("Validación")
    fila = _titulo(hoja, 1, "Verificación: eventos discretos frente a "
                   "Lindley vectorizado")
    fila = _tabla(hoja, fila, ["Configuración", "Réplicas", "Mismos cajeros",
                               "Diferencia máxima (min)", "Eventos (s)",
                               "Lindley (s)", "Aceleración"],
                  [[*r[:2], "sí" if r[2] else "no", *r[3:]]
                   for r in ctx["lindley"].itertuples(index=False)],
                  "0.000")
    fila = _titulo(hoja, fila, "Calibración: entradas simuladas frente a "
                   "la tabla")
    calibracion = ctx["calibracion"].copy()
    if "p_chi2" not in calibracion:
        calibracion["p_chi2"] = np.nan
    fila = _tabla(hoja, fila, ["Parámetro", "Esperado", "Simulado", "n",
                               "Error relativo", "p (t)", "p (KS)",
                               "p (χ²)"],
                  calibracion[["parametro", "esperado", "simulado", "n",
                               "error_relativo", "p_t", "p_ks", "p_chi2"]]
                  .itertuples(index=False))
    fila = _titulo(hoja, fila, "Validación: teoría frente a simulación")
    fila = _tabla(hoja, fila, ["Configuración", "Modelo", "Métrica",
                               "Teórico", "Simulado", "IC inf.", "IC sup.",
                               "Error relativo", "Valor p", "Dentro del IC"],
                  [[*r[:-1], "sí" if r[-1] else "no"]
                   for r in ctx["teoria"].itertuples(index=False)])
    fila = _titulo(hoja, fila, "Análisis de sensibilidad (Wq con corte)")
    _tabla(hoja, fila, ["Demanda", "Cajeros", "Caso", "ρ", "Wq (min)",
                        "IC inf.", "IC sup.", "Wq P-K", "Wq Kingman",
                        "Cambio frente a la base"],
           ctx["sensibilidad"].itertuples(index=False))
    _ajustar(hoja)


def exportar(ctx, ruta):
    """Crea el libro de Excel con todas las hojas."""
    libro = Workbook()
    _hoja_parametros(libro, ctx)
    _hoja_replicas_datos(libro, ctx)
    _hoja_resumen(libro, ctx)
    _hoja_estado_estable(libro, ctx)
    _hoja_replicas(libro, ctx)
    _hoja_p1_p2(libro, ctx)
    _hoja_criterios(libro, ctx)
    _hoja_validacion(libro, ctx)
    libro.save(ruta)
    return ruta
