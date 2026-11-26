"""Figuras de resultados con Matplotlib (300 dpi, rótulos en español).

En todas las figuras de estado estable el eje horizontal es el índice del
usuario en orden de llegada, no el tiempo en minutos.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
# pylint: disable=wrong-import-position
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402

from parqueadero import estado_estable as ee  # noqa: E402
from parqueadero import parametros as par  # noqa: E402

AZUL, NARANJA, AGUA, VIOLETA = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
ROJO, VERDE, GRIS, TINTA = "#e34948", "#008300", "#8a8986", "#0b0b0b"
COLOR_ASIGNACION = {par.ALEATORIA: AZUL, par.CORTA: NARANJA, par.UNICA: AGUA}
COLOR_TIPO = dict(zip(par.TIPOS, (AZUL, NARANJA, AGUA, VIOLETA)))
DPI = 300

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "legend.fontsize": 8, "legend.frameon": False,
    "lines.linewidth": 1.6, "figure.dpi": 100,
})


def num(valor, decimales=2):
    """Número con coma decimal y punto de miles (español de Colombia)."""
    texto = f"{valor:,.{decimales}f}"
    return texto.replace(",", "§").replace(".", ",").replace("§", ".")


def _coma(eje, x=False, y=True):
    """Formatea con coma decimal los ejes numéricos.

    Solo se toca el eje x si se pide, para no borrar los rótulos de las
    categorías en las gráficas de barras.
    """
    def formato(valor, _):
        return num(valor, 0 if float(valor).is_integer() else 2)
    if y:
        eje.yaxis.set_major_formatter(FuncFormatter(formato))
    if x:
        eje.xaxis.set_major_locator(MaxNLocator(5))
        eje.xaxis.set_major_formatter(FuncFormatter(formato))


def _guardar(figura, carpeta, nombre):
    """Guarda la figura a 300 dpi y la cierra."""
    ruta = Path(carpeta) / f"{nombre}.png"
    figura.savefig(ruta, dpi=DPI, bbox_inches="tight")
    plt.close(figura)
    return ruta


def _corte_vertical(eje, corte, etiqueta, color=TINTA, estilo=":"):
    """Línea vertical del punto de corte."""
    eje.axvline(corte, color=color, linestyle=estilo, linewidth=1.3,
                label=etiqueta)


# ---------------------------------------------------------------------------
# Estado estable
# ---------------------------------------------------------------------------
def _panel_curso(eje, promedio, titulo):
    """Media acumulada, media general y bandas (método del curso)."""
    res = ee.metodo_curso(promedio)
    usuarios = np.arange(1, len(promedio) + 1)
    eje.plot(usuarios, res.acumulada, color=AZUL, label="Media acumulada")
    eje.axhline(res.media, color=ROJO, linestyle="--",
                label=f"Media general = {num(res.media)}")
    eje.axhline(res.banda_superior, color=VERDE, linestyle="--",
                linewidth=1.1, label=f"Media ± s ({num(res.ancho, 3)})")
    eje.axhline(res.banda_inferior, color=VERDE, linestyle="--",
                linewidth=1.1)
    _corte_vertical(eje, res.corte, f"Corte = usuario {num(res.corte, 0)}")
    eje.set_title(titulo)
    eje.set_ylabel("Wq promedio (min)")
    eje.legend(loc="lower right")
    _coma(eje, x=True)
    return res


def estado_estable_metodos(series, codigo, carpeta, nombre):
    """Los tres métodos de estado estable para una configuración."""
    esperas = series[codigo][0].astype(float)
    promedio = esperas.mean(axis=0)
    figura, ejes = plt.subplots(3, 1, figsize=(8, 9.5))
    _panel_curso(ejes[0], promedio,
                 f"(a) Método del curso: media acumulada con bandas "
                 f"(promedio de {len(esperas)} réplicas)")
    # (b) Método de la guía en la réplica 1 y sus cortes en todas.
    guia = ee.metodo_guia(esperas[0])
    cortes = [ee.metodo_guia(f).corte for f in esperas]
    ejes[1].plot(np.arange(1, len(guia.promedios) + 1), guia.promedios,
                 color=GRIS, linewidth=0.6,
                 label="Media móvil de 50 usuarios (réplica 1)")
    _corte_vertical(ejes[1], guia.corte,
                    f"Corte de la guía en la réplica 1 = {num(guia.corte, 0)}",
                    ROJO, "--")
    ejes[1].set_title(
        f"(b) Método de la guía: argmin de la varianza móvil + 50. Cortes en "
        f"las réplicas: mediana {num(np.median(cortes), 0)}, mínimo "
        f"{num(min(cortes), 0)}, máximo {num(max(cortes), 0)}")
    ejes[1].set_ylabel("Wq (min)")
    ejes[1].legend(loc="upper right")
    _coma(ejes[1], x=True)
    # (c) Welch.
    welch = ee.metodo_welch(esperas)
    ejes[2].plot(np.arange(1, len(promedio) + 1), promedio, color=GRIS,
                 linewidth=0.4, alpha=0.6, label="Promedio entre réplicas")
    ejes[2].plot(np.arange(1, len(welch.movil) + 1), welch.movil, color=AZUL,
                 label=f"Media móvil de Welch (w = {par.VENTANA_WELCH})")
    for factor in (1 - welch.tolerancia, 1 + welch.tolerancia):
        ejes[2].axhline(welch.referencia * factor, color=VERDE,
                        linestyle="--", linewidth=1.1)
    ejes[2].plot([], [], color=VERDE, linestyle="--",
                 label="Media estable ± 5 %")
    _corte_vertical(ejes[2], welch.corte_primera,
                    f"Primera entrada = {num(welch.corte_primera, 0)}",
                    NARANJA, ":")
    _corte_vertical(ejes[2], welch.corte,
                    f"Entrada sostenida {par.SOSTENER_WELCH} usuarios = "
                    f"{num(welch.corte, 0)}", TINTA, "--")
    alto = np.nanmax(welch.movil) * 1.6
    ejes[2].set_ylim(0, alto)
    ejes[2].set_title("(c) Método de Welch (validación)")
    ejes[2].set_ylabel("Wq (min)")
    ejes[2].legend(loc="lower right")
    _coma(ejes[2], x=True)
    for eje in ejes:
        eje.set_xlabel("Usuario (índice de llegada)")
    figura.suptitle(f"Estado estable de Wq en {codigo}", y=1.0)
    figura.tight_layout()
    return _guardar(figura, carpeta, nombre)


def comparacion_bandas(series, codigos, carpeta, nombre):
    """Bandas con la varianza (literal) contra bandas con la desviación."""
    figura, ejes = plt.subplots(2, 2, figsize=(9, 6.5))
    for eje, codigo in zip(ejes.flat, codigos):
        promedio = series[codigo][0].astype(float).mean(axis=0)
        literal = ee.metodo_curso(promedio, ee.BANDA_VARIANZA)
        ajustado = ee.metodo_curso(promedio)
        usuarios = np.arange(1, len(promedio) + 1)
        eje.fill_between(usuarios, literal.banda_inferior,
                         literal.banda_superior, color=NARANJA, alpha=0.25,
                         linewidth=0,
                         label=f"Media ± varianza ({num(literal.ancho, 3)})")
        eje.axhline(ajustado.banda_superior, color=VERDE, linestyle="--",
                    linewidth=1.1,
                    label=f"Media ± s ({num(ajustado.ancho, 3)})")
        eje.axhline(ajustado.banda_inferior, color=VERDE, linestyle="--",
                    linewidth=1.1)
        eje.plot(usuarios, literal.acumulada, color=AZUL,
                 label="Media acumulada")
        eje.axhline(literal.media, color=ROJO, linestyle="--",
                    linewidth=1.1, label="Media general")
        _corte_vertical(eje, literal.corte,
                        f"Corte literal = {num(literal.corte, 0)}",
                        NARANJA, ":")
        _corte_vertical(eje, ajustado.corte,
                        f"Corte ajustado = {num(ajustado.corte, 0)}",
                        TINTA, "--")
        centro, rango = literal.media, max(3 * ajustado.ancho,
                                           0.3 * literal.media)
        eje.set_ylim(max(0, centro - rango), centro + rango)
        eje.set_title(codigo)
        eje.set_xlabel("Usuario (índice de llegada)")
        eje.set_ylabel("Wq promedio (min)")
        eje.legend(loc="lower right", fontsize=7)
        _coma(eje, x=True)
    figura.suptitle("Método del curso con bandas ± varianza (literal) y "
                    "± desviación estándar (ajuste), corrida piloto", y=1.0)
    figura.tight_layout()
    return _guardar(figura, carpeta, nombre)


def antes_despues(series, codigos, corte, tabla, carpeta, nombre):
    """Media acumulada con y sin los datos iniciales, y medias con IC."""
    figura, ejes = plt.subplots(len(codigos), 2, figsize=(10, 3.6 *
                                                          len(codigos)),
                                gridspec_kw={"width_ratios": [2.4, 1]})
    ejes = np.atleast_2d(ejes)
    for fila, codigo in enumerate(codigos):
        promedio = series[codigo][0].astype(float).mean(axis=0)
        usuarios = np.arange(1, len(promedio) + 1)
        eje = ejes[fila, 0]
        eje.plot(usuarios, ee.media_acumulada(promedio), color=GRIS,
                 label="Con el transitorio (todos los usuarios)")
        eje.plot(usuarios[corte:], ee.media_acumulada(promedio[corte:]),
                 color=AZUL, label="Sin el transitorio (desde el corte)")
        eje.axhline(promedio[corte:].mean(), color=ROJO, linestyle="--",
                    linewidth=1.1,
                    label=f"Media estable = {num(promedio[corte:].mean())}")
        eje.axvspan(0, corte, color=GRIS, alpha=0.12, linewidth=0,
                    label="Datos eliminados")
        _corte_vertical(eje, corte, f"Corte = usuario {num(corte, 0)}")
        eje.set_title(f"{codigo}: media acumulada de Wq")
        eje.set_xlabel("Usuario (índice de llegada)")
        eje.set_ylabel("Wq promedio (min)")
        eje.set_ylim(0, promedio[corte:].mean() * 1.35)
        eje.legend(loc="lower right")
        _coma(eje, x=True)
        eje = ejes[fila, 1]
        parte = tabla[tabla["configuracion"] == codigo].set_index("corte")
        etiquetas = ["Con transitorio", "Sin transitorio"]
        medias = [parte.loc["sin_corte", "wq"], parte.loc["con_corte", "wq"]]
        errores = [[m - parte.loc[k, "wq_li"] for m, k in
                    zip(medias, ("sin_corte", "con_corte"))],
                   [parte.loc[k, "wq_ls"] - m for m, k in
                    zip(medias, ("sin_corte", "con_corte"))]]
        eje.bar(etiquetas, medias, yerr=errores, color=[GRIS, AZUL],
                width=0.55, capsize=4, edgecolor="white", linewidth=2)
        for pos, media in enumerate(medias):
            eje.annotate(num(media), (pos, media), xytext=(14, 3),
                         textcoords="offset points", ha="left")
        eje.set_ylim(0, max(medias) * 1.25)
        eje.set_title("Wq medio e IC del 95 %")
        eje.set_ylabel("Wq (min)")
        _coma(eje)
    figura.tight_layout()
    return _guardar(figura, carpeta, nombre)


def inestable(series, codigo, carpeta, nombre):
    """Espera creciente en la configuración sin estado estable."""
    esperas = series[codigo][0].astype(float)
    promedio = esperas.mean(axis=0)
    usuarios = np.arange(1, len(promedio) + 1)
    figura, eje = plt.subplots(figsize=(8, 3.8))
    eje.plot(usuarios, promedio, color=ROJO,
             label=f"Wq promedio de {len(esperas)} réplicas")
    eje.plot(usuarios, ee.media_acumulada(promedio), color=AZUL,
             linestyle="--", label="Media acumulada")
    eje.set_title(f"{codigo}: ρ = {num(par.TASA_HORA_PICO * 3.6 / 3)} > 1, "
                  "la fila crece sin límite y no hay estado estable")
    eje.set_xlabel("Usuario (índice de llegada)")
    eje.set_ylabel("Wq (min)")
    eje.legend(loc="upper left")
    _coma(eje, x=True)
    figura.tight_layout()
    return _guardar(figura, carpeta, nombre)


def convergencia(tablas, carpeta, nombre, n0=par.N_INICIAL):
    """Media de Wq al agregar réplicas, con la banda del IC del 95 %."""
    figura, ejes = plt.subplots(1, len(tablas), figsize=(5 * len(tablas),
                                                         3.6))
    for eje, (codigo, tabla) in zip(np.atleast_1d(ejes), tablas.items()):
        eje.fill_between(tabla["replicas"], tabla["li"], tabla["ls"],
                         color=AZUL, alpha=0.18, linewidth=0,
                         label="IC del 95 %")
        eje.plot(tabla["replicas"], tabla["wq"], color=AZUL,
                 label="Media de Wq")
        eje.axvline(n0, color=GRIS, linestyle=":", label=f"n0 = {n0}")
        final = tabla.iloc[-1]
        eje.set_title(f"{codigo}: {num(final['wq'])} min, ER = "
                      f"{num(100 * final['er'], 1)} % con "
                      f"{int(final['replicas'])} réplicas")
        eje.set_xlabel("Número de réplicas")
        eje.set_ylabel("Wq (min)")
        eje.legend(loc="upper right")
        _coma(eje, x=True)
    figura.tight_layout()
    return _guardar(figura, carpeta, nombre)


# ---------------------------------------------------------------------------
# P1, P2 y P3
# ---------------------------------------------------------------------------
def _barras_ic(eje, posiciones, intervalo, colores, ancho=0.6, decimales=2):
    """Barras con IC y etiqueta del valor.

    Args:
        intervalo: tupla (medias, límite inferior, límite superior).
    """
    medias, li, ls = (np.asarray(x, dtype=float) for x in intervalo)
    eje.bar(posiciones, medias, ancho, yerr=[medias - li, ls - medias],
            color=colores, capsize=3, edgecolor="white", linewidth=1.5)
    for pos, media, sup in zip(posiciones, medias, ls):
        eje.annotate(num(media, decimales), (pos, sup), xytext=(0, 3),
                     textcoords="offset points", ha="center", fontsize=7)


def p1_cajeros(tabla, carpeta, nombre):
    """Tiempo de atención y tiempo en el sistema por cajero."""
    figura, ejes = plt.subplots(1, 3, figsize=(10, 3.4))
    pos = np.arange(len(tabla))
    for eje, metrica, titulo in zip(
            ejes, ("servicio", "wq", "w"),
            ("Tiempo de atención (servicio)", "Espera en fila (Wq)",
             "Tiempo en el sistema (W)")):
        _barras_ic(eje, pos, (tabla[metrica], tabla[f"{metrica}_li"],
                              tabla[f"{metrica}_ls"]), AZUL)
        eje.set_xticks(pos, [f"Cajero {c}" for c in tabla["cajero"]])
        eje.set_title(titulo)
        eje.set_ylabel("min")
        _coma(eje)
    figura.suptitle(f"P1. Tiempos por cajero en {par.BASE.codigo} "
                    "(media e IC del 95 % entre réplicas)", y=1.02)
    figura.tight_layout()
    return _guardar(figura, carpeta, nombre)


def p2_tipos(tabla, carpeta, nombre):
    """Usuarios por tipo: proporción, cantidad, L y tiempos."""
    figura, ejes = plt.subplots(1, 3, figsize=(11, 3.5))
    pos = np.arange(len(tabla))
    nombres = [par.NOMBRES_TIPO[t] for t in tabla["tipo"]]
    colores = [COLOR_TIPO[t] for t in tabla["tipo"]]
    eje = ejes[0]
    eje.bar(pos - 0.2, 100 * tabla["esperada"], 0.4, color=GRIS,
            label="Enunciado", edgecolor="white", linewidth=1.5)
    _barras_ic(eje, pos + 0.2, (100 * tabla["proporcion"],
                                100 * tabla["proporcion_li"],
                                100 * tabla["proporcion_ls"]),
               colores, 0.4, decimales=1)
    eje.set_title("Proporción de usuarios (%)")
    eje.legend(loc="upper left")
    _barras_ic(ejes[1], pos, (tabla["l"], tabla["l_li"], tabla["l_ls"]),
               colores, decimales=3)
    ejes[1].set_title("Usuarios promedio en el sistema (L por tipo)")
    for desp, metrica, rotulo in ((-0.2, "wq", "Wq"), (0.2, "w", "W")):
        ejes[2].bar(pos + desp, tabla[metrica], 0.4,
                    yerr=[tabla[metrica] - tabla[f"{metrica}_li"],
                          tabla[f"{metrica}_ls"] - tabla[metrica]],
                    color=colores, alpha=1.0 if metrica == "w" else 0.5,
                    capsize=3, edgecolor="white", linewidth=1.5,
                    label=rotulo)
    ejes[2].set_title("Wq (claro) y W (oscuro) por tipo (min)")
    for eje in ejes:
        eje.set_xticks(pos, nombres)
        _coma(eje)
    figura.suptitle(f"P2. Usuarios por tipo en la totalidad de cajeros "
                    f"({par.BASE.codigo})", y=1.02)
    figura.tight_layout()
    return _guardar(figura, carpeta, nombre)


def _panel_criterio(eje, bloque, cajeros, panel):
    """Un panel de la figura de criterios: barras por asignación y límites."""
    clave, titulo, aceptable, critico = panel
    tope = 1.1 if clave == "rho" else critico * 2.2
    decimales = 2 if clave in ("rho", "p_espera") else 1
    pos = np.arange(len(cajeros))
    for indice, cuantos in enumerate(cajeros):
        if not bloque[bloque["cajeros"] == cuantos]["estable"].all():
            eje.annotate("inestable\n(ρ > 1)", (indice, tope * 0.5),
                         ha="center", va="center", fontsize=7, color=ROJO)
    for i, asignacion in enumerate(par.ASIGNACIONES):
        filas = bloque[bloque["asignacion"] == asignacion] \
            .set_index("cajeros").reindex(cajeros)
        for xi, fila in zip(pos + (i - 1) * 0.27, filas.itertuples()):
            if not fila.estable:
                continue
            valor = getattr(fila, clave)
            eje.bar(xi, min(valor, tope), 0.27,
                    color=COLOR_ASIGNACION[asignacion], edgecolor="white",
                    linewidth=1)
            if valor > tope:
                # Valor recortado: se escribe dentro de la barra.
                eje.annotate(num(valor, decimales), (xi, tope * 0.97),
                             ha="center", va="top", rotation=90,
                             fontsize=6.5, color="white")
    eje.axhline(aceptable, color=VERDE, linestyle="--", linewidth=1.1)
    eje.axhline(critico, color=ROJO, linestyle="--", linewidth=1.1)
    if clave == "rho":
        eje.axhline(par.RHO_MINIMO, color=GRIS, linestyle=":", linewidth=1.1)
    eje.set_ylim(0, tope)
    eje.set_xlim(-0.6, len(cajeros) - 0.4)
    eje.set_xticks(pos, [str(c) for c in cajeros])
    eje.set_xlabel("Cajeros")
    eje.set_title(titulo)
    _coma(eje)


def criterios(tabla, demanda, carpeta, nombre):
    """Métricas de cada configuración contra los límites de la guía."""
    bloque = tabla[tabla["demanda"] == demanda]
    cajeros = sorted(bloque["cajeros"].unique())
    paneles = list(par.CRITERIOS_SERVICIO) + [
        ("rho", "Utilización ρ", par.RHO_ACEPTABLE, par.RHO_CRITICO)]
    figura, ejes = plt.subplots(2, 3, figsize=(11, 6.2))
    for eje, panel in zip(ejes.flat, paneles):
        _panel_criterio(eje, bloque, cajeros, panel)
    leyenda = ejes.flat[5]
    leyenda.axis("off")
    for asignacion in par.ASIGNACIONES:
        leyenda.bar(0, 0, color=COLOR_ASIGNACION[asignacion],
                    label=par.NOMBRES_ASIGNACION[asignacion])
    leyenda.plot([], [], color=VERDE, linestyle="--",
                 label="Límite aceptable")
    leyenda.plot([], [], color=ROJO, linestyle="--", label="Límite crítico")
    leyenda.plot([], [], color=GRIS, linestyle=":",
                 label="ρ = 60 % (debajo: subutilizado)")
    leyenda.legend(loc="center", fontsize=9)
    figura.suptitle(f"P3. Criterios de decisión: "
                    f"{par.DEMANDAS[demanda].nombre} ({demanda})", y=1.0)
    figura.tight_layout()
    return _guardar(figura, carpeta, nombre)


def espera_por_tipo(tabla, carpeta, nombre):
    """Wq por tipo de usuario en varias configuraciones."""
    datos = tabla[tabla["metrica"] == "wq"]
    codigos = list(dict.fromkeys(datos["configuracion"]))
    figura, eje = plt.subplots(figsize=(10, 3.8))
    pos = np.arange(len(codigos))
    for i, tipo in enumerate(par.TIPOS):
        parte = datos[datos["tipo"] == tipo].set_index("configuracion") \
            .reindex(codigos)
        eje.bar(pos + (i - 1.5) * 0.2, parte["media"], 0.2,
                yerr=[parte["media"] - parte["li"],
                      parte["ls"] - parte["media"]],
                color=COLOR_TIPO[tipo], capsize=2, edgecolor="white",
                linewidth=1, label=par.NOMBRES_TIPO[tipo])
    eje.axhline(3, color=VERDE, linestyle="--", linewidth=1.1,
                label="Wq aceptable (3 min)")
    eje.axhline(5, color=ROJO, linestyle="--", linewidth=1.1,
                label="Wq crítico (5 min)")
    eje.set_xticks(pos, codigos, rotation=15)
    eje.set_ylabel("Wq (min)")
    eje.set_title("Espera en fila por tipo de usuario (media e IC del 95 %)")
    eje.legend(ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    _coma(eje)
    figura.tight_layout()
    return _guardar(figura, carpeta, nombre)


# ---------------------------------------------------------------------------
# P4
# ---------------------------------------------------------------------------
MARCAS_TEORIA = {"M/M/1": ("o", NARANJA), "M/G/1 (P-K)": ("s", AGUA),
                 "Kingman": ("^", VIOLETA)}


def _rotulo_cajeros(codigo):
    """'3 cajeros' a partir de un código como D1-3-aleatoria."""
    cuantos = codigo.split("-")[1]
    return f"{cuantos} cajero" + ("" if cuantos == "1" else "s")


def teoria_vs_simulacion(tabla, carpeta, nombre):
    """Diferencia relativa de cada modelo teórico frente a la simulación.

    La banda gris es el IC del 95 % de la simulación expresado en %: un
    modelo que cae dentro de la banda no se distingue de la simulación.
    """
    datos = tabla[(tabla["metrica"] == "wq")
                  & tabla["configuracion"].str.endswith("aleatoria")]
    figura, ejes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for eje, demanda in zip(ejes, ("D1", "D2")):
        parte = datos[datos["configuracion"].str.startswith(demanda)]
        codigos = list(dict.fromkeys(parte["configuracion"]))
        pos = np.arange(len(codigos))
        sim = parte.drop_duplicates("configuracion").set_index(
            "configuracion").reindex(codigos)
        mitad = 100 * (sim["ls"] - sim["simulado"]) / sim["simulado"]
        eje.fill_between(pos, -mitad, mitad, color=GRIS, alpha=0.25,
                         linewidth=0, step="mid",
                         label="IC 95 % de la simulación")
        eje.axhline(0, color=TINTA, linewidth=0.8)
        for k, (modelo, (marca, color)) in enumerate(MARCAS_TEORIA.items()):
            teo = parte[parte["modelo"] == modelo].set_index(
                "configuracion").reindex(codigos)
            eje.plot(pos + (k - 1) * 0.08,
                     100 * (teo["teorico"] / teo["simulado"] - 1), marca,
                     color=color,
                     markersize=7, linestyle="none", label=modelo)
        eje.set_xticks(pos, [_rotulo_cajeros(c) for c in codigos])
        eje.set_xlim(-0.5, len(codigos) - 0.5)
        eje.set_ylabel("(teoría − simulación) / simulación (%)")
        eje.set_title(f"{par.DEMANDAS[demanda].nombre}, asignación aleatoria")
        _coma(eje)
    manijas, rotulos = ejes[0].get_legend_handles_labels()
    figura.legend(manijas, rotulos, loc="lower center", ncol=4,
                  bbox_to_anchor=(0.5, -0.06))
    figura.suptitle("Validación: Wq teórico frente al simulado", y=1.02)
    figura.tight_layout()
    return _guardar(figura, carpeta, nombre)


def sensibilidad(tabla, carpeta, nombre):
    """Wq ante cambios de ±10 % en los parámetros, con la teoría P-K."""
    figura, ejes = plt.subplots(1, 2, figsize=(11, 4))
    for eje, demanda in zip(ejes, ("D1", "D2")):
        parte = tabla[tabla["demanda"] == demanda].iloc[::-1]
        pos = np.arange(len(parte))
        eje.barh(pos, parte["wq"], 0.55,
                 xerr=[parte["wq"] - parte["li"], parte["ls"] - parte["wq"]],
                 color=AZUL, alpha=0.6, capsize=3,
                 label="Simulación (IC 95 %)")
        eje.plot(parte["wq_mg1"], pos, "s", color=AGUA, markersize=6,
                 label="M/G/1 (P-K)")
        eje.set_yticks(pos, parte["caso"])
        eje.set_xlabel("Wq (min)")
        cajeros = int(parte["cajeros"].iloc[0])
        eje.set_title(f"{par.DEMANDAS[demanda].nombre}, {cajeros} cajeros, "
                      "aleatoria")
        _coma(eje, x=True, y=False)
    manijas, rotulos = ejes[0].get_legend_handles_labels()
    figura.legend(manijas, rotulos, loc="lower center", ncol=2,
                  bbox_to_anchor=(0.5, -0.06))
    figura.suptitle("Análisis de sensibilidad de Wq", y=1.02)
    figura.tight_layout()
    return _guardar(figura, carpeta, nombre)


PASOS_VCV = (
    ("1. Formulación", "Enunciado, guía y supuestos:\nD1 demanda normal, "
     "D2 hora pico,\nfilas independientes"),
    ("2. Construcción", "Eventos discretos con heapq\ny deque; 3 formas de\n"
     "asignación"),
    ("3. Verificación", "Pruebas automáticas, casos\na mano, trazas, Little\n"
     "y Lindley vectorizado"),
    ("4. Validación", "Teoría M/M/1, P-K (M/G/1),\nKingman y M/G/c; prueba t"
     "\ny sensibilidad"),
    ("5. Calibración", "Sin datos reales: medias,\nproporciones y forma\n"
     "exponencial vs. la tabla"),
    ("6. Iteración", "Corrección de semillas,\nbandas ± s y regla de\n"
     "Welch sostenida"),
    ("7. Experimentación", "Estado estable, corte,\nréplicas por ER < 5 %,\n"
     "27 configuraciones"),
    ("8. Análisis", "IC t sobre réplicas,\ncriterios de la guía\ny regla "
     "de decisión"),
    ("9. Documentación", "Código comentado, README,\nreporte, Excel y\n"
     "documento final"),
)


def _cajas_vcv(eje):
    """Dibuja las nueve cajas en serpentina y devuelve sus centros."""
    centros = []
    for indice, (titulo, texto) in enumerate(PASOS_VCV):
        fila, columna = divmod(indice, 3)
        if fila == 1:
            columna = 2 - columna  # recorrido en serpentina
        x, y = columna + 0.5, 2.5 - fila
        centros.append((x, y))
        destacado = titulo.split(". ")[1] in ("Verificación", "Validación",
                                              "Calibración")
        eje.add_patch(FancyBboxPatch(
            (x - 0.43, y - 0.36), 0.86, 0.72,
            boxstyle="round,pad=0.02,rounding_size=0.05",
            facecolor="#e8f0fb" if destacado else "#f4f4f2",
            edgecolor=AZUL if destacado else GRIS,
            linewidth=1.6 if destacado else 1.0))
        eje.text(x, y + 0.22, titulo, ha="center", va="center",
                 fontsize=10, fontweight="bold", color=TINTA)
        eje.text(x, y - 0.07, texto, ha="center", va="center", fontsize=8,
                 color="#52514e")
    return centros


def _flecha(eje, inicio, fin, **opciones):
    """Flecha entre dos puntos."""
    eje.add_patch(FancyArrowPatch(inicio, fin, arrowstyle="-|>",
                                  **{"mutation_scale": 14, "color": TINTA,
                                     "linewidth": 1.2, **opciones}))


def proceso_vcv(carpeta, nombre):
    """Diagrama del proceso de simulación con lo que se hizo en cada paso."""
    figura, eje = plt.subplots(figsize=(11, 6.6))
    eje.set_xlim(0, 3)
    eje.set_ylim(0, 3)
    eje.axis("off")
    centros = _cajas_vcv(eje)
    for (x0, y0), (x1, y1) in zip(centros[:-1], centros[1:]):
        if y0 == y1:
            signo = np.sign(x1 - x0)
            _flecha(eje, (x0 + 0.44 * signo, y0), (x1 - 0.44 * signo, y1))
        else:
            _flecha(eje, (x0, y0 - 0.37), (x1, y1 + 0.37))
    # Retorno: si la verificación, la validación o la calibración fallan,
    # se corrige el modelo (iteración) y se vuelve a la construcción.
    (x6, y6), (x2, y2) = centros[5], centros[1]
    _flecha(eje, (x6 + 0.25, y6 + 0.37), (x2 - 0.25, y2 - 0.37),
            color=ROJO, linewidth=1.3, linestyle="--", mutation_scale=13)
    eje.text((x6 + x2) / 2 + 0.2, (y6 + y2) / 2 - 0.02, "corregir y\nreconstruir",
             ha="left", va="center", fontsize=7.5, color=ROJO)
    eje.text(1.5, 0.05, "Flecha roja discontinua: si la verificación, la "
             "validación o la calibración fallan, se corrige el modelo "
             "(iteración) y se vuelve a construir.", ha="center", fontsize=8,
             color=ROJO)
    eje.set_title("Proceso de simulación: verificación, validación y "
                  "calibración del modelo del parqueadero", fontsize=11)
    return _guardar(figura, carpeta, nombre)


def calibracion(tabla, carpeta, nombre):
    """Medias simuladas contra la tabla del enunciado."""
    partes = (("servicio_", "Media de servicio (min)"),
              ("llegada_", "Media hasta la llegada en D1 (min)"),
              ("proporcion_", "Proporción"))
    figura, ejes = plt.subplots(1, 3, figsize=(11, 3.3))
    for eje, (prefijo, titulo) in zip(ejes, partes):
        filas = tabla[tabla["parametro"].isin(
            [prefijo + t for t in par.TIPOS])]
        pos = np.arange(len(filas))
        eje.bar(pos - 0.2, filas["esperado"], 0.4, color=GRIS,
                label="Enunciado", edgecolor="white", linewidth=1.5)
        eje.bar(pos + 0.2, filas["simulado"], 0.4,
                color=[COLOR_TIPO[t] for t in par.TIPOS],
                label="Simulado", edgecolor="white", linewidth=1.5)
        for x, valor in zip(pos, filas["simulado"]):
            eje.annotate(num(valor, 3), (x + 0.2, valor), xytext=(0, 2),
                         textcoords="offset points", ha="center", fontsize=7)
        eje.set_xticks(pos, [par.NOMBRES_TIPO[t] for t in par.TIPOS])
        eje.set_title(titulo)
        eje.legend(loc="upper left")
        _coma(eje)
    figura.suptitle("Calibración: entradas simuladas contra la tabla del "
                    "enunciado", y=1.03)
    figura.tight_layout()
    return _guardar(figura, carpeta, nombre)
