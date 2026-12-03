"""Reporte de texto con todas las cifras del estudio (resultados/reporte.txt)."""

import numpy as np

from parqueadero import analisis as an
from parqueadero import parametros as par
from parqueadero import teoria
from parqueadero.graficas import num

LINEA = "=" * 78


def _usuarios(ctx):
    """Usuarios por corrida (los del modo rápido si aplica)."""
    return ctx.get("num_usuarios", par.N_USUARIOS)


def _ic(fila, metrica, dec=3):
    """Media [li; ls] con coma decimal."""
    return (f"{num(fila[metrica], dec)} [{num(fila[metrica + '_li'], dec)}; "
            f"{num(fila[metrica + '_ls'], dec)}]")


def _seccion(lineas, titulo):
    """Agrega un título de sección."""
    lineas.extend(["", LINEA, titulo, LINEA])


def _parametros(lineas):
    """Parámetros, cargas y lectura descartada."""
    _seccion(lineas, "1. PARÁMETROS Y CARGAS")
    media, segundo, cv2_s = par.momentos_mezcla()
    lam1 = par.tasa_llegadas(par.D1)
    lineas += [
        f"E[S] = {num(media, 3)} min, E[S²] = {num(segundo, 3)}, "
        f"CV² servicio = {num(cv2_s, 3)}",
        f"D1 demanda normal: E[A] = {num(1 / lam1, 3)} min, λ = "
        f"{num(lam1, 4)} usuarios/min, CV² llegadas = "
        f"{num(teoria.cv2_llegadas_d1(), 3)}, carga = "
        f"{num(teoria.carga_total(par.D1), 4)}",
        f"D2 hora pico: λ = 1/3 + 1/3 + 1/5 + 1/7 = "
        f"{num(par.TASA_HORA_PICO, 4)} usuarios/min, carga = "
        f"{num(teoria.carga_total(par.D2), 4)}",
    ]
    lineas.append("Condición de estabilidad (ρ = λ·E[S] / c < 1), verificada "
                  "antes de simular:")
    for dem in ("D1", "D2"):
        tabla = an.tabla_estabilidad()
        textos = [f"c={f.cajeros}: ρ={num(f.rho, 3)}"
                  + ("" if f.estable else " INESTABLE")
                  for f in tabla[tabla.demanda == dem].itertuples()]
        lineas.append(f"  ρ por cajero en {dem}: " + ", ".join(textos))
    por_tipo = an.tabla_estabilidad_por_tipo()
    lineas.append("ρ por tipo con un cajero propio (cálculo de la guía; no es "
                  "este modelo, los tipos comparten cajeros):")
    for f in por_tipo.itertuples():
        estado = (f"Wq teórica {num(f.wq_teorica, 3)}, simulada "
                  f"{num(f.wq_ultimo_tramo, 3)} min" if f.estable_dedicado
                  else f"INESTABLE, Wq simulada {num(f.wq_primer_tramo, 1)} "
                  f"→ {num(f.wq_ultimo_tramo, 1)} min")
        lineas.append(f"  {par.NOMBRES_TIPO[f.tipo]:9s} ρ = "
                      f"{num(f.rho_dedicado, 3)}: {estado}")
    descartada = teoria.lectura_por_tipo()
    props = ", ".join(num(100 * p, 1) + " %"
                      for p in descartada["proporciones"])
    lineas += [
        "Lectura descartada (un proceso de Poisson por tipo): λ = "
        f"{num(descartada['tasa'], 4)}, proporciones {props}, carga "
        f"{num(descartada['carga'], 3)}, ρ con 3 cajeros = "
        f"{num(descartada['rho_3'], 3)}",
    ]


def _cortes(lineas, tabla, titulo):
    """Tabla de cortes por método."""
    lineas.append(titulo)
    lineas.append(f"{'Configuración':16s} {'Wq':>8s} {'±var':>9s} "
                  f"{'lit.':>6s} {'±s':>7s} {'ajust.':>6s} {'guía med':>8s} "
                  f"{'guía min-max':>13s} {'W 1.ª':>6s} {'W sost.':>7s}")
    for f in tabla.itertuples():
        lineas.append(
            f"{f.configuracion:16s} {num(f.wq_medio, 3):>8s} "
            f"{num(f.ancho_varianza, 4):>9s} {f.corte_curso_literal:>6d} "
            f"{num(f.ancho_desviacion, 3):>7s} {f.corte_curso_ajustado:>6d} "
            f"{f.guia_rep_mediana:>8d} "
            f"{f'{f.guia_rep_min}-{f.guia_rep_max}':>13s} "
            f"{f.welch_primera:>6d} {f.welch_sostenida:>7d}")


def _estado_estable(lineas, ctx):
    """Estado estable, corte, compatibilidad e inestabilidad."""
    _seccion(lineas, "2. ESTADO ESTABLE Y CORTE DEL TRANSITORIO (P5)")
    lineas.append(
        "Corte oficial: método del curso con bandas media ± desviación "
        f"estándar sobre la serie de Wq promediada entre réplicas de "
        f"{an.CONFIG_CORTE.codigo}; se aplica a todas las configuraciones "
        "estables.")
    n0 = ctx.get("n0", par.N_INICIAL)
    lineas.append(f"Corte en la corrida piloto (n0 = {n0}): "
                  f"{num(ctx['piloto']['corte'], 0)} usuarios")
    lineas.append(f"Corte con las réplicas finales ({ctx['replicas']}): "
                  f"{num(ctx['corte'], 0)} usuarios de "
                  f"{num(_usuarios(ctx), 0)}"
                  f" ({num(100 * ctx['corte'] / _usuarios(ctx), 1)} %)")
    _cortes(lineas, ctx["piloto"]["cortes"],
            f"\nCortes en la corrida piloto ({n0} réplicas):")
    _cortes(lineas, ctx["cortes_final"],
            f"\nCortes con las réplicas finales ({ctx['replicas']}):")
    lineas.append("\nCompatibilidad de las medias de Wq después de cada "
                  "corte (diferencia pareada contra el corte del curso):")
    for codigo, tabla in ctx["compatibilidad"].items():
        lineas.append(f"  {codigo}")
        for f in tabla.itertuples():
            lineas.append(
                f"    {f.corte:22s} corte {f.usuarios_eliminados:>6d}  Wq = "
                f"{num(f.wq, 3)} [{num(f.wq_li, 3)}; {num(f.wq_ls, 3)}]  "
                f"dif = {num(f.dif, 3)} [{num(f.dif_li, 3)}; "
                f"{num(f.dif_ls, 3)}]  compatible = "
                f"{'sí' if f.compatible else 'no'}")
    lineas.append(f"\n{an.CONFIG_INESTABLE.codigo}: sin estado estable "
                  "(ρ > 1). Wq promedio por tramos de usuarios:")
    for f in ctx["inestable"].itertuples():
        lineas.append(f"    usuarios {f.desde:>6d}-{f.hasta:<6d} Wq = "
                      f"{num(f.wq, 1)} min")
    lineas.append("\nAntes y después de eliminar el transitorio "
                  "(media [IC 95 %]):")
    tabla = ctx["antes_despues"]
    for codigo in (par.BASE.codigo, an.CONFIG_CORTE.codigo):
        for f in tabla[tabla["configuracion"] == codigo].to_dict("records"):
            lineas.append(
                f"  {codigo:16s} {f['corte']:10s} Wq = {_ic(f, 'wq')}  W = "
                f"{_ic(f, 'w')}  Lq = {_ic(f, 'lq')}  ρ = {_ic(f, 'rho')}")


def _replicas(lineas, ctx):
    """Cálculo y verificación del número de réplicas."""
    _seccion(lineas, "3. NÚMERO DE RÉPLICAS (ER < 5 % EN Wq, IC 95 %)")
    tabla = ctx["piloto"]["replicas"]
    lineas.append("Corrida piloto con n0 = 10 y el corte piloto:")
    for f in tabla.itertuples():
        lineas.append(
            f"  {f.configuracion:16s} Wq = {num(f.media, 4):>9s}  S = "
            f"{num(f.de, 4):>8s}  ER0 = {num(100 * f.er0, 2):>6s} %  "
            f"n fórmula = {f.n_formula:>4d}  n t iterativo = "
            f"{f.n_t_iterativo:>4d}  n = {f.n_requerido:>4d}")
    fila = tabla.loc[tabla["n_requerido"].idxmax()]
    lineas.append(f"Réplicas requeridas: {int(fila['n_requerido'])} (manda "
                  f"{fila['configuracion']})")
    lineas.append("Iteraciones de la corrida final:")
    for f in ctx["historial"].itertuples():
        lineas.append(f"  n = {f.replicas}, corte = {f.corte}, ER máximo = "
                      f"{num(100 * f.er_max, 2)} % ({f.config_er_max}), "
                      f"n requerido con la S final = {f.n_requerido}")
    con = ctx["resumen"][(ctx["resumen"]["corte"] == "con_corte")
                         & ctx["resumen"]["configuracion"].isin(
                             [c.codigo for c in an.configs_estables()])]
    lineas.append(f"ER de Wq con {ctx['replicas']} réplicas: mínimo "
                  f"{num(100 * con['wq_er'].min(), 2)} %, máximo "
                  f"{num(100 * con['wq_er'].max(), 2)} %")


def _p1_p2(lineas, ctx):
    """P1 y P2."""
    _seccion(lineas, f"4. P1. TIEMPO PROMEDIO DE ATENCIÓN POR CAJERO "
             f"({par.BASE.codigo})")
    tabla, anova = ctx["p1"]
    for f in tabla.to_dict("records"):
        lineas.append(
            f"  Cajero {f['cajero']}: usuarios/réplica = "
            f"{num(f['usuarios'], 1)}; servicio = {_ic(f, 'servicio')} "
            f"(de {num(f['servicio_de'], 3)}, mín {num(f['servicio_min'], 3)},"
            f" máx {num(f['servicio_max'], 3)}); Wq = {_ic(f, 'wq')}; W = "
            f"{_ic(f, 'w')}; ρ = {_ic(f, 'rho')}")
    menor = tabla.loc[tabla["servicio"].idxmin()]
    mayor = tabla.loc[tabla["servicio"].idxmax()]
    lineas.append(f"  Menor tiempo de atención: cajero {int(menor['cajero'])};"
                  f" mayor: cajero {int(mayor['cajero'])}")
    lineas.append(f"  ANOVA servicio: F = {num(anova['f_servicio'], 3)}, "
                  f"p = {num(anova['p_servicio'], 3)}; ANOVA W: F = "
                  f"{num(anova['f_w'], 3)}, p = {num(anova['p_w'], 3)}")
    _seccion(lineas, "5. P2. USUARIOS DE CADA TIPO EN LA TOTALIDAD DE CAJEROS")
    tabla, prueba = ctx["p2"]
    for f in tabla.to_dict("records"):
        lineas.append(
            f"  {par.NOMBRES_TIPO[f['tipo']]:10s} usuarios/réplica = "
            f"{_ic(f, 'n', 1)}; proporción = {_ic(f, 'proporcion', 4)} "
            f"(esperada {num(f['esperada'], 3)}); L = {_ic(f, 'l', 4)}; "
            f"Wq = {_ic(f, 'wq')}; W = {_ic(f, 'w')}")
    lineas.append(f"  Chi-cuadrado de proporciones: χ² = "
                  f"{num(prueba['chi2'], 3)}, p = {num(prueba['valor_p'], 3)} "
                  f"({num(prueba['usuarios'], 0)} usuarios)")


def _p3(lineas, ctx):
    """P3: criterios y recomendación."""
    _seccion(lineas, "6. P3. CRITERIOS DE DECISIÓN Y CONFIGURACIONES")
    lineas.append("Regla: menos cajeros que cumplan Wq, W, Lq por fila y "
                  "P(espera > 5) en nivel aceptable, sin ningún crítico.")
    for f in ctx["criterios"].to_dict("records"):
        if not f["estable"]:
            lineas.append(f"  {f['configuracion']:16s} INESTABLE (ρ > 1): "
                          "sin estado estable, todos los criterios críticos")
            continue
        lineas.append(
            f"  {f['configuracion']:16s} Wq={num(f['wq'], 3)} "
            f"[{f['nivel_wq']}] W={num(f['w'], 3)} [{f['nivel_w']}] "
            f"Lq fila={num(f['lq_fila'], 3)} [{f['nivel_lq_fila']}] "
            f"Lq total={num(f['lq'], 3)} P5={num(100 * f['p_espera'], 2)} % "
            f"[{f['nivel_p_espera']}] ρ={num(100 * f['rho'], 1)} % "
            f"[{f['nivel_rho']}] cumple {f['cumple_total']}/5, servicio "
            f"{f['cumple_servicio']}/4, regla {'sí' if f['cumple_regla'] else 'no'}")
    for demanda, config in ctx["recomendaciones"].items():
        elegida = config.codigo if config else "ninguna"
        lineas.append(f"Recomendada {par.DEMANDAS[demanda].nombre}: {elegida}")
    lineas.append("\nEspera por tipo de usuario (con corte):")
    tabla = ctx["espera_tipo"]
    for codigo in dict.fromkeys(tabla["configuracion"]):
        partes = []
        for tipo in par.TIPOS:
            fila = tabla[(tabla["configuracion"] == codigo)
                         & (tabla["tipo"] == tipo)
                         & (tabla["metrica"] == "wq")].iloc[0]
            partes.append(f"{par.NOMBRES_TIPO[tipo]} {num(fila['media'], 3)}"
                          f" [{num(fila['li'], 3)}; {num(fila['ls'], 3)}]")
        lineas.append(f"  {codigo:16s} " + "; ".join(partes))


def _p4(lineas, ctx):
    """P4: verificación, calibración, validación y sensibilidad."""
    _seccion(lineas, "7. P4. VERIFICACIÓN, CALIBRACIÓN Y VALIDACIÓN")
    lineas.append("Verificación: eventos discretos contra Lindley vectorizado")
    for f in ctx["lindley"].itertuples():
        lineas.append(
            f"  {f.configuracion:16s} réplicas {f.replicas}, mismos cajeros "
            f"{'sí' if f.mismos_cajeros else 'no'}, diferencia máxima "
            f"{f.dif_max:.2e} min, eventos {num(f.seg_eventos, 2)} s, "
            f"Lindley {num(f.seg_lindley, 3)} s (x{num(f.aceleracion, 0)})")
    lineas.append("Calibración (entradas contra la tabla del enunciado):")
    for f in ctx["calibracion"].to_dict("records"):
        extra = f"p KS = {num(f['p_ks'], 3)}" if not np.isnan(f["p_ks"]) \
            else ""
        if "p_chi2" in f and not np.isnan(f.get("p_chi2", np.nan)):
            extra = f"p χ² = {num(f['p_chi2'], 3)}"
        p_t = f"p t = {num(f['p_t'], 3)}" if not np.isnan(f["p_t"]) else ""
        lineas.append(
            f"  {f['parametro']:20s} esperado {num(f['esperado'], 4):>8s} "
            f"simulado {num(f['simulado'], 4):>8s} ER "
            f"{num(100 * f['error_relativo'], 3):>7s} % {p_t} {extra}")
    lineas.append("Validación (Wq y W simulados contra la teoría):")
    for f in ctx["teoria"].itertuples():
        lineas.append(
            f"  {f.configuracion:16s} {f.modelo:20s} {f.metrica:2s} teoría "
            f"{num(f.teorico, 3):>8s} sim {num(f.simulado, 3):>8s} "
            f"[{num(f.li, 3)}; {num(f.ls, 3)}] ER "
            f"{num(100 * f.error_relativo, 2):>7s} % p = "
            f"{num(f.valor_p, 3)} {'dentro del IC' if f.dentro_ic else ''}")
    lineas.append("Sensibilidad (Wq con corte, Lindley, n0 réplicas):")
    for f in ctx["sensibilidad"].itertuples():
        lineas.append(
            f"  {f.demanda}-{f.cajeros} {f.caso:32s} ρ = {num(f.rho, 3)} "
            f"Wq = {num(f.wq, 3)} [{num(f.li, 3)}; {num(f.ls, 3)}] "
            f"P-K = {num(f.wq_mg1, 3)} cambio "
            f"{num(100 * f.cambio_vs_base, 1)} %")


def texto(ctx):
    """Arma el reporte completo."""
    lineas = [
        "Problema del parqueadero (Supercentro): estado estable de los "
        "cajeros de pago",
        "Actividad didáctica 2-M4, Simulación PREICA2602B020045",
        "Autora: Hanna Jineth Contreras Salinas. Docente: Julián Andrés "
        "Loaiza López",
        f"Semilla {par.SEMILLA}, {num(_usuarios(ctx), 0)} usuarios por "
        f"corrida, {ctx['replicas']} réplicas finales, tiempo de cómputo "
        f"{num(ctx.get('segundos', 0) / 60, 1)} min",
        "Versiones: " + ", ".join(f"{k} {v}"
                                  for k, v in ctx["versiones"].items()),
    ]
    _parametros(lineas)
    _estado_estable(lineas, ctx)
    _replicas(lineas, ctx)
    _p1_p2(lineas, ctx)
    _p3(lineas, ctx)
    _p4(lineas, ctx)
    return "\n".join(lineas) + "\n"
