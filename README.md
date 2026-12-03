# Parqueadero del Supercentro: estado estable de los cajeros de pago

> **En resumen.** Simulación de eventos discretos de los cajeros de pago del parqueadero de un
> centro comercial, para responder si 3 cajeros bastan. Elimino el estado transitorio (con un
> ajuste del método del curso, validado con Welch), calculo cuántas réplicas hacen falta (87
> después del corte), valido contra la teoría de colas y comparo 27 configuraciones con un
> criterio de decisión explícito. Antes de analizar cualquier escenario verifico la condición
> de estabilidad ρ < 1; el único escenario que no la cumple (hora pico con 3 cajeros) se
> reporta como inestable y no se le calculan métricas de estado estable.
>
> - **Resultado principal:** el problema no es la cantidad de cajeros sino cómo se reparten los
>   usuarios. Con los mismos 3 cajeros y una fila única, la espera promedio en fila baja de
>   1,66 a 0,10 min y todos los criterios de servicio quedan aceptables. En hora pico, 3 cajeros
>   no alcanzan (la fila crece sin límite) y hacen falta 5 con fila única.
> - **Validación:** el simulador coincide con la recurrencia de Lindley (diferencia máxima de
>   1,9e-10 min), y en hora pico con asignación aleatoria la fórmula de Pollaczek-Khinchine cae
>   dentro del intervalo de confianza en las 4 configuraciones estables.
> - **Stack:** Python 3.12, NumPy, SciPy, pandas, Matplotlib y openpyxl; 87 pruebas con pytest
>   y Pylint 10/10.

Proyecto académico individual: actividad didáctica 2-M4 del curso Simulación (PREICA2602B020045),
Institución Universitaria Digital de Antioquia (IU Digital).
Autora: Hanna Salinas. Docente: Julián Andrés Loaiza López.

Video de presentación: [ver en Google Drive](https://drive.google.com/file/d/1hY-BwO0EmZB7wY9RXCc4F8YTYjrysW2o/view?usp=sharing)

## El problema

El centro comercial Supercentro cobra el parqueadero en cajeros automáticos. Cada salida tiene 3 cajeros con filas independientes, sin cambio de fila ni deserción, y cada cajero se modela como una cola M/M/1. La atención del cajero es inmediata; lo que varía es lo que tarda el usuario en digitar la placa y pagar. La pregunta central es si 3 cajeros bastan.

- **P1.** Cajero con menor y mayor tiempo promedio de atención.
- **P2.** Promedio de usuarios de cada tipo en la totalidad de cajeros.
- **P3.** Estrategia de mejora, o justificación de que 3 cajeros bastan, con un criterio de decisión explícito.
- **P4.** Verificación, calibración y validación del modelo, con una gráfica del proceso.
- **P5.** Algoritmo que elimina el estado transitorio y gráfica de los promedios antes y después.

Datos de la guía (minutos, distribución exponencial). Las columnas son medias de tiempo, no tasas: λ = 1/media de llegada y μ = 1/media de servicio.

| Tipo | Media de servicio | Media de llegada | Proporción |
|---|---|---|---|
| Rápido | 1 | 3 | 25 % |
| Normal | 3 | 3 | 20 % |
| Lento | 4 | 5 | 27,5 % |
| Muy lento | 6 | 7 | 27,5 % |

El enunciado solo dice que el 55 % de los usuarios son lentos o muy lentos; la guía lo reparte en 27,5 % y 27,5 %, y así lo usé.

## Supuestos

**Demanda normal (D1): una sola fila de llegadas.** Seguí la lógica de mi actividad 2-M3 y del código del profesor de esa actividad: cada usuario nuevo sortea su tipo con las proporciones y luego su tiempo hasta la llegada con la media de llegada de su tipo y su servicio con la media de servicio de su tipo. Es la única lectura que respeta las proporciones del enunciado. Con ella:

- E[A] = 4,65 min, λ = 0,2151 usuarios/min;
- E[S] = 3,6 min, carga λ·E[S] = 0,774; con 3 cajeros, ρ = 0,258 por cajero.

**Hora pico (D2).** El enunciado no dice cómo varía la demanda durante el día. Para representar los momentos de mayor congestión uso como tasa total la suma de las tasas de los cuatro tipos, 1/3 + 1/3 + 1/5 + 1/7 = 1,0095 usuarios/min, con el tipo sorteado con las mismas proporciones. La carga es 3,634: con 3 cajeros ρ = 1,211 > 1 y la fila crece sin límite.

**Lectura descartada.** Si cada tipo llegara como un proceso de Poisson independiente, las proporciones serían 33,0 %, 33,0 %, 19,8 % y 14,2 %, no las del enunciado.

**M/M/1 es una aproximación.** El servicio de un cajero es una mezcla de exponenciales (CV² = 1,52) y en D1 las llegadas también (CV² = 1,26). Por eso también comparo con Pollaczek-Khinchine (M/G/1), Kingman y M/G/c.

**Otros supuestos.** El usuario elige un cajero al azar (uniforme) y no se cambia de fila ni se va; atención inmediata si el cajero está libre; FIFO y capacidad ilimitada. La simulación es no terminal: cada corrida empieza vacía y dura 20.000 usuarios, más de diez veces el transitorio de la configuración estable más congestionada.

## Condición de estabilidad (ρ < 1)

Un análisis de estado estable solo tiene sentido si la capacidad de atención supera a la demanda: con ρ ≥ 1 la fila crece sin límite y las medias de la simulación no convergen. Por eso la verifico **antes de simular**, para cada escenario (`analisis.tabla_estabilidad`, `resultados/csv/estabilidad.csv`), y solo las configuraciones con ρ < 1 entran al análisis de estado estable.

**Cómo se calcula ρ en este modelo.** Los cuatro tipos de usuario llegan por la misma entrada y comparten los cajeros, así que la condición es sobre la carga total del sistema:

ρ = λ · E[S] / c, con E[S] = Σ pᵢ · E[Sᵢ] = 3,6 min (servicio promedio de la mezcla).

| Demanda | λ (usuarios/min) | Carga λ·E[S] | c = 1 | c = 2 | c = 3 | c = 4 | c = 5 | c = 6 | c = 7 |
|---|---|---|---|---|---|---|---|---|---|
| D1 demanda normal | 0,2151 | 0,774 | 0,774 | 0,387 | **0,258** | 0,194 | | | |
| D2 hora pico | 1,0095 | 3,634 | | | **1,211 inestable** | 0,909 | 0,727 | 0,606 | 0,519 |

**ρ por tipo, calculado como si cada tipo tuviera su propio cajero.** Es el cálculo de la guía: ρᵢ = E[Sᵢ] / E[Aᵢ]. El tipo normal tiene la misma media de servicio y de llegada (3 y 3 min), así que **ρ = 1**: con un cajero propio, su fila sería inestable. Lo comprobé simulando ese caso (`analisis.tabla_estabilidad_por_tipo`, `resultados/csv/estabilidad_por_tipo.csv`):

| Tipo con cajero propio | ρᵢ | Wq M/M/1 (min) | Wq simulada, primer décimo de la corrida | Wq simulada, último décimo |
|---|---|---|---|---|
| Rápido | 0,333 | 0,50 | 0,49 | 0,49 |
| **Normal** | **1,000** | **∞** | **94,9** | **437,1 (sigue creciendo)** |
| Lento | 0,800 | 16,00 | 16,7 | 14,9 |
| Muy lento | 0,857 | 36,00 | 36,9 | 34,4 |

Por eso el modelo **no** asigna un cajero por tipo: esa lectura dejaría al tipo normal sin estado estable y no tendría sentido reportar sus métricas. En la operación real los tipos se mezclan en los mismos cajeros: en demanda normal, mientras un usuario normal está en el cajero, el siguiente usuario puede ser de cualquier tipo, y la carga de cada uno de los 3 cajeros queda en ρ = 0,258.

**Comprobación con la simulación.** En las configuraciones con ρ < 1 la media acumulada de Wq entra en las bandas y se mantiene (sección *Estado estable*), y los valores simulados coinciden con Pollaczek-Khinchine, Kingman y M/G/c (P4). En la única con ρ > 1, `D2-3`, Wq pasa de 224 min al inicio a 4.025 min al final de la corrida ([figura 5](resultados/figuras/fig05_D2-3_sin_estado_estable.png)); por eso no se le aplica corte ni se reportan sus medias.

## Configuraciones

27 configuraciones: demanda × número de cajeros × forma de asignación.

| Demanda | Cajeros | Asignación |
|---|---|---|
| D1 demanda normal | 1 (referencia), 2, 3 (actual), 4 | aleatoria (actual), fila más corta al llegar, fila única |
| D2 hora pico | 3, 4, 5, 6, 7 | aleatoria, fila más corta al llegar, fila única |

Los códigos son `demanda-cajeros-asignación`, por ejemplo `D1-3-aleatoria` es la configuración actual.

## Estructura

```
parqueadero/
  parametros.py      tabla de la guía, demandas, configuraciones y criterios
  usuarios.py        generación de usuarios con semillas por réplica
  simulador.py       eventos discretos con heapq y deque (3 asignaciones)
  lindley.py         versión vectorizada con la recursión de Lindley
  metricas.py        Wq, W, Lq, L, ρ, P(espera > 5) e IC t de Student
  estado_estable.py  método del curso, método de la guía y Welch
  teoria.py          M/M/1, Pollaczek-Khinchine, Kingman, Erlang C y M/G/c
  replicas.py        número de réplicas con la fórmula del curso
  criterios.py       niveles por criterio y regla de decisión
  experimento.py     réplicas en paralelo y resúmenes
  analisis.py        estado estable, P1 a P5, calibración y validación
  graficas.py        figuras a 300 dpi
  excel.py           libro de Excel
  reporte.py         reporte de texto con todas las cifras
  __main__.py        programa principal (completo y rápido)
tests/               87 pruebas con pytest
resultados/          CSV, figuras, reporte.txt y el libro de Excel
```

## Instalación

Requiere Python 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Ejecución

```bash
python -m parqueadero            # estudio completo, unos 15 min con 2 núcleos
python -m parqueadero --rapido   # prueba de punta a punta en menos de un minuto
pytest                           # 87 pruebas
pylint parqueadero tests         # 10/10
```

El estudio completo escribe en `resultados/`. El modo rápido usa corridas de 2.000 usuarios, 3 réplicas iniciales, un máximo de 4 réplicas y figuras a 100 dpi, y escribe en `resultados_rapido/` (fuera del repositorio): sirve para comprobar que todo funciona, no para leer sus cifras.

## Reproducibilidad

- Semilla 2026. Cada réplica recibe una SeedSequence derivada de `np.random.default_rng(2026)` con `spawn`, y la réplica i recibe siempre la misma semilla sin importar cuántas se corran.
- Dentro de una réplica hay cuatro flujos independientes (tipo, llegada, servicio y elección de cajero). Todas las configuraciones usan los mismos usuarios (números aleatorios comunes) y las dos demandas comparten tipo, servicio y elección de cajero.
- Las semillas hijas se derivan sin llamar dos veces a `spawn()`, porque `spawn()` cambia el estado del objeto; una prueba lo cubre.
- El resultado no depende del número de procesos. Correr el estudio dos veces da el mismo `reporte.txt` (salvo los tiempos de cómputo).
- Versiones exactas en `requirements.txt`: numpy 2.5.5, pandas 3.1.1, scipy 1.18.1, matplotlib 3.11.2, openpyxl 3.1.5, pytest 9.2.0 y pylint 4.1.4.

## Estado estable

La variable es la espera en fila (Wq) de cada usuario. Comparé tres métodos:

- **Método del curso (oficial), técnica del promedio sobre una variable:** media acumulada después de cada usuario, media general y bandas; el sistema es estable cuando la media acumulada entra en las bandas y no vuelve a salir.
- **Método de la guía:** medias móviles de ventana 50, varianza móvil y corte en argmin + 50.
- **Welch (validación):** promedio entre réplicas, media móvil centrada de ventana 500 y banda de ±5 % alrededor de la media estable, con dos reglas: primera entrada y primera entrada que se mantiene 500 usuarios.

**Ajuste al método del curso.** Con bandas de media ± varianza, el ancho queda en minutos al cuadrado y cambia con la unidad de medida (minutos contra segundos). En la corrida piloto, con Wq de 1,65 min la banda era de ±0,005 y el corte caía en el usuario 19.427; con Wq de 44,7 min la banda era de ±35,8 y el corte caía en el usuario 63. Por eso uso bandas de media ± desviación estándar de las medias acumuladas, y un solo corte, calculado sobre la serie promediada de la configuración estable más congestionada (`D2-4-aleatoria`, ρ = 0,91), que aplico a todas las configuraciones estables. Es conservador: corta tarde, nunca temprano.

| Configuración | Curso literal | **Curso ajustado** | Guía (mediana) | Welch primera | Welch sostenida |
|---|---|---|---|---|---|
| D1-3-aleatoria | 19.905 | 1.842 | 9.576 | 22 | 116 |
| D1-1-aleatoria | 2.895 | 934 | 10.623 | 377 | 444 |
| D2-5-aleatoria | 4.855 | 1.573 | 9.795 | 584 | 584 |
| D2-4-aleatoria | 59 | **3.738** | 9.673 | 2.618 | 2.618 |

Cortes en usuarios con las 87 réplicas finales. El corte oficial es **3.738 usuarios (18,7 % de la corrida)**. Las medias después del corte del curso y del de Welch son compatibles: en `D2-4-aleatoria` la diferencia pareada es −0,005 [−0,254; 0,243] min. El método de la guía da cortes de 50 a 19.812 usuarios según la réplica.

![Estado estable por los tres métodos](resultados/figuras/fig01_estado_estable_D2-4-aleatoria.png)

**Hora pico con 3 cajeros:** no tiene estado estable. Wq pasa de 224 min en los primeros 2.000 usuarios a 4.025 min en los últimos 2.000; no se le aplica corte ni se reportan sus medias como estables.

**Réplicas.** Con n0 = 10 y el corte piloto, n = n0·(ER0/ER*)² (y el método t iterativo) pidió 60 réplicas para ER < 5 % en Wq en todas las configuraciones estables. Con 60 el ER máximo fue 6,0 %; recalculé y corrí **87 réplicas**, con ER de Wq entre 0,77 % y 4,84 %. Los IC del 95 % se calculan con t de Student sobre las medias de réplicas independientes.

## Resultados

Medias de 87 réplicas después del corte, con IC del 95 %.

### P1. Tiempo de atención por cajero (D1-3-aleatoria)

| Cajero | Atención (min) | Wq (min) | W (min) |
|---|---|---|---|
| 1 | 3,604 [3,591; 3,616] | 1,633 [1,612; 1,654] | 5,236 [5,207; 5,266] |
| 2 | **3,603 [3,592; 3,613]** (menor) | 1,660 [1,638; 1,682] | 5,263 [5,233; 5,292] |
| 3 | **3,611 [3,600; 3,622]** (mayor) | 1,671 [1,647; 1,695] | 5,282 [5,251; 5,313] |

La diferencia no es significativa (ANOVA: F = 0,585, p = 0,558): los cajeros tienen la misma velocidad y reciben usuarios al azar.

### P2. Usuarios de cada tipo en la totalidad de cajeros (D1-3-aleatoria)

| Tipo | Usuarios por réplica | Proporción | L (en el sistema) | Wq (min) | W (min) |
|---|---|---|---|---|---|
| Rápido | 4.066,7 | 25,01 % | 0,157 | 1,914 | 2,914 |
| Normal | 3.248,4 | 19,98 % | 0,210 | 1,887 | 4,880 |
| Lento | 4.468,9 | 27,48 % | 0,329 | 1,565 | 5,566 |
| Muy lento | 4.478,1 | 27,54 % | 0,436 | 1,342 | 7,363 |

Las proporciones coinciden con el enunciado (χ² = 1,36, p = 0,715). Los muy lentos esperan menos que los rápidos porque, con esta lectura de la tabla, llegan después de intervalos más largos y encuentran la fila más vacía.

![Usuarios por tipo](resultados/figuras/fig08_p2_tipos.png)

### P3. Criterio de decisión y estrategia

Criterios de la guía: Wq < 3 min aceptable y > 5 crítico; W < 5 y > 8; ρ entre 60 % y 85 % aceptable y > 90 % crítico; Lq < 3 y > 5; P(espera > 5 min) < 10 % y > 20 %. Entre ambos límites el nivel es intermedio, y ρ < 60 % se marca como subutilizado (no cuenta como cumplido, pero no implica agregar cajeros). Lq se evalúa por fila, que es lo que ve el usuario; en la fila única la fila se ve más larga pero avanza más rápido, por eso Wq es el criterio principal para comparar asignaciones.

**Regla:** la configuración con menos cajeros que cumpla Wq, W, Lq por fila y P(espera > 5) en nivel aceptable y no tenga ningún criterio crítico. W < 5 min es exigente porque el servicio promedio ya es 3,6 min.

| Configuración | Wq (min) | W (min) | Lq por fila | P(espera > 5) | ρ | Cumple (de 5) | Regla |
|---|---|---|---|---|---|---|---|
| D1-1 (las tres) | 15,67 C | 19,27 C | 3,37 I | 61,2 % C | 77,6 % A | 1 | no |
| D1-2-aleatoria | 2,98 A | 6,59 I | 0,32 A | 20,0 % I | 38,8 % S | 2 | no |
| D1-2-corta | 1,16 A | 4,77 A | 0,13 A | 8,2 % A | 38,8 % S | 4 | sí |
| **D1-2-unica** | 0,81 A | 4,42 A | 0,18 A | 5,5 % A | 38,8 % S | 4 | **sí (la elige la regla)** |
| D1-3-aleatoria (actual) | 1,66 A | 5,26 I | 0,12 A | 11,6 % I | 25,9 % S | 2 | no |
| D1-3-corta | 0,21 A | 3,82 A | 0,02 A | 1,5 % A | 25,9 % S | 4 | sí |
| **D1-3-unica** | 0,10 A | 3,70 A | 0,02 A | 0,4 % A | 25,9 % S | 4 | sí |
| D1-4 (aleatoria / corta / única) | 1,15 / 0,04 / 0,01 | 4,75 / 3,64 / 3,62 | ≈ 0 | 8,1 % / 0,3 % / 0,0 % | 19,4 % S | 4 | sí |
| D2-3 (las tres) | inestable | | | | ρ > 1 | 0 | no |
| D2-4-aleatoria | 46,18 C | 49,79 C | 11,67 C | 81,9 % C | 91,0 % C | 0 | no |
| D2-4-corta | 11,55 C | 15,15 C | 2,92 A | 54,4 % C | 91,0 % C | 1 | no |
| D2-4-unica | 10,26 C | 13,87 C | 10,37 C | 53,7 % C | 91,0 % C | 0 | no |
| D2-5-aleatoria | 12,23 C | 15,84 C | 2,47 A | 52,8 % C | 72,8 % A | 2 | no |
| D2-5-corta | 2,12 A | 5,72 I | 0,43 A | 14,7 % I | 72,8 % A | 3 | no |
| **D2-5-unica** | 1,38 A | 4,98 A | 1,39 A | 9,2 % A | 72,8 % A | 5 | **sí (la elige la regla)** |
| D2-6-aleatoria | 7,03 C | 10,64 C | 1,18 A | 38,2 % C | 60,7 % A | 2 | no |
| D2-6-corta | 0,77 A | 4,37 A | 0,13 A | 5,4 % A | 60,7 % A | 5 | sí |
| **D2-6-unica** | 0,37 A | 3,98 A | 0,38 A | 1,4 % A | 60,7 % A | 5 | sí |
| D2-7-aleatoria | 4,95 I | 8,55 C | 0,71 A | 29,7 % C | 52,0 % S | 1 | no |
| D2-7-corta / única | 0,30 / 0,11 | 3,91 / 3,72 | ≈ 0,1 | 2,1 % / 0,2 % | 52,0 % S | 4 | sí |

A: aceptable, I: intermedio, C: crítico, S: subutilizado. La tabla completa con IC y Lq total está en `resultados/csv/criterios.csv`.

![Criterios en hora pico](resultados/figuras/fig10_criterios_D2.png)

- **Demanda normal.** La configuración actual no cumple W (5,26 [5,24; 5,28] min) ni P(espera > 5) (11,6 %), aunque cada cajero solo está ocupado el 25,9 % del tiempo: el problema es repartir a los usuarios al azar, no la capacidad. Con los mismos 3 cajeros y fila única todo queda aceptable. La regla muestra que 2 cajeros con fila única alcanzarían, lo que da holgura. Con 1 cajero ρ = 77,6 % está en rango, pero Wq = 15,7 min es crítico: la utilización sola no basta para decidir.
- **Hora pico.** 3 cajeros es inestable y 4 queda crítico en todo. La regla elige 5 cajeros con fila única, aunque W = 4,983 [4,949; 5,016] min queda en el límite. 6 cajeros con fila única dan margen (W = 3,98 min). Con asignación aleatoria ni siquiera 7 cajeros bastan.

### P4. Verificación, calibración y validación

![Proceso de simulación](resultados/figuras/fig13_proceso_vcv.png)

- **Verificación:** 87 pruebas automáticas (casos a mano para las tres asignaciones, trazas, invariantes, Little, reproducibilidad, modo rápido). El simulador de eventos y Lindley coinciden en las 9 configuraciones aleatorias con una diferencia máxima de 1,9e-10 min; Lindley es de 47 a 61 veces más rápido. En la verificación encontré y corregí el error de las semillas descrito arriba.
- **Calibración:** no hay datos reales. Calibré comprobando que las entradas reproducen la tabla: las 15 medias y proporciones quedan dentro de ±0,27 % y ningún valor p (t, Kolmogorov-Smirnov o χ²) es menor que 0,05, así que no hubo que ajustar nada.
- **Validación:** M/M/1 subestima Wq en todos los casos (la simulación queda entre 27 % y 33 % por encima). En hora pico cada cajero con asignación aleatoria es exactamente M/G/1 y Pollaczek-Khinchine cae dentro del IC en las cuatro configuraciones estables (diferencias de 0,8 % a 2,3 %). En demanda normal, con 1 cajero acierta Pollaczek-Khinchine (0,6 %) y con 2 a 4 se acerca más Kingman (1 % a 2,7 %). La fila única queda entre −6,5 % y +2,7 % de M/G/c.
- **Sensibilidad:** con un servicio 10 % más lento, Wq sube 25 % en la configuración actual y 64 % en hora pico con 5 cajeros aleatorios.

![Teoría frente a simulación](resultados/figuras/fig12_teoria_vs_simulacion.png)

### P5. Eliminación del transitorio

Algoritmo: (1) simular réplicas que empiezan vacías y guardar Wq de cada usuario; (2) promediar las réplicas en `D2-4-aleatoria`; (3) calcular la media acumulada, la media general y la desviación estándar s de la serie de medias acumuladas; (4) el corte es el usuario siguiente al último cuya media acumulada se aleja de la media general más que s; (5) validar con Welch y con una diferencia pareada; (6) eliminar esos usuarios en todas las configuraciones estables y recalcular métricas, IC y réplicas; (7) repetir con las réplicas finales.

![Antes y después del transitorio](resultados/figuras/fig04_antes_despues_transitorio.png)

En la configuración actual casi no cambia (Wq 1,654 con el transitorio frente a 1,655 min sin él). En `D2-4-aleatoria` la media con todos los datos (44,79 min) subestima la espera estable (46,18 min).

## Recomendación

1. **Fila única en cada salida.** Es el cambio de mayor impacto y no cuesta cajeros: con los mismos 3 cajeros, Wq pasa de 1,66 a 0,10 min y todos los criterios de servicio quedan aceptables.
2. **3 cajeros en demanda normal.** El centro comercial pregunta si 3 bastan, no si sobran: con fila única cumplen con holgura (la regla muestra que 2 alcanzarían) y el tercero queda disponible para picos y fallas.
3. **2 cajeros más para la hora pico (5 en total), o 3 más si se quiere margen.** Con 5 y fila única se cumplen los cinco criterios, con W en el límite de 5 min; con 6, W baja a 3,98 min.

## Guía base: USA, MODIFICA y CREA

**Usé** la tabla de parámetros, las fórmulas de M/M/1 y de Little (el ejemplo del usuario rápido es una prueba automática), la tabla de criterios, las definiciones de verificación, calibración y validación, la idea de las medias móviles de ventana 50 y las gráficas con Matplotlib.

**Modifiqué:**

- `simular_mm1` está sin implementar; escribí el simulador de eventos completo.
- La tabla admite varias lecturas; elegí la que respeta las proporciones y descarté con una cuenta la de un proceso por tipo.
- La guía calcula ρ por tipo como si cada tipo tuviera su propio cajero; con ese cálculo el tipo normal tiene ρ = 1 y sería inestable. Como los tipos comparten los cajeros, verifiqué la estabilidad con la carga del sistema completo y además simulé el caso de un cajero por tipo (ver *Condición de estabilidad*).
- La columna del tiempo entre llegadas está rotulada como λ, que es una tasa; usé λ = 1/media.
- El corte por argmin de la varianza móvil puede quedar muy tarde; lo comparé con el método del curso y con Welch.
- El eje de la gráfica de estado estable dice "Tiempo (minutos)" pero es el índice del usuario; lo rotulé así.
- El IC y la prueba t se calculan sobre observaciones autocorrelacionadas de una corrida; los calculé sobre medias de réplicas independientes.
- La calibración pide comparar con "datos reales" que no existen; calibré contra la tabla del enunciado.
- El archivo de la guía está cortado al final, en la sección de estrategias alternativas; las estrategias que evalué son mías.

**Creé** la verificación de estabilidad por escenario y por tipo, las dos demandas, las tres formas de asignación, la versión de Lindley, las semillas con números aleatorios comunes, el ajuste del método del curso con un corte común, la comparación de los tres métodos, el cálculo y la verificación de réplicas, la evaluación por niveles con la regla de decisión, la validación con Pollaczek-Khinchine, Kingman y M/G/c, el análisis de sensibilidad, las pruebas, el modo rápido, el reporte y el Excel.

## Limitaciones

- En demanda normal los lentos esperan menos que los rápidos por la interpretación de la tabla: cada usuario trae su propio tiempo entre llegadas. Con otra lectura el efecto desaparece.
- No hay datos reales para calibrar los tiempos ni para definir cuándo ocurre la hora pico y cuánto dura; D2 es un escenario construido con la tabla.
- El corte del transitorio usa un ajuste del método del curso (desviación estándar en lugar de varianza y un corte común), validado con Welch.
- La conclusión depende de que los tipos compartan los cajeros. Si cada tipo tuviera un cajero propio, el tipo normal (ρ = 1) no tendría estado estable.
- La simulación es de estado estable: no modela la apertura, el cierre ni la variación de la demanda durante el día.
- Se supone que nadie cambia de fila ni se va, como dice el enunciado.

## Video

[Video de presentación en Google Drive](https://drive.google.com/file/d/1hY-BwO0EmZB7wY9RXCc4F8YTYjrysW2o/view?usp=sharing)

## Licencia

[MIT](LICENSE) © 2026 Hanna Salinas.
