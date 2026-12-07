# Patrones analíticos avanzados en MapReduce

**Universidad Internacional del Ecuador (UIDE)** · Escuela de Ciencias de la Computación
Prácticas y Herramientas de Big Data · Autor: Eduardo Gabriel Pardo Dávila

Informe de entrega: [`docs/Patrones_MapReduce_Pardo_Eduardo.pdf`](docs/Patrones_MapReduce_Pardo_Eduardo.pdf)

Implementación y validación formal de dos patrones de diseño MapReduce:

| Script | Contenido |
|---|---|
| `mr_engine.py` | Motor MapReduce didáctico: split → map → combine → partition (hash) → shuffle/sort → reduce. Modo `spill_to_disk=True` (estilo Hadoop: pickle + `fsync`) y modo en memoria (estilo Spark). |
| `numerical_summarization.py` | Media y desviación típica por clave con el vector de estado `(n, S, Q)` (monoide conmutativo), contraprueba de la "media de medias" y fusión numéricamente estable de Chan et al. (1983). |
| `inverted_index.py` | Índice invertido con posiciones (`término → [(doc_id, tf, posiciones)]`), consultas AND, búsqueda de frases y ranking TF-IDF. |
| `benchmark_disk_vs_memory.py` | Micro-benchmark local: k consultas con materialización a disco vs. caché en memoria. |
| `make_figure.py` | Genera la figura comparativa del informe. |

## Ejecución

Requiere Python ≥ 3.10 (solo librería estándar; `matplotlib` únicamente para la figura).

```bash
python numerical_summarization.py      # aserciones del resumen numérico
python inverted_index.py               # aserciones del índice invertido
python benchmark_disk_vs_memory.py     # ~30 s, escribe results/benchmark.json
python make_figure.py                  # results/fig_rendimiento.pdf
```

Si un script termina con `OK: todas las aserciones ... se cumplen`, la salida
agregada por MapReduce coincide con la verdad terreno calculada secuencialmente.
Cualquier discrepancia aborta la ejecución con `AssertionError`.

## Qué certifican las aserciones

**Resumen numérico**
- Asociatividad, conmutatividad y elemento neutro de `⊕` sobre 1 000 tripletas aleatorias.
- Igualdad **exacta** (aritmética racional, `fractions.Fraction`) de `n`, media, varianza poblacional y muestral frente a `statistics`.
- Invarianza del resultado ante el número de mappers/reducers y el orden de la entrada.
- Que el combiner reduce los pares transferidos en el shuffle (60 000 → 32).
- Que un combiner que emite medias produce un resultado **incorrecto**.
- Que la fusión de Chan mantiene un error relativo < 1e-6 donde `Q/n − μ²` falla por cancelación catastrófica.

**Índice invertido**
- Igualdad exacta de cada lista de postings con un índice construido por fuerza bruta.
- Postings ordenados por `doc_id`, sin duplicados, `df = |postings|`, y conservación del total de tokens.
- Correcta fusión de un documento partido entre dos registros (combiner).
- Invarianza ante el número de reducers.
- Consultas AND y de frase idénticas a la evaluación por escaneo completo.

## Referencias principales
- Dean, J., & Ghemawat, S. (2004). MapReduce: Simplified data processing on large clusters. *OSDI '04*, 137–150.
- Lee, K.-H., Lee, Y.-J., Choi, H., Chung, Y. D., & Moon, B. (2012). Parallel data processing with MapReduce: A survey. *ACM SIGMOD Record, 40*(4), 11–20.
- Zaharia, M., et al. (2012). Resilient distributed datasets: A fault-tolerant abstraction for in-memory cluster computing. *NSDI '12*, 15–28.
