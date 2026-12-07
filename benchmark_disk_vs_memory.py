"""
benchmark_disk_vs_memory.py
===========================
Micro-benchmark LOCAL (un solo nodo) que aísla el coste que Zaharia et al. (2012)
atribuyen a MapReduce: materializar en almacenamiento estable la entrada y los
resultados intermedios de cada trabajo (E/S de disco + serialización).

Escenario: el mismo conjunto de datos se consulta k veces (k = 1..10), como en
un análisis interactivo o un algoritmo iterativo.

* Modo "MapReduce (disco)": en cada trabajo se relee y re-parsea la entrada
  desde un fichero, el shuffle se serializa a disco (pickle + fsync) y la salida
  se escribe a disco.
* Modo "En memoria (estilo Spark)": la entrada se parsea una vez y se mantiene
  en caché (equivalente a rdd.cache()); el shuffle ocurre en RAM.

No es un clúster: no hay red ni replicación HDFS (x3), por lo que la brecha real
en producción es MAYOR que la medida aquí. El objetivo es cuantificar la
tendencia, no reproducir las cifras absolutas del artículo.

Ejecución:  python benchmark_disk_vs_memory.py
"""
from __future__ import annotations

import json
import os
import pickle
import tempfile
import time

import inverted_index as ii
import numerical_summarization as ns
from mr_engine import run_job

K_MAX = 10


def write_input(path, records):
    with open(path, "w", encoding="utf-8") as fh:
        for k, v in records:
            fh.write(f"{k}\t{v}\n")
        fh.flush(); os.fsync(fh.fileno())


def read_input(path):
    with open(path, encoding="utf-8") as fh:
        return [tuple(line.rstrip("\n").split("\t", 1)) for line in fh]


def write_output(path, output):
    with open(path, "wb") as fh:
        pickle.dump(output, fh); fh.flush(); os.fsync(fh.fileno())


def bench(name, records, mapper, reducer, combiner):
    tmp = tempfile.mkdtemp(prefix="bench_")
    in_path, out_path = os.path.join(tmp, "input.tsv"), os.path.join(tmp, "out.pkl")
    write_input(in_path, records)

    # ----- Modo MapReduce: cada consulta es un trabajo independiente -----
    disk_times, spilled = [], 0
    reference = None
    for _ in range(K_MAX):
        t0 = time.perf_counter()
        recs = read_input(in_path)
        st = {}
        out = run_job(recs, mapper, reducer, combiner=combiner,
                      num_mappers=8, num_reducers=4, spill_to_disk=True, stats=st)
        write_output(out_path, out)
        disk_times.append(time.perf_counter() - t0)
        spilled = st["spilled_bytes"]
        reference = out

    # ----- Modo en memoria: parseo único + caché -----
    mem_times = []
    t0 = time.perf_counter()
    cached = read_input(in_path)          # "textFile(...).cache()"
    load_cost = time.perf_counter() - t0
    for i in range(K_MAX):
        t0 = time.perf_counter()
        out = run_job(cached, mapper, reducer, combiner=combiner,
                      num_mappers=8, num_reducers=4, spill_to_disk=False)
        mem_times.append(time.perf_counter() - t0 + (load_cost if i == 0 else 0.0))
        assert out == reference, "ambos modos deben producir la MISMA salida"

    os.remove(in_path); os.remove(out_path); os.rmdir(tmp)
    cum = lambda xs: [sum(xs[:i + 1]) for i in range(len(xs))]
    res = {"pattern": name, "records": len(records), "spilled_bytes_per_job": spilled,
           "disk_per_iter": disk_times, "mem_per_iter": mem_times,
           "disk_cum": cum(disk_times), "mem_cum": cum(mem_times)}
    res["speedup_iter_2plus"] = (sum(disk_times[1:]) / len(disk_times[1:])) / \
                                (sum(mem_times[1:]) / len(mem_times[1:]))
    res["speedup_total"] = res["disk_cum"][-1] / res["mem_cum"][-1]
    return res


def main():
    logs = ns.generate_logs(n_lines=300_000)
    docs = ii.generate_corpus(n_docs=6_000)
    results = [
        bench("Resumen numérico (con combiner)", logs, ns.mapper, ns.reducer, ns.combiner),
        bench("Resumen numérico (sin combiner)", logs, ns.mapper, ns.reducer, None),
        bench("Índice invertido", docs, ii.mapper, ii.reducer, ii.combiner),
    ]
    for r in results:
        print(f"{r['pattern']:<34} spill/trabajo={r['spilled_bytes_per_job']/1e6:7.2f} MB | "
              f"t1 disco={r['disk_per_iter'][0]:.2f}s mem={r['mem_per_iter'][0]:.2f}s | "
              f"iter>=2 speedup={r['speedup_iter_2plus']:.2f}x | total {K_MAX} consultas "
              f"{r['disk_cum'][-1]:.1f}s vs {r['mem_cum'][-1]:.1f}s ({r['speedup_total']:.2f}x)")
    os.makedirs("results", exist_ok=True)
    with open("results/benchmark.json", "w") as fh:
        json.dump(results, fh, indent=2)


if __name__ == "__main__":
    main()
