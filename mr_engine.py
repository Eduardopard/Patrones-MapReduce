"""
mr_engine.py
============
Motor MapReduce mínimo (didáctico) que reproduce las fases del modelo de
Dean & Ghemawat (2004): split -> map -> combine (opcional) -> partition ->
shuffle/sort -> reduce.

Se ofrecen dos modos de materialización del resultado intermedio:

* ``spill_to_disk=True``  -> imita a Hadoop MapReduce: la salida de cada
  mapper se serializa (pickle) a ficheros locales por partición y los
  reducers la deserializan desde disco.
* ``spill_to_disk=False`` -> imita la ejecución en memoria (estilo Spark):
  los pares intermedios se mantienen como objetos Python en RAM.

El motor es determinista: dada la misma entrada y número de particiones,
produce exactamente la misma salida, lo que permite usar ``assert`` sobre
los resultados.
"""
from __future__ import annotations

import os
import pickle
import tempfile
import zlib
from collections import defaultdict
from typing import Any, Callable, Iterable, Iterator

KV = tuple[Any, Any]
Mapper = Callable[[Any, Any], Iterable[KV]]
Reducer = Callable[[Any, Iterable[Any]], Iterable[KV]]


def stable_partition(key: Any, num_reducers: int) -> int:
    """Particionador hash estable (no depende de PYTHONHASHSEED)."""
    return zlib.crc32(repr(key).encode("utf-8")) % num_reducers


def split_input(records: list[KV], num_mappers: int) -> list[list[KV]]:
    """Divide la entrada en ``num_mappers`` splits contiguos."""
    size = max(1, -(-len(records) // num_mappers))  # ceil
    return [records[i:i + size] for i in range(0, len(records), size)]


def _group_sorted(pairs: Iterable[KV]) -> Iterator[tuple[Any, list[Any]]]:
    """Agrupa pares (k, v) por clave tras ordenarlos (fase sort del shuffle)."""
    groups: dict[Any, list[Any]] = defaultdict(list)
    for k, v in pairs:
        groups[k].append(v)
    for k in sorted(groups, key=repr):
        yield k, groups[k]


def run_job(
    records: list[KV],
    mapper: Mapper,
    reducer: Reducer,
    combiner: Reducer | None = None,
    num_mappers: int = 4,
    num_reducers: int = 3,
    spill_to_disk: bool = False,
    stats: dict | None = None,
) -> dict[Any, Any]:
    """Ejecuta un trabajo MapReduce completo y devuelve {clave: valor}.

    ``stats`` (opcional) acumula métricas: pares emitidos por map, pares
    tras combiner y bytes escritos a disco en el shuffle.
    """
    stats = stats if stats is not None else {}
    stats.setdefault("map_output_pairs", 0)
    stats.setdefault("shuffled_pairs", 0)
    stats.setdefault("spilled_bytes", 0)

    tmpdir = tempfile.mkdtemp(prefix="mr_") if spill_to_disk else None
    in_memory_parts: list[list[KV]] = [[] for _ in range(num_reducers)]

    # ---------------- Fase MAP (+ COMBINE local) ----------------
    for m_id, split in enumerate(split_input(records, num_mappers)):
        emitted = [kv for k_in, v_in in split for kv in mapper(k_in, v_in)]
        stats["map_output_pairs"] += len(emitted)
        if combiner is not None:  # el combiner actúa solo sobre la salida local
            emitted = [kv for k, vs in _group_sorted(emitted) for kv in combiner(k, vs)]
        stats["shuffled_pairs"] += len(emitted)

        buckets: list[list[KV]] = [[] for _ in range(num_reducers)]
        for k, v in emitted:
            buckets[stable_partition(k, num_reducers)].append((k, v))

        for r_id, bucket in enumerate(buckets):
            if spill_to_disk:
                path = os.path.join(tmpdir, f"map{m_id}_part{r_id}.pkl")
                with open(path, "wb") as fh:
                    blob = pickle.dumps(bucket, protocol=pickle.HIGHEST_PROTOCOL)
                    fh.write(blob)
                    fh.flush()
                    os.fsync(fh.fileno())  # fuerza la escritura física, como un spill real
                stats["spilled_bytes"] += len(blob)
            else:
                in_memory_parts[r_id].extend(bucket)

    # ---------------- Fase SHUFFLE + REDUCE ----------------
    output: dict[Any, Any] = {}
    for r_id in range(num_reducers):
        if spill_to_disk:
            part: list[KV] = []
            for fname in sorted(os.listdir(tmpdir)):
                if fname.endswith(f"_part{r_id}.pkl"):
                    with open(os.path.join(tmpdir, fname), "rb") as fh:
                        part.extend(pickle.load(fh))
        else:
            part = in_memory_parts[r_id]
        for k, vs in _group_sorted(part):
            for k_out, v_out in reducer(k, vs):
                assert k_out not in output, "Dos reducers emitieron la misma clave"
                output[k_out] = v_out

    if spill_to_disk:
        for fname in os.listdir(tmpdir):
            os.remove(os.path.join(tmpdir, fname))
        os.rmdir(tmpdir)
    return output
