"""
inverted_index.py
=================
Patrón de Índice Invertido en MapReduce para un motor de búsqueda.

Tipos (estilo Hadoop):
    Map    : (doc_id: str, texto: str)                  -> [(término: str, Posting)]
    Combine: (término, [Posting])                        -> [(término, Posting)]   (fusiona por doc)
    Reduce : (término, [Posting])                        -> (término, PostingList)

    Posting     = (doc_id, tf, posiciones)               posiciones: tupla ordenada de int
    PostingList = {"df": int, "postings": [Posting ordenados por doc_id]}

Sobre el índice resultante se implementa:
    * búsqueda booleana AND por intersección de listas ordenadas (merge lineal);
    * búsqueda de frases exactas usando posiciones;
    * ranking TF-IDF:  w(t,d) = (1 + log tf) * log(N / df).

Ejecución:  python inverted_index.py
Las aserciones comparan cada lista de postings con una verdad terreno obtenida
por fuerza bruta (escaneo completo de la colección).
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import unicodedata
from collections import Counter, defaultdict

from mr_engine import run_job

STOPWORDS = {"el", "la", "los", "las", "de", "del", "y", "en", "a", "un", "una",
             "que", "se", "con", "por", "para", "es", "al", "lo", "su", "sus", "o"}
TOKEN_RE = re.compile(r"[a-z0-9]+")


def normalize(text: str) -> list[str]:
    """Minúsculas, sin tildes, tokenización alfanumérica y eliminación de stopwords."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return [t for t in TOKEN_RE.findall(text) if t not in STOPWORDS]


# ---------------- Funciones Map / Combine / Reduce ----------------
def mapper(doc_id, text):
    """Emite un posting por (término, documento) con su tf y posiciones."""
    positions = defaultdict(list)
    for pos, term in enumerate(normalize(text)):
        positions[term].append(pos)
    for term, pos_list in positions.items():
        yield term, (doc_id, len(pos_list), tuple(pos_list))


def combiner(term, postings):
    """Fusiona postings del MISMO documento (si un doc se dividió entre registros).
    Operación asociativa y conmutativa: unión de multiconjuntos de posiciones."""
    merged = defaultdict(list)
    for doc_id, _tf, pos in postings:
        merged[doc_id].extend(pos)
    for doc_id in sorted(merged):
        pos = tuple(sorted(merged[doc_id]))
        yield term, (doc_id, len(pos), pos)


def reducer(term, postings):
    """Construye la lista de postings ordenada por doc_id y calcula df."""
    plist = [p for _t, p in combiner(term, postings)]
    yield term, {"df": len(plist), "postings": plist}


# ---------------- Consultas sobre el índice ----------------
def intersect(a, b):
    """Intersección lineal O(|a|+|b|) de listas de doc_id ordenadas."""
    i = j = 0
    out = []
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            out.append(a[i]); i += 1; j += 1
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1
    return out


def boolean_and(index, query):
    terms = normalize(query)
    lists = sorted(([p[0] for p in index.get(t, {"postings": []})["postings"]] for t in terms), key=len)
    if not lists:
        return []
    result = lists[0]
    for lst in lists[1:]:
        result = intersect(result, lst)
    return result


def phrase_search(index, phrase):
    terms = normalize(phrase)
    candidates = boolean_and(index, phrase)
    pos_of = {t: {p[0]: set(p[2]) for p in index[t]["postings"]} for t in terms if t in index}
    hits = []
    for d in candidates:
        starts = pos_of[terms[0]][d]
        if any(all((s + k) in pos_of[t][d] for k, t in enumerate(terms)) for s in starts):
            hits.append(d)
    return hits


def tfidf_rank(index, query, n_docs, k=5):
    scores = Counter()
    for t in normalize(query):
        if t not in index:
            continue
        idf = math.log(n_docs / index[t]["df"])
        for doc_id, tf, _ in index[t]["postings"]:
            scores[doc_id] += (1 + math.log(tf)) * idf
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]


# ---------------- Colección de documentos sintética ----------------
VOCAB = ("datos distribuidos cluster memoria disco spark hadoop mapreduce indice "
         "busqueda consulta documento termino frecuencia media varianza particion "
         "nodo tarea combiner reducer mapper shuffle latencia rendimiento resiliente "
         "linaje cache serializacion iterativo grafo modelo patron").split()


def generate_corpus(n_docs=2_000, seed=42):
    rng = random.Random(seed)
    zipf = [1 / (r + 1) for r in range(len(VOCAB))]   # frecuencias tipo Zipf
    docs = []
    for i in range(n_docs):
        words = rng.choices(VOCAB, zipf, k=rng.randint(20, 120))
        if i % 97 == 0:
            words[5:5] = ["procesamiento", "en", "memoria", "distribuida"]
        docs.append((f"D{i:05d}", "Él " + " ".join(words) + "."))
    # Documento con acentos/mayúsculas para probar la normalización
    docs.append(("D99999", "Índice INVERTIDO: búsqueda en Memoria distribuida."))
    return docs


def brute_force_index(docs):
    """Verdad terreno: escaneo secuencial completo, sin MapReduce."""
    idx = defaultdict(list)
    for doc_id, text in sorted(docs):
        toks = normalize(text)
        for term in sorted(set(toks)):
            pos = tuple(i for i, t in enumerate(toks) if t == term)
            idx[term].append((doc_id, len(pos), pos))
    return {t: {"df": len(p), "postings": p} for t, p in idx.items()}


def main():
    docs = generate_corpus()
    truth = brute_force_index(docs)

    # Simula que un documento largo llega partido en dos registros (prueba del combiner)
    records = list(docs)
    big_id, big_text = records[10]
    toks = big_text.split()
    half = len(toks) // 2
    records[10] = (big_id, " ".join(toks[:half]))
    tail_terms = normalize(" ".join(toks[half:]))
    offset = len(normalize(" ".join(toks[:half])))

    def mapper_with_offset(doc_id, text):
        """Para el fragmento final del doc partido, desplaza las posiciones."""
        if doc_id == ("TAIL", big_id):
            for term in set(tail_terms):
                pos = tuple(offset + i for i, t in enumerate(tail_terms) if t == term)
                yield term, (big_id, len(pos), pos)
        else:
            yield from mapper(doc_id, text)

    records.insert(11, (("TAIL", big_id), ""))

    stats = {}
    index = run_job(records, mapper_with_offset, reducer, combiner=combiner,
                    num_mappers=8, num_reducers=4, stats=stats)

    # (a) El índice MapReduce coincide EXACTAMENTE con la verdad terreno
    assert index.keys() == truth.keys(), "vocabularios distintos"
    for t in truth:
        assert index[t] == truth[t], f"postings distintos para '{t}'"
        ids = [p[0] for p in index[t]["postings"]]
        assert ids == sorted(ids) and len(ids) == len(set(ids)), "postings no ordenados/duplicados"
        assert index[t]["df"] == len(ids)
    # Conservación: suma de tf = número total de tokens de la colección
    total_tokens = sum(len(normalize(t)) for _, t in docs)
    assert sum(p[1] for v in index.values() for p in v["postings"]) == total_tokens

    # (b) Invarianza respecto al número de reducers (particionado hash)
    for r in (1, 2, 7):
        assert run_job(records, mapper_with_offset, reducer, combiner=combiner,
                       num_mappers=5, num_reducers=r) == index

    # (c) Consultas: comparación con evaluación por fuerza bruta
    doc_terms = {d: set(normalize(t)) for d, t in docs}
    for q in ["spark memoria", "hadoop disco shuffle", "linaje resiliente cache"]:
        expected = sorted(d for d, ts in doc_terms.items() if set(normalize(q)) <= ts)
        assert boolean_and(index, q) == expected, f"AND incorrecto para '{q}'"
    phrase = "memoria distribuida"
    expected_phrase = sorted(d for d, t in docs if " ".join(normalize(phrase)) in " ".join(normalize(t)))
    got_phrase = phrase_search(index, phrase)
    assert got_phrase == expected_phrase and "D99999" in got_phrase
    assert index["indice"]["postings"][-1][0] == "D99999"  # normalización de tildes

    top = tfidf_rank(index, "procesamiento memoria distribuida", n_docs=len(docs))
    assert all(d in got_phrase for d, _ in top[:3]), "ranking TF-IDF incoherente"

    print(f"Documentos: {len(docs):,} | términos en el vocabulario: {len(index):,}")
    print(f"Postings emitidos por Map: {stats['map_output_pairs']:,} | tras Combiner: {stats['shuffled_pairs']:,}")
    print(f"AND('spark memoria'): {len(boolean_and(index, 'spark memoria'))} docs")
    print(f"Frase '{phrase}': {got_phrase[:6]}{'...' if len(got_phrase) > 6 else ''}")
    print("Top-3 TF-IDF:", [(d, round(s, 3)) for d, s in top[:3]])
    print("Ejemplo de lista de postings ('linaje', primeros 3):", index["linaje"]["postings"][:3][0][:2], "...")

    os.makedirs("results", exist_ok=True)
    with open("results/inverted_index.json", "w") as fh:
        json.dump({"n_docs": len(docs), "vocab": len(index), "stats": stats,
                   "df": {t: v["df"] for t, v in sorted(index.items())},
                   "phrase_hits": got_phrase, "top_tfidf": top}, fh, indent=2)
    print("\nOK: todas las aserciones del Índice Invertido se cumplen.")


if __name__ == "__main__":
    main()
