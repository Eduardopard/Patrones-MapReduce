"""
numerical_summarization.py
==========================
Patrón de Resumen Numérico (Numerical Summarization) en MapReduce:
media y desviación típica por clave SIN violar la propiedad asociativa.

Idea central
------------
La media NO es asociativa:  mean(mean(A), mean(B)) != mean(A ∪ B)  si |A| != |B|.
Por eso el Combiner no puede emitir medias. En su lugar emite un VECTOR DE
ESTADO que sí forma un monoide conmutativo bajo la suma componente a componente:

    s(x)      = (n=1, S=x, Q=x^2)
    s1 ⊕ s2   = (n1+n2, S1+S2, Q1+Q2)          elemento neutro e = (0, 0, 0)

y sólo al final (Reduce) se aplica la función de finalización:

    mu     = S / n
    sigma² = Q/n - mu²         (poblacional)     s² = (Q - S²/n) / (n-1)  (muestral)

Para datos en coma flotante con gran desplazamiento se implementa además el
estado numéricamente estable (n, mean, M2) con la fusión de Chan, Golub y
LeVeque (1983), que también es asociativa y conmutativa.

Ejecución:  python numerical_summarization.py
Todas las aserciones (assert) certifican la coincidencia con la verdad terreno.
"""
from __future__ import annotations

import json
import math
import os
import random
import statistics
from fractions import Fraction
from functools import reduce

from mr_engine import run_job

# ----------------------------------------------------------------------------
# 1. Monoide (n, S, Q): suma parcial, conteo parcial y suma de cuadrados
# ----------------------------------------------------------------------------
IDENTITY = (0, 0, 0)


def lift(x):
    """Inyecta una observación en el espacio de estados."""
    return (1, x, x * x)


def merge(a, b):
    """Operación ⊕ del monoide: suma componente a componente (asociativa y conmutativa)."""
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def finalize(state):
    """Función de finalización: sólo se aplica en el Reducer."""
    n, s, q = state
    mean = Fraction(s, n)                      # exacto para enteros
    var_pop = Fraction(q, n) - mean * mean
    var_smp = (Fraction(q) - Fraction(s * s, n)) / (n - 1) if n > 1 else Fraction(0)
    return {"n": n, "mean": mean, "var_pop": var_pop, "var_smp": var_smp}


# ---------------- Funciones Map / Combine / Reduce ----------------
def mapper(_offset, line):
    """Entrada: línea de log 'servicio,latencia_ms'. Emite (servicio, (1, x, x²))."""
    service, latency = line.split(",")
    yield service, lift(int(latency))


def combiner(service, states):
    """Combiner: agrega estados, NUNCA medias. Firma de salida = firma de entrada."""
    yield service, reduce(merge, states, IDENTITY)


def reducer(service, states):
    total = reduce(merge, states, IDENTITY)
    yield service, finalize(total)


# ---------------- Mapper ingenuo (INCORRECTO) para la contraprueba ----------
def naive_mean_combiner(service, values):
    """Combiner erróneo: emite la media local -> rompe la asociatividad."""
    xs = list(values)
    yield service, Fraction(sum(xs), len(xs))


def naive_mean_reducer(service, means):
    ms = list(means)
    yield service, sum(ms) / len(ms)


def scalar_mapper(_offset, line):
    service, latency = line.split(",")
    yield service, int(latency)


# ----------------------------------------------------------------------------
# 2. Estado estable (n, mean, M2) — fusión de Chan et al. (1983)
# ----------------------------------------------------------------------------
def chan_lift(x):
    return (1, float(x), 0.0)


def chan_merge(a, b):
    na, ma, m2a = a
    nb, mb, m2b = b
    if na == 0:
        return b
    if nb == 0:
        return a
    n = na + nb
    delta = mb - ma
    mean = ma + delta * nb / n
    m2 = m2a + m2b + delta * delta * na * nb / n
    return (n, mean, m2)


def naive_float_var(xs):
    n, s, q = reduce(merge, (lift(float(x)) for x in xs), (0, 0.0, 0.0))
    return q / n - (s / n) ** 2


def chan_var(xs, n_parts=8):
    """Varianza poblacional calculada por particiones y fusionada con chan_merge."""
    parts = [xs[i::n_parts] for i in range(n_parts)]
    partials = [reduce(chan_merge, map(chan_lift, p), (0, 0.0, 0.0)) for p in parts]
    n, _mean, m2 = reduce(chan_merge, partials, (0, 0.0, 0.0))
    return m2 / n


# ----------------------------------------------------------------------------
# 3. Datos sintéticos (semilla fija => reproducible)
# ----------------------------------------------------------------------------
def generate_logs(n_lines=60_000, seed=2026):
    rng = random.Random(seed)
    # Servicios con distribuciones y volúmenes deliberadamente DESIGUALES,
    # condición en la que la media de medias falla.
    profiles = {"auth": (40, 8, 0.50), "search": (120, 35, 0.30),
                "checkout": (300, 90, 0.15), "reports": (900, 250, 0.05)}
    names = list(profiles)
    weights = [profiles[s][2] for s in names]
    lines = []
    for i in range(n_lines):
        svc = rng.choices(names, weights)[0]
        mu, sd, _ = profiles[svc]
        lines.append((i, f"{svc},{max(1, int(rng.gauss(mu, sd)))}"))
    return lines


def ground_truth(lines):
    """Verdad terreno calculada secuencialmente con la librería estándar (aritmética exacta)."""
    by_key: dict[str, list[int]] = {}
    for _, line in lines:
        k, v = line.split(",")
        by_key.setdefault(k, []).append(int(v))
    return {k: {"n": len(v),
                "mean": Fraction(sum(v), len(v)),
                "var_pop": Fraction(statistics.pvariance([Fraction(x) for x in v])),
                "var_smp": Fraction(statistics.variance([Fraction(x) for x in v]))}
            for k, v in by_key.items()}


# ----------------------------------------------------------------------------
# 4. Validación con aserciones
# ----------------------------------------------------------------------------
def main():
    rng = random.Random(7)
    lines = generate_logs()
    truth = ground_truth(lines)
    report = {}

    # (a) Leyes algebraicas del monoide sobre muestras aleatorias
    for _ in range(1_000):
        a, b, c = (lift(rng.randint(0, 10_000)) for _ in range(3))
        assert merge(merge(a, b), c) == merge(a, merge(b, c)), "⊕ no es asociativa"
        assert merge(a, b) == merge(b, a), "⊕ no es conmutativa"
        assert merge(a, IDENTITY) == a, "(0,0,0) no es neutro"

    # (b) Ejecución MapReduce con Combiner: coincidencia EXACTA con la verdad terreno
    stats = {}
    out = run_job(lines, mapper, reducer, combiner=combiner,
                  num_mappers=8, num_reducers=3, stats=stats)
    assert out.keys() == truth.keys()
    for k in truth:
        for field in ("n", "mean", "var_pop", "var_smp"):
            assert out[k][field] == truth[k][field], f"{k}.{field} difiere"
    report["combiner_stats"] = stats
    assert stats["shuffled_pairs"] < stats["map_output_pairs"], "el combiner no redujo el shuffle"

    # (c) Invarianza ante la topología (M mappers, R reducers) y el orden de la entrada
    for m, r in [(1, 1), (3, 2), (16, 5), (64, 7)]:
        shuffled = lines[:]
        rng.shuffle(shuffled)
        alt = run_job(shuffled, mapper, reducer, combiner=combiner,
                      num_mappers=m, num_reducers=r)
        assert alt == out, f"resultado depende de la topología M={m}, R={r}"

    # (d) Contraprueba formal: la media de medias en el combiner es INCORRECTA
    wrong = run_job(lines, scalar_mapper, naive_mean_reducer,
                    combiner=naive_mean_combiner, num_mappers=8, num_reducers=3)
    errors = {k: float(abs(wrong[k] - truth[k]["mean"])) for k in truth}
    assert any(e > 0 for e in errors.values()), "se esperaba un error con media de medias"
    # Ejemplo mínimo del documento: A={1,2,3}, B={10}
    assert Fraction(Fraction(6, 3) + Fraction(10, 1), 2) == 6
    assert Fraction(1 + 2 + 3 + 10, 4) == 4
    report["mean_of_means_abs_error"] = errors

    # (e) Estabilidad numérica en coma flotante con gran desplazamiento
    xs = [1e9 + rng.random() for _ in range(100_000)]
    exact = float(statistics.pvariance([Fraction(x) for x in xs]))
    naive = naive_float_var(xs)
    stable = chan_var(xs)
    rel_naive = abs(naive - exact) / exact
    rel_stable = abs(stable - exact) / exact
    assert rel_stable < 1e-6, "la fusión de Chan debería ser precisa"
    assert rel_naive > rel_stable, "se esperaba cancelación catastrófica en Q/n - mu²"
    # asociatividad (salvo redondeo) de chan_merge
    p = [reduce(chan_merge, map(chan_lift, xs[i::3]), (0, 0.0, 0.0)) for i in range(3)]
    left, right = chan_merge(chan_merge(p[0], p[1]), p[2]), chan_merge(p[0], chan_merge(p[1], p[2]))
    assert left[0] == right[0] and math.isclose(left[2], right[2], rel_tol=1e-9)
    report["stability"] = {"exact_var": exact, "naive_var": naive, "chan_var": stable,
                           "rel_err_naive": rel_naive, "rel_err_chan": rel_stable}

    # ---------- Salida legible ----------
    print("Servicio   n      media(ms)   sigma(ms)   s(ms)")
    for k in sorted(out):
        r = out[k]
        print(f"{k:<9}{r['n']:>6}  {float(r['mean']):>10.3f}  "
              f"{math.sqrt(r['var_pop']):>9.3f}  {math.sqrt(r['var_smp']):>7.3f}")
    print(f"\nPares emitidos por Map: {stats['map_output_pairs']:,} | "
          f"pares transferidos tras Combiner: {stats['shuffled_pairs']:,}")
    print("Error absoluto de 'media de medias' (ms):",
          {k: round(v, 3) for k, v in errors.items()})
    print(f"Varianza con desplazamiento 1e9 -> exacta={exact:.6f} | "
          f"ingenua={naive:.3f} (err.rel {rel_naive:.2e}) | Chan={stable:.6f} (err.rel {rel_stable:.2e})")

    report["results"] = {k: {"n": v["n"], "mean": float(v["mean"]),
                             "sigma": math.sqrt(v["var_pop"]), "s": math.sqrt(v["var_smp"])}
                         for k, v in out.items()}
    os.makedirs("results", exist_ok=True)
    with open("results/numerical_summarization.json", "w") as fh:
        json.dump(report, fh, indent=2)
    print("\nOK: todas las aserciones del Resumen Numérico se cumplen.")


if __name__ == "__main__":
    main()
