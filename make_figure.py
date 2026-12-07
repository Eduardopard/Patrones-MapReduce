"""Genera results/fig_rendimiento.pdf a partir de results/benchmark.json y de las
cifras publicadas por Zaharia et al. (2012, Fig. 7: regresión logística, 100 GB, 100 nodos)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, INK, MUTED = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 11, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})

bench = {r["pattern"]: r for r in json.load(open("results/benchmark.json"))}
fig, (a, b) = plt.subplots(1, 2, figsize=(5.9, 2.9), gridspec_kw={"wspace": 0.42})

# (a) Zaharia et al. (2012)
groups = ["1.ª iter.", "Posteriores"]
data = {"Hadoop": ([80, 76], BLUE), "HadoopBinMem": ([139, 62], ORANGE), "Spark": ([46, 3], AQUA)}
w = 0.26
for i, (name, (vals, col)) in enumerate(data.items()):
    xs = [g + (i - 1) * (w + 0.02) for g in range(2)]
    bars = a.bar(xs, vals, w, color=col, label=name, zorder=3)
    for x, v in zip(xs, vals):
        a.text(x, v + 3, f"{v}", ha="center", va="bottom", fontsize=11, color=INK)
a.set_xticks(range(2), groups)
a.set_ylabel("s por iteración")
a.set_title("(a) Zaharia et al. (2012)", fontsize=11, color=INK)
a.grid(axis="y", color="#e5e5e5", zorder=0)
a.legend(frameon=False, fontsize=10, loc="upper right", handlelength=1)
a.set_ylim(0, 260); a.set_yticks([0, 50, 100, 150])

# (b) Benchmark local
r = bench["Índice invertido"]
k = list(range(1, len(r["disk_cum"]) + 1))
b.plot(k, r["disk_cum"], color=BLUE, lw=2, marker="o", ms=4, label="Disco")
b.plot(k, r["mem_cum"], color=AQUA, lw=2, marker="s", ms=4, label="Memoria")
b.set_xlabel("Consultas (k)")
b.set_ylabel("s acumulados")
b.set_title("(b) Mi benchmark local", fontsize=11, color=INK)
b.set_xlim(0.5, k[-1] + 0.5); b.set_xticks([2, 4, 6, 8, 10])
b.grid(color="#e5e5e5", zorder=0)
b.legend(frameon=False, fontsize=10, loc="upper left", handlelength=1.5)

fig.savefig("results/fig_rendimiento.pdf", bbox_inches="tight")
fig.savefig("results/fig_rendimiento.png", dpi=200, bbox_inches="tight")
print("figura generada")
