#!/usr/bin/env python3
"""Make charts/*.png from results/*.json (needs matplotlib)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parent.parent
FILES = [("cloud-x86-vm", "Cloud x86 VM"), ("intel-mini-pc", "Intel mini PC (Win)"), ("apple-m4-mac-mini", "Apple M4 Mac mini")]
SHOW = {"faiss_flat_ip": ("FAISS flat (exact)", "#555555"), "turbovec_4bit": ("turbovec 4-bit", "#d62728"), "turbovec_2bit": ("turbovec 2-bit", "#ff9896"),
        "faiss_pqfastscan_4bit": ("FAISS PQ FastScan 4-bit", "#1f77b4"), "faiss_hnswflat": ("FAISS HNSW (graph)", "#2ca02c")}
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
for ax, (slug, title) in zip(axes, FILES):
    d = json.load(open(R / "results" / f"{slug}.json"))["indexes"]
    for k, (name, c) in SHOW.items():
        v = d[k]
        ax.scatter(v["search_single_p50_ms"], v["recall@10"], s=70, color=c, label=name, zorder=3)
    ax.set_xscale("log"); ax.set_title(title); ax.set_xlabel("single-query latency, p50 (ms, log scale)"); ax.grid(alpha=.3)
axes[0].set_ylabel("recall@10 (higher is better)"); axes[0].set_ylim(0.85, 1.01)
axes[2].legend(loc="lower right", fontsize=8)
fig.suptitle("100k real embeddings (1536-d): recall vs latency. Up and to the left is better.")
fig.tight_layout(); fig.savefig(R / "charts" / "recall_vs_latency.png", dpi=130)

fig, ax = plt.subplots(figsize=(7, 4))
d = json.load(open(R / "results" / "cloud-x86-vm.json"))["indexes"]
names = [SHOW[k][0] for k in SHOW]; sizes = [d[k]["index_file_mb"] for k in SHOW]
b = ax.barh(names, sizes, color=[SHOW[k][1] for k in SHOW]); ax.invert_yaxis()
for r, s in zip(b, sizes): ax.text(s + 8, r.get_y() + r.get_height() / 2, f"{s:.0f} MB", va="center", fontsize=9)
ax.set_xlabel("index size (MB), 99,800 vectors x 1536 dims"); ax.set_xlim(0, 720); ax.set_title("Index size is identical across machines")
fig.tight_layout(); fig.savefig(R / "charts" / "index_size.png", dpi=130)
print("charts ok")
