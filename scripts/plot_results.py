import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = "output"

# 1. Load sample scatter & centroids
points_by_cluster = {i: ([], []) for i in range(5)}
with open(f"{OUT_DIR}/sample_scatter.csv", newline="") as f:
    for row in csv.DictReader(f):
        cid = int(row["cluster_id"])
        points_by_cluster[cid][0].append(float(row["konsumsi_kwh"]))
        points_by_cluster[cid][1].append(float(row["beban_puncak_kw"]))

centroids = []
with open(f"{OUT_DIR}/centroids.csv", newline="") as f:
    for row in csv.DictReader(f):
        centroids.append((
            int(row["cluster_id"]),
            float(row["centroid_kwh"]),
            float(row["centroid_kw"]),
            int(row["count"]),
            float(row["pct"]),
        ))

labels_desc = {
    0: "C0: Rumah Tangga Kecil",
    1: "C1: Rumah Tangga Menengah",
    2: "C2: Rumah Tangga Besar",
    3: "C3: Bisnis / UMKM",
    4: "C4: Industri Kecil",
}
colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#6a3d9a"]

fig, ax = plt.subplots(figsize=(10, 6.2), dpi=300)
for cid in range(5):
    xs, ys = points_by_cluster[cid]
    pct = centroids[cid][4]
    ax.scatter(xs, ys, s=6, alpha=0.45, color=colors[cid],
               label=f"{labels_desc[cid]} ({pct:.1f}%)", edgecolors="none")

for cid, ckwh, ckw, _, _ in centroids:
    ax.scatter([ckwh], [ckw], s=180, marker="X", color="black",
               edgecolors="white", linewidths=1.2, zorder=5)

ax.set_title("Segmentasi Profil Konsumsi Energi Listrik (n = 1.000.000, K = 5)\nDistributed PostgreSQL 16 + CUDA Shared Memory (RTX 2050)",
             fontsize=12, fontweight="bold", pad=12)
ax.set_xlabel("Konsumsi Listrik Bulanan (kWh)", fontsize=11)
ax.set_ylabel("Beban Puncak (kW)", fontsize=11)
ax.grid(True, linestyle="--", alpha=0.35)
ax.legend(loc="upper left", markerscale=3, frameon=True, fontsize=9)
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/scatter_smartgrid_clusters.png", dpi=300)
plt.close(fig)

# 2. Load benchmark metrics
modes, h2d, krn, d2h, tot, sp_tot, sp_krn = [], [], [], [], [], [], []
with open(f"{OUT_DIR}/benchmark_metrics.csv", newline="") as f:
    for row in csv.DictReader(f):
        modes.append(row["mode"].replace("_", "\n"))
        h2d.append(float(row["h2d_ms"]))
        krn.append(float(row["kernel_ms"]))
        d2h.append(float(row["d2h_ms"]))
        tot.append(float(row["total_ms"]))
        sp_tot.append(float(row["speedup_total"]))
        sp_krn.append(float(row["speedup_kernel"]))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8), dpi=300)

# Left: stacked runtime
x = range(len(modes))
ax1.bar(x, h2d, label="H2D Transfer", color="#4e79a7")
ax1.bar(x, krn, bottom=h2d, label="Compute / Kernel", color="#f28e2b")
bottom2 = [a + b for a, b in zip(h2d, krn)]
ax1.bar(x, d2h, bottom=bottom2, label="D2H Transfer", color="#59a14f")
for i, val in enumerate(tot):
    ax1.text(i, val + max(tot) * 0.02, f"{val:.1f} ms", ha="center", fontsize=9, fontweight="bold")
ax1.set_xticks(list(x))
ax1.set_xticklabels(modes, fontsize=9)
ax1.set_ylabel("Waktu Eksekusi Total (ms)", fontsize=10)
ax1.set_ylim(0, max(tot) * 1.15)
ax1.set_title("Breakdown Waktu Eksekusi (Lebih Rendah Lebih Baik)", fontsize=11, fontweight="bold")
ax1.grid(axis="y", linestyle="--", alpha=0.35)
ax1.legend(fontsize=8.5)

# Right: speedup comparison
w = 0.36
x_pos = [i for i in x]
b1 = ax2.bar([p - w / 2 for p in x_pos], sp_tot, width=w, label="Speedup Total (incl. transfer)", color="#2c3e50")
b2 = ax2.bar([p + w / 2 for p in x_pos], sp_krn, width=w, label="Speedup Kernel Only", color="#c0392b")
for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + max(sp_krn) * 0.02,
                 f"{h:.1f}x", ha="center", fontsize=8.5, fontweight="bold")
ax2.set_xticks(x_pos)
ax2.set_xticklabels(modes, fontsize=9)
ax2.set_ylabel("Speedup Relatif terhadap CPU Serial (x)", fontsize=10)
ax2.set_ylim(0, max(sp_krn) * 1.15)
ax2.set_title("Perbandingan Speedup (Lebih Tinggi Lebih Baik)", fontsize=11, fontweight="bold")
ax2.grid(axis="y", linestyle="--", alpha=0.35)
ax2.legend(fontsize=8.5)

fig.tight_layout()
fig.savefig(f"{OUT_DIR}/benchmark_speedup.png", dpi=300)
plt.close(fig)
print("[OK] Grafik tersimpan di output/scatter_smartgrid_clusters.png & output/benchmark_speedup.png")
