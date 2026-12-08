import csv
import json
from pathlib import Path
import matplotlib.pyplot as plt

results = Path("results")

experiments = {
    "Baseline": {
        "manual_score": 50.0,
        "token_f1": 0.2518,
        "rouge_l": 0.1994,
        "latency": 9.352,
        "gpu_memory": 1171.45,
        "ram": 3078.05
    },
    "Improved Prompt": {
        "manual_score": 70.0,
        "token_f1": 0.3052,
        "rouge_l": 0.2403,
        "latency": 7.183,
        "gpu_memory": 1182.54,
        "ram": 3066.92
    }
}

# Verification des evaluations manuelles
for name in ["baseline", "improved"]:
    with open(results / f"{name}_evaluation.csv",
              encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    scores = [int(r["manual_score_0_to_2"]) for r in rows]
    assert len(scores) == 20, f"{name}: nombre de questions incorrect"
    assert sum(scores) == (20 if name == "baseline" else 28), \
        f"{name}: score inattendu"

# Tableau CSV comparatif
fields = [
    "experiment", "manual_score_percent", "token_f1",
    "rouge_l", "average_latency_seconds",
    "average_gpu_memory_mb", "cpu_ram_used_mb"
]

with open(results / "comparison_metrics.csv",
          "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

    for name, values in experiments.items():
        writer.writerow({
            "experiment": name,
            "manual_score_percent": values["manual_score"],
            "token_f1": values["token_f1"],
            "rouge_l": values["rouge_l"],
            "average_latency_seconds": values["latency"],
            "average_gpu_memory_mb": values["gpu_memory"],
            "cpu_ram_used_mb": values["ram"]
        })

# Graphique 1 : qualite des reponses
labels = list(experiments.keys())
scores = [experiments[x]["manual_score"] for x in labels]
f1 = [experiments[x]["token_f1"] * 100 for x in labels]
rouge = [experiments[x]["rouge_l"] * 100 for x in labels]

x = range(len(labels))
width = 0.25

plt.figure(figsize=(9, 5))
plt.bar([i - width for i in x], scores, width, label="Score humain (%)")
plt.bar(x, f1, width, label="Token F1 (%)")
plt.bar([i + width for i in x], rouge, width, label="ROUGE-L (%)")
plt.xticks(list(x), labels)
plt.ylabel("Score (%)")
plt.title("Comparaison de la qualité des réponses")
plt.legend()
plt.tight_layout()
plt.savefig(results / "comparison_quality.png", dpi=200)
plt.close()

# Graphique 2 : performances
latencies = [experiments[x]["latency"] for x in labels]
memory = [experiments[x]["gpu_memory"] for x in labels]

fig, ax1 = plt.subplots(figsize=(9, 5))
ax1.bar(labels, latencies, width=0.4, label="Latence moyenne (s)")
ax1.set_ylabel("Latence (secondes)")
ax1.set_title("Comparaison des performances")

ax2 = ax1.twinx()
ax2.plot(labels, memory, marker="o", label="Mémoire GPU (MB)")
ax2.set_ylabel("Mémoire GPU (MB)")

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")

fig.tight_layout()
fig.savefig(results / "comparison_performance.png", dpi=200)
plt.close(fig)

print("Comparaison generee avec succes.")
print("Fichiers crees :")
print("- results/comparison_metrics.csv")
print("- results/comparison_quality.png")
print("- results/comparison_performance.png")
