import nbformat
from pathlib import Path

cells = [
    nbformat.v4.new_markdown_cell("""# FAHHEMNI – Small Language Model Study

**Modèle :** Qwen3-0.6B  
**Tâche :** Question Answering  
**Domaine :** Informatique  
**Langue :** Français"""),

    nbformat.v4.new_markdown_cell("""## 1. Objectif

Comparer les réponses du modèle avec un prompt initial et un prompt pédagogique amélioré sur 20 questions informatiques."""),

    nbformat.v4.new_code_cell("""import json, random
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

ROOT = Path.cwd()
if not (ROOT / "dataset").exists():
    ROOT = ROOT.parent

DATA = ROOT / "dataset"
RESULTS = ROOT / "results"
print("GPU disponible :", torch.cuda.is_available())
print("Dossier projet :", ROOT)"""),

    nbformat.v4.new_markdown_cell("## 2. Dataset"),

    nbformat.v4.new_code_cell("""with open(DATA / "questions.json", encoding="utf-8") as f:
    dataset = json.load(f)

questions = pd.DataFrame(dataset["examples"])
print("Nombre de questions :", len(questions))
display(questions[["id", "category", "question"]])"""),

    nbformat.v4.new_markdown_cell("## 3. Résultats des générations"),

    nbformat.v4.new_code_cell("""with open(RESULTS / "baseline_results.json", encoding="utf-8") as f:
    baseline = json.load(f)
with open(RESULTS / "improved_results.json", encoding="utf-8") as f:
    improved = json.load(f)

print("Baseline :", len(baseline), "réponses")
print("Prompt amélioré :", len(improved), "réponses")"""),

    nbformat.v4.new_markdown_cell("## 4. Exemple de réponse"),

    nbformat.v4.new_code_cell("""print("Question :", baseline[0]["question"])
print("Référence :", baseline[0]["reference_answer"])
print("Baseline :", baseline[0]["prediction"])
print("Prompt amélioré :", improved[0]["prediction"])"""),

    nbformat.v4.new_markdown_cell("## 5. Évaluation automatique"),

    nbformat.v4.new_code_cell("""with open(RESULTS / "baseline_evaluation_summary.json", encoding="utf-8") as f:
    b_auto = json.load(f)
with open(RESULTS / "improved_evaluation_summary.json", encoding="utf-8") as f:
    i_auto = json.load(f)

display(pd.DataFrame([
    {"Expérience": "Baseline", "Token F1": b_auto["average_token_f1"], "ROUGE-L": b_auto["average_rouge_l"]},
    {"Expérience": "Prompt amélioré", "Token F1": i_auto["average_token_f1"], "ROUGE-L": i_auto["average_rouge_l"]}
]))"""),

    nbformat.v4.new_markdown_cell("## 6. Évaluation humaine"),

    nbformat.v4.new_code_cell("""b_eval = pd.read_csv(RESULTS / "baseline_evaluation.csv")
i_eval = pd.read_csv(RESULTS / "improved_evaluation.csv")

b_score = b_eval["manual_score_0_to_2"].sum()
i_score = i_eval["manual_score_0_to_2"].sum()

print("Baseline :", b_score, "/ 40")
print("Prompt amélioré :", i_score, "/ 40")"""),

    nbformat.v4.new_markdown_cell("## 7. Comparaison des performances"),

    nbformat.v4.new_code_cell("""with open(RESULTS / "baseline_summary.json", encoding="utf-8") as f:
    b_perf = json.load(f)
with open(RESULTS / "improved_summary.json", encoding="utf-8") as f:
    i_perf = json.load(f)

comparison = pd.DataFrame([
    {"Expérience": "Baseline", "Score humain (%)": b_score / 40 * 100,
     "Latence (s)": b_perf["average_latency_seconds"],
     "GPU (MB)": b_perf["average_peak_gpu_memory_mb"]},
    {"Expérience": "Prompt amélioré", "Score humain (%)": i_score / 40 * 100,
     "Latence (s)": i_perf["average_latency_seconds"],
     "GPU (MB)": i_perf["average_peak_gpu_memory_mb"]}
])
display(comparison)"""),

    nbformat.v4.new_markdown_cell("## 8. Visualisation"),

    nbformat.v4.new_code_cell("""comparison.plot(
    x="Expérience", y="Score humain (%)",
    kind="bar", legend=False, figsize=(7, 4)
)
plt.title("Comparaison du score humain")
plt.ylabel("Score (%)")
plt.ylim(0, 100)
plt.show()"""),

    nbformat.v4.new_markdown_cell("""## 9. Conclusion et limites

Le score humain passe de **50 % à 70 %**, soit un gain de 20 points. Token F1 passe de 0,2518 à 0,3052 et ROUGE-L de 0,1994 à 0,2403.

La latence observée passe de 9,352 s à 7,183 s. Cette différence peut toutefois dépendre de l'échauffement du GPU et du cache.

L'étude reste préliminaire : 20 questions, un seul modèle et une évaluation humaine. Les métriques lexicales ne garantissent pas l'exactitude factuelle.

## Références

- Modèle : [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)
- Licence : Apache 2.0
- Dataset : questions informatiques du projet FAHHEMNI
- Les résultats analysés sont pré-calculés et stockés dans le dossier results.""")
]

notebook = nbformat.v4.new_notebook(cells=cells)
notebook.metadata["kernelspec"] = {
    "display_name": "Python 3",
    "language": "python",
    "name": "python3"
}

output = Path("notebook/FAHHEMNI_SLM_Study.ipynb")
output.parent.mkdir(exist_ok=True)
nbformat.write(notebook, output)

print("Notebook créé :", output)
print("Nombre de cellules :", len(cells))
