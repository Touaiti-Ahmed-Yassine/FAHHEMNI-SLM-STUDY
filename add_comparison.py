import json
import csv
import shutil
from pathlib import Path
from datetime import datetime
import nbformat

ROOT = Path(".")
RESULTS = ROOT / "results"
NOTEBOOK = ROOT / "notebook" / "FAHHEMNI_SLM_Study.ipynb"

RESULTS.mkdir(exist_ok=True)

# Comparaison sur les trois questions réussies des deux modèles
questions = [
    {
        "id": "Q01",
        "topic": "Variable en programmation",
        "qwen_latency_seconds": 3.536,
        "qwen_gpu_memory_mb": 1177.78,
        "gemini_latency_seconds": 68.750,
        "qwen_assessment": "Réponse concise et globalement correcte, mais formulation maladroite.",
        "gemini_assessment": "Réponse plus détaillée ; simplification discutable concernant l'adresse mémoire.",
        "qualitative_observation": "Qwen est plus concis ; Gemini développe davantage."
    },
    {
        "id": "Q03",
        "topic": "Boucle for et boucle while",
        "qwen_latency_seconds": 6.851,
        "qwen_gpu_memory_mb": 1192.64,
        "gemini_latency_seconds": 57.403,
        "qwen_assessment": "Explication compréhensible, mais certains passages sur le compteur sont maladroits.",
        "gemini_assessment": "Meilleure distinction entre les deux boucles, avec exemples et avertissement sur les boucles infinies.",
        "qualitative_observation": "Gemini fournit une explication pédagogique plus complète."
    },
    {
        "id": "Q04",
        "topic": "Différence entre liste et tuple",
        "qwen_latency_seconds": 6.112,
        "qwen_gpu_memory_mb": 1188.88,
        "gemini_latency_seconds": 84.852,
        "qwen_assessment": "Explique correctement la mutabilité des listes et l'immuabilité des tuples.",
        "gemini_assessment": "Explication plus détaillée avec syntaxe et opérations ; certaines généralisations méritent des nuances.",
        "qualitative_observation": "Les deux réponses sont globalement correctes ; Gemini est plus détaillé."
    }
]

qwen_latency = sum(x["qwen_latency_seconds"] for x in questions) / len(questions)
qwen_memory = sum(x["qwen_gpu_memory_mb"] for x in questions) / len(questions)
gemini_latency = sum(x["gemini_latency_seconds"] for x in questions) / len(questions)

comparison = {
    "title": "FAHHEMNI SLM Study - Model Comparison",
    "protocol": {
        "task": "French computer science question answering",
        "dataset": "20 questions in the complete study",
        "matched_questions": ["Q01", "Q03", "Q04"],
        "successful_gemini_answers": 3,
        "failed_gemini_requests": 2,
        "failure_reason": "Temporary API 503 UNAVAILABLE errors",
        "comparison_type": "Exploratory comparison"
    },
    "models": {
        "qwen": "Qwen/Qwen3-0.6B",
        "gemini": "Gemini 3.8 Flash"
    },
    "aggregate_metrics": {
        "qwen_average_latency_seconds": round(qwen_latency, 3),
        "qwen_average_gpu_memory_mb": round(qwen_memory, 2),
        "gemini_average_latency_seconds": round(gemini_latency, 3),
        "gemini_local_memory_mb": None,
        "gemini_to_qwen_latency_ratio": round(gemini_latency / qwen_latency, 2),
        "matched_questions_count": 3
    },
    "question_results": questions,
    "limitations": [
        "Only three successfully matched questions were compared.",
        "Two Gemini requests failed temporarily with HTTP 503 errors.",
        "Qwen ran locally while Gemini was accessed through a cloud API.",
        "Network and provider load affect Gemini latency.",
        "Gemini memory usage cannot be measured on the local computer.",
        "Qualitative assessments are manual and exploratory."
    ]
}

json_path = RESULTS / "model_comparison.json"
csv_path = RESULTS / "model_comparison.csv"

json_path.write_text(
    json.dumps(comparison, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "id", "topic",
            "qwen_latency_seconds", "qwen_gpu_memory_mb",
            "gemini_latency_seconds",
            "qwen_assessment", "gemini_assessment",
            "qualitative_observation"
        ]
    )
    writer.writeheader()
    writer.writerows(questions)

print("JSON créé :", json_path)
print("CSV créé :", csv_path)
print("Moyenne Qwen :", round(qwen_latency, 2), "secondes")
print("Moyenne Gemini :", round(gemini_latency, 2), "secondes")
print("Rapport des latences :", round(gemini_latency / qwen_latency, 2), "x")

# Ajouter la comparaison au notebook
if not NOTEBOOK.exists():
    raise FileNotFoundError(f"Notebook introuvable : {NOTEBOOK}")

nb = nbformat.read(NOTEBOOK, as_version=4)
marker = "## 9. Comparaison exploratoire avec Gemini"

if any(marker in cell.source for cell in nb.cells if cell.cell_type == "markdown"):
    print("La section de comparaison existe déjà : notebook inchangé.")
else:
    backup = NOTEBOOK.with_name(
        NOTEBOOK.stem + "_backup_" + datetime.now().strftime("%Y%m%d_%H%M%S") + NOTEBOOK.suffix
    )
    shutil.copy2(NOTEBOOK, backup)

    nb.cells.extend([
        nbformat.v4.new_markdown_cell(
            marker + """

Cette expérience compare Qwen3-0.6B, exécuté localement, avec Gemini 3.8 Flash, utilisé via une API cloud.

La comparaison porte uniquement sur les trois questions pour lesquelles les deux modèles ont fourni une réponse exploitable : Q01, Q03 et Q04.

Les mesures de latence et de mémoire sont présentées séparément. La mémoire locale de Gemini n'est pas disponible.
"""
        ),
        nbformat.v4.new_code_cell(
            """import json
from pathlib import Path
import pandas as pd
from IPython.display import display

comparison_path = Path("../results/model_comparison.json")
csv_path = Path("../results/model_comparison.csv")

comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
metrics = comparison["aggregate_metrics"]

print("Comparaison Qwen3-0.6B / Gemini 3.8 Flash")
print("Questions communes :", metrics["matched_questions_count"])
print("Latence moyenne Qwen :", metrics["qwen_average_latency_seconds"], "s")
print("Latence moyenne Gemini :", metrics["gemini_average_latency_seconds"], "s")
print("Mémoire GPU moyenne Qwen :", metrics["qwen_average_gpu_memory_mb"], "MB")
print("Mémoire locale Gemini : non disponible")
print("Rapport des latences :", metrics["gemini_to_qwen_latency_ratio"], "x")

display(pd.read_csv(csv_path))
"""
        ),
        nbformat.v4.new_markdown_cell(
            """### Analyse des résultats

- **Q01 – Variable :** Qwen fournit une réponse concise et globalement correcte. Gemini donne davantage de détails, mais simplifie excessivement la notion d'adresse mémoire.
- **Q03 – Boucles :** Gemini distingue mieux `for` et `while` et propose des explications plus pédagogiques.
- **Q04 – Liste et tuple :** les deux modèles expliquent correctement la différence de mutabilité ; Gemini donne davantage de détails.

### Limites

Cette comparaison est exploratoire : elle porte sur trois questions communes seulement. Deux requêtes Gemini ont échoué temporairement avec une erreur 503. Les environnements d'exécution sont différents : Qwen fonctionne localement, tandis que Gemini utilise une API cloud. Les temps ne constituent donc pas une comparaison parfaitement contrôlée.

### Conclusion

Dans cette expérience, Qwen présente une latence moyenne plus faible et fonctionne localement avec une consommation mémoire mesurable. Gemini fournit parfois des explications plus détaillées. Ces résultats ne permettent pas de déclarer un vainqueur universel.
"""
        )
    ])

    nbformat.validate(nb)
    nbformat.write(nb, NOTEBOOK)
    print("Section ajoutée au notebook.")
    print("Sauvegarde créée :", backup)

print("Terminé.")
