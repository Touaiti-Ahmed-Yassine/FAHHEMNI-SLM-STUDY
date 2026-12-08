import json
import re
import csv
from pathlib import Path
from collections import Counter

INPUT = Path("results/improved_results.json")
OUTPUT = Path("results")

def tokenize(text):
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = text.lower()
    return re.findall(r"\b\w+\b", text, flags=re.UNICODE)

def token_f1(reference, prediction):
    ref = Counter(tokenize(reference))
    pred = Counter(tokenize(prediction))

    if not ref or not pred:
        return 0.0

    common = sum((ref & pred).values())
    precision = common / sum(pred.values())
    recall = common / sum(ref.values())

    if precision + recall == 0:
        return 0.0

    return 2 * precision * recall / (precision + recall)

def lcs_length(a, b):
    previous = [0] * (len(b) + 1)

    for x in a:
        current = [0]
        for j, y in enumerate(b, 1):
            if x == y:
                current.append(previous[j - 1] + 1)
            else:
                current.append(max(previous[j], current[-1]))
        previous = current

    return previous[-1]

def rouge_l(reference, prediction):
    ref = tokenize(reference)
    pred = tokenize(prediction)

    if not ref or not pred:
        return 0.0

    lcs = lcs_length(ref, pred)
    precision = lcs / len(pred)
    recall = lcs / len(ref)

    if precision + recall == 0:
        return 0.0

    return 2 * precision * recall / (precision + recall)

data = json.loads(INPUT.read_text(encoding="utf-8"))

rows = []

for item in data:
    reference = item["reference_answer"]
    prediction = item["prediction"]

    rows.append({
        "id": item["id"],
        "category": item["category"],
        "question": item["question"],
        "reference_answer": reference,
        "prediction": prediction,
        "token_f1": round(token_f1(reference, prediction), 4),
        "rouge_l": round(rouge_l(reference, prediction), 4),
        "manual_score_0_to_2": "",
        "manual_comment": ""
    })

OUTPUT.mkdir(exist_ok=True)

csv_path = OUTPUT / "improved_evaluation.csv"
with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

summary = {
    "model": "Qwen/Qwen3-0.6B",
    "experiment": "improved_prompt",
    "total_questions": len(rows),
    "average_token_f1": round(
        sum(r["token_f1"] for r in rows) / len(rows), 4
    ),
    "average_rouge_l": round(
        sum(r["rouge_l"] for r in rows) / len(rows), 4
    ),
    "note": "Lexical similarity metrics, not factual accuracy."
}

(OUTPUT / "improved_evaluation_summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("\n========== EVALUATION BASELINE ==========")
print("Questions :", summary["total_questions"])
print("Token F1 moyen :", summary["average_token_f1"])
print("ROUGE-L moyen :", summary["average_rouge_l"])
print("\nFichiers créés :")
print(csv_path)
print(OUTPUT / "improved_evaluation_summary.json")
print("\nLes scores humains restent à compléter.")
