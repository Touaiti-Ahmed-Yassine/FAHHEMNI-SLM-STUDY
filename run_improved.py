import json
import time
import torch
import psutil
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "Qwen/Qwen3-0.6B"
DATASET_PATH = "dataset/questions.json"
OUTPUT_PATH = "results/improved_results.json"

SYSTEM_PROMPT = """
Tu es FAHHEMNI, un assistant pedagogique specialise en informatique.
Tu reponds en francais a des etudiants.

Pour chaque question :
1. Donne une reponse directement liee a la question.
2. Utilise des termes techniques corrects et faciles a comprendre.
3. Sois precis et evite les repetitions.
4. Ajoute un exemple simple lorsque cela aide a comprendre.
5. Si tu ne connais pas la reponse, indique-le clairement.
6. Ne donne aucune information inutile.

Ta reponse doit etre claire, concise et pedagogique.
"""

Path("results").mkdir(exist_ok=True)

print("Chargement du dataset...")
with open(DATASET_PATH, "r", encoding="utf-8") as f:
    dataset = json.load(f)

examples = dataset["examples"]
print("Nombre de questions :", len(examples))

print("\nChargement du tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("Chargement du modele sur GPU...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float16
).to("cuda")

model.eval()
results = []

for i, example in enumerate(examples, start=1):
    question = example["question"]

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question}
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )

    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=160,
            do_sample=False
        )

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    answer = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    ).strip()

    result = {
        "id": example["id"],
        "category": example["category"],
        "question": question,
        "reference_answer": example["reference_answer"],
        "source": example["source"],
        "prediction": answer,
        "latency_seconds": round(elapsed, 3),
        "peak_gpu_memory_mb": round(
            torch.cuda.max_memory_allocated() / 1024**2, 2
        )
    }

    results.append(result)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n[{i}/{len(examples)}] {example['id']}")
    print("Question :", question)
    print("Reponse :", answer)
    print("Temps :", round(elapsed, 3), "secondes")

average_time = sum(r["latency_seconds"] for r in results) / len(results)
average_memory = sum(r["peak_gpu_memory_mb"] for r in results) / len(results)

summary = {
    "model": MODEL_NAME,
    "experiment": "improved_prompt",
    "total_questions": len(results),
    "average_latency_seconds": round(average_time, 3),
    "average_peak_gpu_memory_mb": round(average_memory, 2),
    "gpu": torch.cuda.get_device_name(0),
    "cpu_ram_used_mb": round(
        psutil.Process().memory_info().rss / 1024**2, 2
    )
}

with open("results/improved_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

print("\n========== EXPERIENCE AMELIOREE TERMINEE ==========")
print(json.dumps(summary, ensure_ascii=False, indent=2))
print("\nResultats sauvegardes dans :", OUTPUT_PATH)
