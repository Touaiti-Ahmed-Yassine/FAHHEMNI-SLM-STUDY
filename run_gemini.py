"""
FAHHEMNI SLM Study - Gemini reference experiment

Runs the same 20 French computer-science questions with Gemini and saves
the responses to results/gemini_results.json.

The API key is read locally from .env (GEMINI_API_KEY). Never commit .env.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types


ROOT = Path(__file__).resolve().parent
DATASET_PATH = ROOT / "dataset" / "questions.json"
OUTPUT_PATH = ROOT / "results" / "gemini_results.json"

# Stable Gemini model selected for the reference experiment.
MODEL_NAME = "gemini-3.8-flash"

# Keep the instruction aligned with the pedagogical task used in the
# improved Qwen experiment. The model itself is different.
SYSTEM_PROMPT = """
Tu es un assistant pedagogique specialise en informatique.
Tu reponds en francais a des etudiants.
Donne une reponse correcte, claire et concise.
Utilise des termes techniques precis et ajoute un exemple simple
lorsque cela aide a comprendre.
Si tu ne connais pas la reponse, indique-le clairement.
"""


def main():
    parser = argparse.ArgumentParser(description="Run the FAHHEMNI Gemini reference experiment.")
    parser.add_argument("--limit", type=int, default=0, help="Run only the first N questions (0 = all).")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        print("ERREUR : GEMINI_API_KEY est introuvable.")
        print("Verifie que le fichier .env existe a la racine du projet.")
        sys.exit(1)

    if not DATASET_PATH.exists():
        print(f"ERREUR : dataset introuvable : {DATASET_PATH}")
        sys.exit(1)

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    questions = dataset.get("examples", [])
    if args.limit > 0:
        questions = questions[:args.limit]
    if not questions:
        print("ERREUR : aucune question trouvee dans dataset/questions.json.")
        sys.exit(1)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    client = genai.Client(api_key=api_key)
    results = []

    print(f"Modele : {MODEL_NAME}")
    print(f"Questions : {len(questions)}")
    print("Demarrage de l'experience Gemini...\n")

    for index, item in enumerate(questions, start=1):
        question = item["question"]
        print(f"[{index}/{len(questions)}] {item.get('id', index)} : {question}")

        start_time = time.perf_counter()
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=question,
config=types.GenerateContentConfig(
    system_instruction=SYSTEM_PROMPT,
    max_output_tokens=1024,
    thinking_config=types.ThinkingConfig(
        thinking_level=types.ThinkingLevel.LOW
    )
)
)
            latency = time.perf_counter() - start_time
            prediction = response.text or ""

            result = {
                "id": item.get("id", f"Q{index:02d}"),
                "category": item.get("category", ""),
                "question": question,
                "reference_answer": item.get("reference_answer", ""),
                "source": item.get("source", ""),
                "prediction": prediction,
                "latency_seconds": round(latency, 3),
                "model": MODEL_NAME,
                "status": "success" if prediction.strip() else "empty_response",
            }

            print(f"   Temps : {latency:.2f} s")
            print(f"   Reponse : {prediction[:220].replace(chr(10), ' ')}")

        except Exception as error:
            latency = time.perf_counter() - start_time
            result = {
                "id": item.get("id", f"Q{index:02d}"),
                "category": item.get("category", ""),
                "question": question,
                "reference_answer": item.get("reference_answer", ""),
                "source": item.get("source", ""),
                "prediction": "",
                "latency_seconds": round(latency, 3),
                "model": MODEL_NAME,
                "status": "error",
                "error": str(error),
            }
            print(f"   ERREUR : {error}")

        results.append(result)

        # Save after every question so completed work is not lost if a
        # quota limit or temporary API error interrupts the experiment.
        with OUTPUT_PATH.open("w", encoding="utf-8") as file:
            json.dump(results, file, ensure_ascii=False, indent=2)

        print()

    successful = sum(result["status"] == "success" for result in results)
    successful_latencies = [
        result["latency_seconds"]
        for result in results
        if result["status"] == "success"
    ]
    average_latency = (
        round(sum(successful_latencies) / len(successful_latencies), 3)
        if successful_latencies
        else None
    )

    summary = {
        "model": MODEL_NAME,
        "experiment": "gemini_reference",
        "total_questions": len(questions),
        "successful_questions": successful,
        "failed_questions": len(questions) - successful,
        "average_latency_seconds": average_latency,
        "memory_usage_mb": None,
        "memory_note": (
            "Not measurable locally because Gemini runs on Google's servers."
        ),
    }

    summary_path = ROOT / "results" / "gemini_summary.json"
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    print("=" * 60)
    print("EXPERIENCE TERMINEE")
    print(f"Reponses reussies : {successful}/{len(questions)}")
    print(f"Latence moyenne : {average_latency} s")
    print(f"Resultats : {OUTPUT_PATH.relative_to(ROOT)}")
    print(f"Resume : {summary_path.relative_to(ROOT)}")
    print("Memoire : non mesurable pour une API hebergee.")


if __name__ == "__main__":
    main()
