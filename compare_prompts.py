import time
import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "Qwen/Qwen3-0.6B"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

# PROMPT 1 : BASELINE
BASELINE_PROMPT = "Tu es un assistant pedagogique."

# PROMPT 2 : IMPROVED
IMPROVED_PROMPT = """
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

print("Chargement du tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("Chargement du modele...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=DTYPE
).to(DEVICE)

model.eval()
print("Modele pret !")


def generate_answer(question, system_prompt):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question}
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )

    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)

    start = time.perf_counter()

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=160,
            do_sample=False
        )

    if DEVICE == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    answer = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    ).strip()

    return answer, elapsed


def compare(question):
    if not question.strip():
        return "Veuillez saisir une question.", "", ""

    baseline_answer, baseline_time = generate_answer(
        question, BASELINE_PROMPT
    )

    improved_answer, improved_time = generate_answer(
        question, IMPROVED_PROMPT
    )

    baseline_info = f"Temps de generation : {baseline_time:.2f} secondes"
    improved_info = f"Temps de generation : {improved_time:.2f} secondes"

    return (
        baseline_answer,
        improved_answer,
        f"**Baseline :** {baseline_info}\n\n**Improved :** {improved_info}"
    )


with gr.Blocks(title="FAHHEMNI - Prompt Comparison") as demo:

    gr.Markdown("""
    # FAHHEMNI — Comparaison des prompts

    Posez une seule question et observez comment le même modèle
    Qwen3-0.6B répond avec deux instructions différentes.
    """)

    question = gr.Textbox(
        label="Votre question",
        placeholder="Exemple : Quelle est la différence entre SQL et NoSQL ?",
        lines=3
    )

    compare_button = gr.Button(
        "Comparer les deux prompts",
        variant="primary"
    )

    with gr.Row():
        with gr.Column():
            gr.Markdown("### 1. BASELINE PROMPT")
            gr.Markdown("*Tu es un assistant pedagogique.*")
            baseline_output = gr.Textbox(
                label="Réponse Baseline",
                lines=12,
                interactive=False
            )

        with gr.Column():
            gr.Markdown("### 2. IMPROVED PROMPT")
            gr.Markdown("*Prompt pédagogique détaillé de FAHHEMNI.*")
            improved_output = gr.Textbox(
                label="Réponse Improved",
                lines=12,
                interactive=False
            )

    timing_output = gr.Markdown()

    gr.Examples(
        examples=[
            ["Quelle est la différence entre SQL et NoSQL ?"],
            ["Explique le fonctionnement du protocole TCP."],
            ["Quelle est la différence entre Machine Learning et Deep Learning ?"],
            ["Explique la programmation orientée objet avec un exemple."]
        ],
        inputs=question
    )

    compare_button.click(
        fn=compare,
        inputs=question,
        outputs=[
            baseline_output,
            improved_output,
            timing_output
        ]
    )

if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7861
    )
