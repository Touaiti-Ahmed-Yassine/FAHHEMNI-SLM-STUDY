import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM

# Configuration
MODEL_NAME = "Qwen/Qwen3-0.6B"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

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

print("Chargement du tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("Chargement de FAHHEMNI...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=DTYPE
).to(DEVICE)

model.eval()
print(f"Modele pret sur {DEVICE.upper()} !")


def respond(message, history):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Reprendre les anciens messages de la conversation
    for item in history:
        if isinstance(item, dict) and item.get("role") in ("user", "assistant"):
            messages.append({
                "role": item["role"],
                "content": item["content"]
            })

    messages.append({"role": "user", "content": message})

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )

    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=160,
            do_sample=False
        )

    answer = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    ).strip()

    return answer


# Interface web
demo = gr.ChatInterface(
    fn=respond,
    title="FAHHEMNI — Assistant pédagogique",
    description=(
        "Interface de démonstration de notre étude SLM. "
        "Posez vos questions en informatique à Qwen3-0.6B."
    ),
    chatbot=gr.Chatbot(height=480),
    textbox=gr.Textbox(
        placeholder="Écrivez votre question ici...",
        container=False
    ),
    examples=[
        "Qu'est-ce que la programmation orientée objet ?",
        "Quelle est la différence entre SQL et NoSQL ?",
        "Explique le fonctionnement du protocole TCP.",
        "Qu'est-ce qu'un réseau de neurones ?"
    ]
)

if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860
    )
