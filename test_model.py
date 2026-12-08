import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "Qwen/Qwen3-0.6B"

print("Chargement du tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("Chargement du modele sur GPU...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16
).to("cuda")

question = "Qu'est-ce qu'une base de donnees relationnelle ?"

messages = [
    {
        "role": "system",
        "content": "Tu es FAHHEMNI, un assistant pedagogique. Reponds en francais simplement."
    },
    {
        "role": "user",
        "content": question
    }
]

prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False
)

inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

print("\nQuestion :", question)
print("\nReponse de FAHHEMNI :")

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=150,
        do_sample=False
    )

response = tokenizer.decode(
    outputs[0][inputs["input_ids"].shape[1]:],
    skip_special_tokens=True
)

print(response)
print("\nGPU :", torch.cuda.get_device_name(0))
print("Memoire GPU utilisee :", round(torch.cuda.memory_allocated() / 1024**2), "MB")
