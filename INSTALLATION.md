# Installation – FAHHEMNI SLM Study

## 1. Prerequisites

- Python 3.11 recommended
- Git
- Internet connection to download the Qwen3-0.6B model
- NVIDIA GPU recommended, but not required

## 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows Git Bash:

```bash
source .venv/Scripts/activate
```

## 3. Install PyTorch

Install the version compatible with your hardware.

Official instructions: https://pytorch.org/get-started/locally/

- For an NVIDIA GPU, select a compatible CUDA version.
- Without an NVIDIA GPU, select the CPU version.

## 4. Install project dependencies

```bash
pip install -r requirements.txt
```

## 5. Launch the notebook

```bash
jupyter notebook notebook/FAHHEMNI_SLM_Study.ipynb
```

Execute the notebook cells from top to bottom.

The notebook uses previously saved experimental results by default. The live model demonstration is disabled by default to avoid loading the model unnecessarily.

## 6. Launch the interactive chat

```bash
python app.py
```

Then open http://127.0.0.1:7860 in your browser.

For the side-by-side prompt comparison:

```bash
python compare_prompts.py
```

Then open http://127.0.0.1:7861 in your browser.

## 7. Model and documentation

Model: https://huggingface.co/Qwen/Qwen3-0.6B

Transformers documentation: https://huggingface.co/docs/transformers
