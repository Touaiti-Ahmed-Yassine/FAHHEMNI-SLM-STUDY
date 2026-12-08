# FAHHEMNI – Small Language Model Study

## 1. Présentation

Ce projet étudie les capacités d'un Small Language Model (SLM) pour une tâche de question-réponse (*Question Answering*) en informatique.

Le modèle **Qwen3-0.6B** est évalué sur un jeu de données de 20 questions en français. Le projet s'inscrit dans le contexte de **FAHHEMNI**, un assistant pédagogique conçu pour accompagner les étudiants dans leur apprentissage.

### Problématique

Un petit modèle de langage peut-il fournir des réponses suffisamment pertinentes pour une tâche précise, tout en utilisant des ressources informatiques limitées ?

## 2. Objectifs

- Comprendre les caractéristiques des Small Language Models.
- Exécuter un modèle de langage localement.
- Évaluer ses réponses sur un dataset de questions informatiques.
- Comparer un prompt initial avec un prompt pédagogique amélioré.
- Mesurer la qualité des réponses, le temps d'exécution et l'utilisation de la mémoire.
- Analyser les avantages et les limites du modèle.

## 3. Technologies utilisées

| Technologie | Utilisation |
|---|---|
| Python | Développement des expériences |
| PyTorch | Exécution du modèle |
| Hugging Face Transformers | Chargement de Qwen3-0.6B |
| Pandas / NumPy | Analyse des résultats |
| Matplotlib | Visualisation des résultats |
| Jupyter Notebook | Analyse et présentation reproductible |
| VS Code | Environnement de développement |

## 4. Modèle étudié

| Élément | Valeur |
|---|---|
| Modèle | Qwen3-0.6B |
| Identifiant Hugging Face | `Qwen/Qwen3-0.6B` |
| Taille | Environ 0,6 milliard de paramètres |
| Licence | Apache 2.0 |
| Exécution | Locale sur GPU NVIDIA |
| Bibliothèque | Hugging Face Transformers |

Le checkpoint Hugging Face utilisé dans cette étude est distinct du fichier LiteRT-LM utilisé dans l'application Android FAHHEMNI.

## 5. Dataset

Le dataset est disponible dans `dataset/questions.json`.

Il contient **20 questions en français**, réparties équitablement entre cinq catégories :

| Catégorie | Nombre de questions |
|---|---:|
| Programmation | 4 |
| Bases de données | 4 |
| Réseaux | 4 |
| Systèmes d'exploitation | 4 |
| Intelligence artificielle | 4 |
| **Total** | **20** |

Chaque exemple contient un identifiant, une catégorie, une question, une réponse de référence et une source documentaire.

## 6. Protocole expérimental

Deux expériences ont été réalisées avec le même modèle et le même dataset.

### Expérience 1 — Baseline

Le modèle utilise un prompt système simple :

> Tu es un assistant pedagogique.

### Expérience 2 — Prompt amélioré

Le modèle reçoit des instructions pédagogiques plus détaillées. Il doit répondre directement à la question, utiliser des termes techniques corrects et accessibles, éviter les répétitions, ajouter un exemple lorsque cela est utile et signaler clairement lorsqu'il ne connaît pas la réponse.

Le modèle et le dataset sont identiques dans les deux expériences afin de comparer l'effet du changement de prompt.

## 7. Méthodes d'évaluation

### Qualité des réponses

- **Token F1** : mesure le chevauchement lexical entre la réponse générée et la réponse de référence.
- **ROUGE-L** : mesure une similarité fondée sur la plus longue sous-séquence commune.
- **Évaluation humaine** : chaque réponse est notée de 0 à 2.

Les métriques lexicales ne mesurent pas directement l'exactitude factuelle ou la qualité pédagogique.

### Performance

- Latence moyenne de génération.
- Mémoire GPU maximale mesurée.
- Utilisation de la RAM système.

## 8. Résultats

### Qualité des réponses

| Indicateur | Baseline | Prompt amélioré |
|---|---:|---:|
| Score humain | 50 % | 70 % |
| Token F1 | 0.2518 | 0.3052 |
| ROUGE-L | 0.1994 | 0.2403 |

### Performance

| Indicateur | Baseline | Prompt amélioré |
|---|---:|---:|
| Latence moyenne | 9.352 s | 7.183 s |
| Mémoire GPU moyenne maximale | 1171.45 MB | 1182.54 MB |
| RAM système utilisée | 3078.05 MB | 3066.92 MB |

### Interprétation

Le prompt amélioré obtient un score humain de **70 %**, contre **50 %** pour la baseline, soit une progression de 20 points de pourcentage. Les scores Token F1 et ROUGE-L progressent également.

La latence mesurée diminue entre les deux expériences. Cette différence ne peut toutefois pas être attribuée uniquement au prompt : l'échauffement du GPU, les effets de cache et les conditions d'exécution peuvent influencer les mesures.

Ces résultats sont préliminaires. Ils reposent sur 20 questions et un seul modèle ; ils ne permettent donc pas de généraliser les conclusions à tous les SLM ni à tous les domaines.

## 9. Structure du dépôt

```text
FAHHEMNI-SLM-STUDY/
├── dataset/
│   └── questions.json
├── notebook/
│   └── FAHHEMNI_SLM_Study.ipynb
├── results/
│   ├── baseline_results.json
│   ├── baseline_summary.json
│   ├── baseline_evaluation.csv
│   ├── baseline_evaluation_summary.json
│   ├── improved_results.json
│   ├── improved_summary.json
│   ├── improved_evaluation.csv
│   ├── improved_evaluation_summary.json
│   ├── comparison_metrics.csv
│   ├── comparison_performance.png
│   └── comparison_quality.png
├── test_model.py
├── run_baseline.py
├── run_improved.py
├── evaluate_baseline.py
├── evaluate_improved.py
├── compare_experiments.py
├── create_notebook.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 10. Installation

### Prérequis

- Python 3.11 ou une version compatible.
- Git.
- Un GPU NVIDIA est recommandé pour reproduire les mesures de performance.

### Cloner le dépôt

```bash
git clone https://github.com/Touaiti-Ahmed-Yassine/FAHHEMNI-SLM-STUDY.git
cd FAHHEMNI-SLM-STUDY
```

### Créer et activer un environnement virtuel

```bash
python -m venv .venv
```

Sous Windows avec Git Bash :

```bash
source .venv/Scripts/activate
```

### Installer les dépendances

```bash
pip install -r requirements.txt
```

PyTorch doit être installé séparément selon le système et la configuration CPU/GPU : https://pytorch.org/get-started/locally/

## 11. Exécution

Pour tester le chargement du modèle :

```bash
python test_model.py
```

Pour lancer les expériences et leurs évaluations :

```bash
python run_baseline.py
python evaluate_baseline.py

python run_improved.py
python evaluate_improved.py

python compare_experiments.py
```

Les résultats sont enregistrés dans le dossier `results/`.

Pour consulter le notebook :

```bash
jupyter notebook
```

Ouvrir ensuite `notebook/FAHHEMNI_SLM_Study.ipynb`. Le notebook charge et analyse les résultats sauvegardés ; les scripts Python permettent de relancer les expériences.

## 12. Limites et perspectives

- Le dataset est limité à 20 questions.
- Un seul modèle est étudié.
- L'évaluation humaine comporte une part de subjectivité.
- Les métriques lexicales ne garantissent pas la véracité des réponses.
- Les mesures de performance dépendent du matériel et des conditions d'exécution.

Pour prolonger l'étude, il serait pertinent d'élargir le dataset, de faire évaluer les réponses par plusieurs personnes et de comparer plusieurs modèles dans des conditions identiques.

## 13. Références

- Qwen3-0.6B : https://huggingface.co/Qwen/Qwen3-0.6B
- Documentation Transformers : https://huggingface.co/docs/transformers
- Documentation PyTorch : https://pytorch.org/docs/
- Jupyter : https://jupyter.org/

---

**Projet académique — Small Language Models (SLM)**  
**Application étudiée : FAHHEMNI**  
**Dépôt GitHub :** https://github.com/Touaiti-Ahmed-Yassine/FAHHEMNI-SLM-STUDY
