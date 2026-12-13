<div align="center">
  <!-- Animated Wave Header Banner -->
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f172a,50:1e3a8a,100:2563eb&height=210&section=header&text=Bangla%20Grievance%20Classification&fontSize=42&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=Hybrid%20Two-Stage%20Linear%20SVM%20%2B%20BanglaBERT%20NLP%20Pipeline&descAlignY=62&descSize=18" width="100%" alt="Header Banner" />

  <!-- Animated Typing Subtitle -->
  <a href="https://github.com/pranta2003/Service-Grievance-Classification">
    <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=18&duration=3000&pause=1000&color=2563EB&center=true&vCenter=true&width=780&lines=Stage+1%3A+Linear+SVM+(Char+N-grams+3-5)+%E2%80%94+94.44%25+Accuracy;Stage+2%3A+BanglaBERT+Binary+Priority+%E2%80%94+74.59%25+Accuracy;Data-Centric+Audit%3A+84+Noisy+Labels+Detected+via+5-Fold+CV;End-to-End+Combined+Pipeline+%E2%80%94+85.19%25+Overall+Accuracy" alt="Typing SVG" />
  </a>

  <br/>

  <!-- Tech Stack & Research Badges -->
  <p>
    <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
    <img src="https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
    <img src="https://img.shields.io/badge/HuggingFace-Transformers%204.38%2B-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Transformers" />
    <img src="https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Scikit-Learn" />
    <img src="https://img.shields.io/badge/Model-BanglaBERT-1E3A8A?style=for-the-badge" alt="BanglaBERT" />
    <img src="https://img.shields.io/badge/Platform-Kaggle%20GPU-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white" alt="Kaggle" />
  </p>
</div>

---

## Abstract

Public service institutions in Bangladesh process thousands of citizen grievances daily in Bangla across **Healthcare, Road & Transport, Food, Water, Waste, and Electricity**. Manual triage creates critical delays, while Bangla's rich morphological inflections, informal spelling variations, and subjective human urgency annotations degrade standard English-centric NLP baselines.

This repository presents a **leakage-free, two-stage hybrid NLP pipeline** evaluated on the cleaned **BanglaPSG** corpus (**5,211** grievances):

1. **Stage 1 — Department Classification (6 Classes):** Switching from word-level TF-IDF (`70.66%`) to word-boundary **Character N-grams (3–5)** with sublinear TF scaling boosts **Linear SVM** to **94.44% Accuracy** (`0.9449` Macro F1), outperforming fine-tuned `csebuetnlp/banglabert` (`93.58%`) at a fraction of the compute cost.
2. **Stage 2 — Data-Centric Priority Detection:** When 3-class severity models stalled at `45.54%`, 5-fold out-of-fold confident disagreement analysis uncovered **84 high-confidence noisy annotations** caused by subjective overlap between *Low* and *Medium* labels. Reframing Task B into **Binary Priority Detection** (*Urgent* vs. *Normal*) with **Label Smoothing (`0.1`)** lifted **BanglaBERT** to **74.59% Accuracy** (`0.5692` Macro F1).
3. **End-to-End Evaluation:** Chaining Stage 1's predicted department into Stage 2 on a shared held-out test split achieves **85.19% Overall Combined Accuracy** and **71.52% Exact Match Accuracy**.

---

## System Architecture

```mermaid
flowchart LR
    A["Raw Bangla Grievance<br/>(Unseen Citizen Text)"] --> B["Stream 1: Clean_Text<br/>Unicode Filter [\\u0980-\\u09FF]"]
    B --> C["Stage 1: Linear SVM<br/>Char N-grams (3-5) + Sublinear TF<br/>95.97% Acc"]
    C --> D["Context Fusion<br/>Predicted Dept + Raw Text<br/>(Preserves !, ?, ।)"]
    A --> D
    D --> E["Stage 2: BanglaBERT<br/>csebuetnlp/banglabert<br/>Label Smoothing = 0.1<br/>74.40% Acc"]
    E --> F["Final Triage Output<br/>Department + Urgent/Normal<br/>+ Softmax Confidence %"]

    style C fill:#1e3a8a,stroke:#0f172a,color:#ffffff
    style E fill:#d97706,stroke:#0f172a,color:#ffffff
    style F fill:#059669,stroke:#0f172a,color:#ffffff
```

---

## Key Research Findings

* **Morphological Feature Engineering Beats Heavy Transformers on Routing:** Standard word TF-IDF fragments Bangla suffixes (e.g., `হাসপাতাল` vs. `হাসপাতালগুলো`) and phonetic typos (`রুগি` vs. `রোগী`). Character N-grams (`char_wb`, 3–5) delivered a **+23.78%** accuracy jump and trained in `<2s` on CPU.
* **Macro F1 Exposes the Naive Bayes Class-Prior Trap:** On 3-class severity, Multinomial Naive Bayes achieved the highest classical accuracy (`42.95%`) by exploiting the dominant `Medium` prior (`~42%`), causing its **Macro F1 to collapse to `0.2331`**.
* **Data-Centric Auditing Over Blind Model Tuning:** 5-fold `cross_val_predict` (`Confidence > 0.65`) isolated **84 mislabeled rows** (e.g., contaminated drinking water causing illness labeled *Medium*; adulterated oil making citizens sick labeled *Low*), scientifically justifying the Binary Priority reframing (`+29.05%` accuracy gain).

---

## Experimental Benchmarks

All experiments were conducted using an **80% / 20% stratified train-test split** (`random_state=42`).

### Task A: 6-Class Category Classification

| Model & Feature Representation | Test Accuracy | Macro F1 | Compute |
| :--- | :---: | :---: | :---: |
| Naive Bayes (Word TF-IDF, max 5,000) | 67.98% | 0.6586 | CPU (`<1s`) |
| Linear SVM (Word TF-IDF, max 5,000) | 70.66% | 0.7010 | CPU (`<1s`) |
| Logistic Regression (Word TF-IDF, max 5,000) | 70.85% | 0.7057 | CPU (`<1s`) |
| Naive Bayes (Char N-grams 3–5, sublinear TF) | 89.36% | 0.8904 | CPU (`<1s`) |
| Logistic Regression (Char N-grams 3–5, sublinear TF) | 93.10% | 0.9317 | CPU (`<2s`) |
| BanglaBERT (`csebuetnlp/banglabert`, 7 epochs, peak Ep 4–5) | 93.58% | 0.9360 | GPU (`~7m`) |
| **Linear SVM (Char N-grams 3–5, sublinear TF)** | **94.44%** | **0.9449** | **CPU (`<2s`)** |

### Task B: 3-Class Severity vs. Binary Priority Detection

| Task Formulation | Model | Test Accuracy | Macro F1 |
| :--- | :--- | :---: | :---: |
| 3-Class Severity | Naive Bayes (Char 3–5) *(Prior Trap)* | 42.95% | 0.2331 |
| 3-Class Severity | Linear SVM (Char 3–5) | 41.42% | 0.4001 |
| 3-Class Severity | Logistic Regression (Char 3–5) | 42.38% | 0.3937 |
| 3-Class Severity | BanglaBERT (Label Smoothing `0.1`, 3 epochs) | 45.54% | 0.4298 |
| Binary Priority | Logistic Regression (Char 3–5) | 73.73% | 0.4837 |
| Binary Priority | Linear SVM (Char 3–5) | 70.95% | 0.5644 |
| **Binary Priority** | **BanglaBERT (Label Smoothing `0.1`, 3 epochs)** | **74.59%** | **0.5692** |

### End-to-End Combined Pipeline (Zero Data Leakage)

Evaluated on the exact same held-out `test_idx` split, where Stage 2 receives Stage 1's *predicted* categories:

| Pipeline Metric | Score |
| :--- | :---: |
| **Stage 1:** Category Accuracy (Linear SVM) | **95.97%** |
| **Stage 2:** Priority Accuracy from Predicted Category (BanglaBERT) | **74.40%** |
| **Overall Combined Accuracy** (Mean of Stage 1 & Stage 2) | **85.19%** |
| **Exact Match Accuracy** (Both Category & Priority Correct Simultaneously) | **71.52%** |

---

## Technology Stack & Versions

| Category | Library / Tool | Version | Role in Pipeline |
| :--- | :--- | :---: | :--- |
| **Language** | Python | `3.10+` | Core implementation |
| **Deep Learning** | PyTorch | `2.1+` | GPU tensor execution & custom `Dataset` |
| **Pre-trained NLP** | Hugging Face `transformers` | `4.38+` | `csebuetnlp/banglabert` (`AutoTokenizer`, `Trainer`) |
| **Classical ML** | `scikit-learn` | `1.4+` | `TfidfVectorizer`, `LinearSVC`, `LogisticRegression`, `cross_val_predict` |
| **Data Processing** | `pandas` / `numpy` / `openpyxl` | `2.1+` / `1.26+` | Excel ingestion, deduplication, label encoding |
| **Visualization** | `matplotlib` / `seaborn` | `3.8+` / `0.13+` | Confusion matrix & distribution plots |
| **Environment** | Kaggle Notebooks (T4 / P100 GPU) | — | Reproducible notebook execution (`banglapgproject.ipynb`) |

---

## Repository Structure & Quick Start

```text
Service-Grievance-Classification/
├── banglapgproject.ipynb    # Complete end-to-end notebook (EDA, ML, BanglaBERT, Error Analysis, Pipeline)
└── README.md                # Project documentation & benchmarks
```

### Reproducibility

```bash
# 1. Clone the repository
git clone https://github.com/pranta2003/Service-Grievance-Classification.git
cd Service-Grievance-Classification

# 2. Install core dependencies
pip install torch>=2.1.0 transformers>=4.38.0 scikit-learn>=1.4.0 pandas>=2.1.0 numpy>=1.26.0 matplotlib>=3.8.0 seaborn>=0.13.0 openpyxl

# 3. Open banglapgproject.ipynb in Kaggle (GPU T4/P100 recommended) or JupyterLab
```

---

## Citation

If you reference this methodology or benchmark in academic work, please cite:

```bibtex
@misc{pandit2026banglagrievance,
  author       = {Pandit, Pranta Kumer and Hassan, Mehedi and Rana, MD. Jewel},
  title        = {Bangla Public Service Grievance Classification and Priority Detection: A Hybrid Two-Stage Machine Learning and BanglaBERT Pipeline},
  year         = {2026},
  institution  = {Bangladesh University of Business and Technology (BUBT)},
  howpublished = {\url{https://github.com/pranta2003/Service-Grievance-Classification}}
}
```

---

## Authors & Supervision

* **Pranta Kumer Pandit** (`20234103390`) — Lead Developer & ML/NLP Pipeline
* **Mehedi Hassan** (`20234103384`) — Data Engineering & Experimental Evaluation
* **MD. Jewel Rana** (`20234103363`) — Error Analysis & Documentation
* **Supervisor:** **Ashfia Jannat Keya**, Lecturer, Department of Computer Science & Engineering, Bangladesh University of Business and Technology (BUBT)

<div align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:2563eb,50:1e3a8a,100:0f172a&height=100&section=footer" width="100%" alt="Footer Banner" />
</div>
