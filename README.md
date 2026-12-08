# Bangla Public Service Grievance Classification & Priority Detection

A machine learning and NLP project for classifying Bangla public service grievances into service categories (Task A) and detecting urgency/priority levels (Task B) using classical ML models (Character N-gram TF-IDF + Linear SVM, Logistic Regression, Naive Bayes) and `csebuetnlp/banglabert`.

## Notebook
- [`banglapgproject.ipynb`](./banglapgproject.ipynb): Complete end-to-end Kaggle notebook covering data exploration, preprocessing, classical ML baselines, BanglaBERT fine-tuning, label noise error analysis, binary priority reframing, and a combined two-stage prediction pipeline.

## Benchmark Summary

| Task | Best Model | Accuracy | Macro F1 |
| :--- | :--- | :---: | :---: |
| **Task A: Category (6 Classes)** | Linear SVM (char TF-IDF) | **94.44%** | **0.9449** |
| **Task A: Category (Deep Learning)** | BanglaBERT (7 epochs) | 93.77% | 0.9368 |
| **Task B: Severity (3 Classes)** | BanglaBERT (Label Smoothing) | **46.12%** | **0.4410** |
| **Task B: Binary Priority (Urgent vs. Normal)** | BanglaBERT (3 epochs) | **74.59%** | **0.5692** |
| **Combined End-to-End Pipeline (Category + Priority)** | Linear SVM + BanglaBERT | **85.19%** (Overall) / **71.52%** (Exact Match) | — |

## End-to-End Prediction Pipeline
The notebook includes `predict_grievance(text)` (Section 8), which chains:
1. **Stage 1 (Category):** `LinearSVC` with character n-gram TF-IDF (`ngram_range=(3, 5)`, `sublinear_tf=True`).
2. **Stage 2 (Priority):** `BanglaBERT` (`csebuetnlp/banglabert`) binary classifier predicting `Urgent (High)` vs. `Normal (Low/Medium)` using the predicted category + raw grievance text.
