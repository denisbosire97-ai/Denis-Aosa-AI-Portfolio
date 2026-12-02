# NewsBot Intelligence System 2.0 — ITAI-2373 Final Capstone

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/denisbosire97-ai/Denis-Aosa-AI-Portfolio/blob/main/ITAI2373-NewsBot-Final/notebooks/07_System_Integration.ipynb)

- **Author:** Denis Aosa (`denisbosire97-ai`) — Individual Capstone Submission
- **Course:** ITAI-2373: Natural Language Processing (Fall 2026) | **Instructor:** Prof. Sridhar Ganti | Houston Community College
- **Portfolio Path:** [`denisbosire97-ai/Denis-Aosa-AI-Portfolio/ITAI2373-NewsBot-Final`](https://github.com/denisbosire97-ai/Denis-Aosa-AI-Portfolio/tree/main/ITAI2373-NewsBot-Final)

---

## Executive Overview

**NewsBot Intelligence System 2.0** upgrades the Midterm NewsBot baseline into a modular, multilingual, conversational media-intelligence platform integrating **Modules 1–12** plus **both Bonus Extensions** (Flask/Streamlit Web Application Frontend + Transformer Embeddings & Epistemic Media-Bias Detection). Executed and verified end-to-end in **Google Colab Pro** across **1,200 balanced BBC News articles** and a **5-language global wire suite (`EN`, `ES`, `FR`, `DE`, `SW`)**, all **12 automated unit and integration tests pass (`12/12 OK`)**.

---

## Empirical Benchmark Results (Executed in Google Colab Pro)

### 1. Module A — Multi-Model & Calibrated Ensemble Classification (`960` Train / `240` Test)

| Model | Held-Out Test Accuracy | Macro Precision | Macro Recall | Macro F1 | 5-Fold CV Mean ± Std |
|---|---:|---:|---:|---:|---:|
| **Calibrated Linear SVC (`CalibratedClassifierCV`)** | **99.17%** | **0.9918** | **0.9917** | **0.9917** | **96.88% ± 1.04%** |
| **NewsBot 2.0 Soft-Voting Ensemble** | **98.75%** | **0.9882** | **0.9875** | **0.9875** | **96.67% ± 0.71%** |
| Multinomial Naive Bayes (`alpha=0.3`) | 98.33% | 0.9835 | 0.9833 | 0.9833 | 96.35% ± 0.66% |
| Logistic Regression (`C=2.0`) | 98.33% | 0.9836 | 0.9833 | 0.9833 | 95.63% ± 0.42% |

*(Upgrades Midterm test accuracy from `97.08%` -> `98.75%` ensemble / `99.17%` calibrated linear SVC via sublinear uni/bigram `6,000`-feature TF-IDF + calibrated soft voting.)*

### 2. Cross-Module Capstone Metrics

| Subsystem | Empirical Metric (Google Colab Pro) |
|---|---|
| **Topic Modeling (`10` Topics)** | **NMF:** `97.50%` Topic Diversity, `-1.211` UMass Coherence | **LDA:** `80.00%` Diversity, `-1.222` Coherence |
| **Temporal Sentiment & Anomalies** | Corpus Mean VADER Compound `+0.4035` | **`4` monthly anomalies** detected (`|z| >= 1.5`) |
| **Entity Knowledge Graph (`300` docs)** | **`1,198` entity nodes**, **`1,068` relational edges**, **`1,169` SVO triples** (Top hub: `britain` `0.0326`) |
| **Dense Neural Semantic Search** | `SentenceTransformer(all-MiniLM-L6-v2, 384-d)` + automatic TF-IDF co-occurrence query expansion |
| **Extractive Summarization (`N=100`)** | **ROUGE-1: `0.609`** | **ROUGE-2: `0.538`** | **ROUGE-L: `0.580`** | Mean Compression: **`23.1%`** |
| **Multilingual Suite (`EN, ES, FR, DE, SW`)** | **`100.0%` Language ID Accuracy** (`1.000` mean confidence) | **`0.880`** mean NMT quality score |
| **Automated Validation Suite** | **`12 / 12` Unit & Integration Tests Passed (`0.456s`)** |

---

## Repository Structure

```text
ITAI2373-NewsBot-Final/
├── README.md
├── requirements.txt
├── app.py                              # Bonus (+30 pts): Flask REST + Web UI
├── streamlit_app.py                    # Bonus (+30 pts): Streamlit Dashboard
├── templates/dashboard.html
├── config/                             # settings.py, api_keys_template.txt
├── src/
│   ├── data_processing/                # text_preprocessor.py, feature_extractor.py, data_validator.py
│   ├── analysis/                       # classifier.py, topic_modeler.py, sentiment_analyzer.py, ner_extractor.py
│   ├── language_models/                # summarizer.py, embeddings.py, generator.py (Framing/Bias Bonus)
│   ├── multilingual/                   # language_detector.py, translator.py, cross_lingual_analyzer.py
│   ├── conversation/                   # intent_classifier.py, query_processor.py, response_generator.py
│   └── utils/                          # evaluation.py, export.py, visualization.py
├── notebooks/                          # 01_Data_Exploration.ipynb .. 07_System_Integration.ipynb
├── tests/                              # test_preprocessing.py, test_classification.py, test_topic_modeling.py, test_integration.py
├── docs/                               # technical_documentation.md, api_reference.md, user_guide.md, deployment_guide.md, individual_contributions.md
└── reports/                            # Executive Summary, Technical Documentation, Reflective Journal, & Presentation Slides
```
