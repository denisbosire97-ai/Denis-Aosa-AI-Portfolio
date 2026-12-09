# 🛡️ NetOps Sentinel AI — Multi-Agent Network Incident Triage & RAG Runbook Platform

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/denisbosire97-ai/Denis-Aosa-AI-Portfolio/blob/main/ITAI2372-NetOps-Sentinel-AI/NetOps_Sentinel_AI_Demo.ipynb)

- **Author:** Denis Aosa (`denisbosire97-ai`)
- **Course:** ITAI-2372: Artificial Intelligence Applications (Fall 2026) | **Instructor:** Prof. Srikanth Bhakthan | Houston Community College
- **Repository URL:** [`denisbosire97-ai/Denis-Aosa-AI-Portfolio/ITAI2372-NetOps-Sentinel-AI`](https://github.com/denisbosire97-ai/Denis-Aosa-AI-Portfolio/tree/main/ITAI2372-NetOps-Sentinel-AI)

---

## 1. Project Overview

Enterprise and campus Network Operations Centers (NOCs)—modeled directly on physical and logical operations at the **HCC Main District Data Center (3100 Main)** and campus MDF/IDF closets—must triage thousands of daily syslog events, SNMP traps, SFP+ Digital Optical Monitoring (DOM) alerts, and UPS power alarms. According to the **Uptime Institute Annual Outage Analysis (2024)**, over 60% of major infrastructure outages exceed **\$100,000** in cost, while **Gartner AIOps Research** estimates unplanned downtime averages **\$5,600–\$9,000 per minute**, with Tier-1 engineers spending 65%+ of Mean Time to Resolution (MTTR) manually correlating OSI Layer 1–3 faults and searching scattered troubleshooting runbooks.

**NetOps Sentinel AI** solves this operational bottleneck through a **four-agent AI decision-automation pipeline** that classifies raw network telemetry, retrieves verified Cisco/UPS/IEEE Standard Operating Procedures (SOPs) via dense neural Retrieval-Augmented Generation (RAG), computes downstream campus blast radius over a `NetworkX` dependency graph, and issues SLA-prioritized dispatch briefs with mandatory human-in-the-loop CLI approval gates in **75–141 milliseconds** (reducing Tier-1 triage-and-verification time by **73.9%**, from `18.0` minutes to `4.7` minutes including human engineer sign-off).

---

## 2. Key Features & Empirical Google Colab Pro Benchmarks

1. **Agent 1 — `TelemetryClassifierAgent` (Hybrid NLP + Sensor ML):** Fuses `TfidfVectorizer` syslog text n-grams with `StandardScaler` physical telemetry (`optical_rx_dbm`, `packet_loss_pct`, `latency_ms`, `crc_errors`, `ups_battery_pct`) across `1,500` balanced events spanning 6 operational fault domains (`L1_Fiber_Optics`, `L1_Power_UPS`, `L2_Switching_VLAN`, `L3_Routing_IP`, `Security_Rogue_DHCP`, `Normal_Heartbeat`).
2. **Agent 2 — `RAGRunbookAgent` (Dense Neural Vector Search):** Encodes 11 authoritative OSI Layer 1–3 & MDF/IDF UPS SOPs into 384-dimensional vectors via `sentence-transformers/all-MiniLM-L6-v2` (Lewis et al., NeurIPS 2020), achieving **100.0% (`6/6`) zero-hint Top-1 domain retrieval accuracy** with zero command hallucination.
3. **Agent 3 — `TopologyBlastRadiusAgent` (Graph Dependency Analysis):** Models directed Core (`3100 Main`) → Distribution MDF → Access IDF → PoE Camera/VoIP/Lab dependencies in `NetworkX` to quantify impacted downstream switches and users (`430` to `6,175` users).
4. **Agent 4 — `SLADecisionAgent` (Human-Gated SLA Dispatch):** Assigns `P1-Critical (15-min SLA)` through `P4-Informational` severity, maintenance-window routing, and mandatory `REQUIRED BEFORE CLI WRITE` human-approval guardrails aligned with **NIST SP 800-61r2**.
5. **Interactive Streamlit NOC Copilot UI (`streamlit_app.py`):** Allows live incident simulation and one-click 4-agent triage in the browser.

### Executed Benchmark Summary (Google Colab Pro)

| Evaluation Dimension | Empirical Result (`NetOps_Sentinel_AI_Demo.ipynb`) |
|---|---|
| **Random Forest Classifier (`n=180`)** | **100.00% Held-Out Test Accuracy** (`N=300`) \| **100.00% 5-Fold CV** |
| **Gradient Boosting Classifier (`n=120`)** | **99.67% Held-Out Test Accuracy** (`0.9967` Macro F1) \| **99.92% ± 0.17% 5-Fold CV** |
| **Logistic Regression Baseline** | **100.00% Held-Out Test Accuracy** \| **100.00% 5-Fold CV** |
| **Dense RAG Runbook Retrieval (`all-MiniLM-L6-v2`)** | **100.0% (`6/6`) Top-1 SOP Hit Rate** (`0.727–0.746` cosine similarity) |
| **End-to-End 4-Agent Triage Latency** | **75.08 ms – 140.79 ms per incident** (`73.9%` MTTR triage reduction) |
| **Automated `unittest` Suite** | **`8 / 8` System & Safety Gate Tests Passed (`0.540s`)** |

---

## 3. Setup Instructions

### Option A: 1-Click Google Colab Execution (Recommended — Zero Setup)
1. Click the **Open in Colab** badge at the top of this README to open `NetOps_Sentinel_AI_Demo.ipynb`.
2. Select **`Runtime -> Run all`** to train the models, run live 4-agent incident triage, render the 4-panel NOC dashboard, and run all 8 unit tests.

### Option B: Local CLI & Interactive Streamlit Web Dashboard
```bash
git clone https://github.com/denisbosire97-ai/Denis-Aosa-AI-Portfolio.git
cd Denis-Aosa-AI-Portfolio/ITAI2372-NetOps-Sentinel-AI
pip install -r requirements.txt

# Run CLI benchmark & live incident triage
python netops_sentinel.py

# Launch interactive Streamlit NOC Web UI
streamlit run streamlit_app.py
```

---

## 4. Technologies Used & External References

- **AI & Machine Learning:** `Python 3.11`, `scikit-learn` (`RandomForestClassifier`, `GradientBoostingClassifier`, `LogisticRegression`, `TfidfVectorizer`, `StandardScaler`), `sentence-transformers` (`all-MiniLM-L6-v2` 384-d semantic RAG embeddings)
- **Graph Analytics, Visualization & UI:** `NetworkX` (directed topology blast-radius graph), `Matplotlib`, `Seaborn`, `Streamlit`, `Google Colab Pro`
- **References:**
  1. Uptime Institute (2024). *Annual Outage Analysis 2024: The Causes and Impacts of Data Center Outages*.
  2. Lewis, P. et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. Advances in Neural Information Processing Systems (NeurIPS 33).
  3. Cichonski, P. et al. (2012). *Computer Security Incident Handling Guide* (NIST Special Publication 800-61 Rev. 2).
  4. Reimers, N. & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks* (EMNLP).
