# End-User Guide & FAQ — NewsBot Intelligence System 2.0

## Quickstart in Google Colab (Zero Local Setup)
1. Open `notebooks/07_System_Integration.ipynb` via the **Open in Colab** badge in `README.md`.
2. Click **Runtime -> Run all**. All 10 code cells execute end-to-end in ~2 minutes and run the 12-test validation suite.

## Running the Interactive Web Dashboard Locally (+30 Bonus App)
- **Streamlit UI:** `streamlit run streamlit_app.py`
- **Flask REST + Web UI:** `python app.py` (opens on `http://localhost:5000`)

## Frequently Asked Questions (FAQ)
- **Q: What happens if a non-English article is submitted?**  
  `LanguageDetector` automatically detects the source language (`es`, `fr`, `de`, `sw`, etc.) and `TranslationService` translates it into English before classification, NER, and summarization.
- **Q: When does NewsBot flag an article for human review?**  
  Whenever maximum ensemble probability falls below `min_confidence = 0.65` or secondary categories exceed `0.22`.
