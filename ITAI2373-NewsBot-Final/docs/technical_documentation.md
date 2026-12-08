# NewsBot Intelligence System 2.0 — Technical Documentation

- **Author:** Denis Aosa (`denisbosire97-ai`) — Individual Capstone
- **Repository:** `https://github.com/denisbosire97-ai/Denis-Aosa-AI-Portfolio/tree/main/ITAI2373-NewsBot-Final`

## 1. Architecture Overview
NewsBot 2.0 organizes Modules 1–12 into six decoupled packages under `src/`:
1. `src/data_processing`: `TextPreprocessor`, `FeatureExtractor` (`6,007` total dimensions: `6,000` sublinear uni/bigram TF-IDF + `7` `MinMaxScaler` VADER/length features), and `DataValidator`.
2. `src/analysis`: `NewsClassifier` (soft-voting ensemble of `MultinomialNB`, `LogisticRegression`, and `CalibratedClassifierCV(LinearSVC)`), `TopicModeler` (`LDA` & `NMF`), `SentimentAnalyzer` (VADER + emotion lexicon + monthly z-score anomaly detector), and `NERExtractor` (`spaCy` + `NetworkX` SVO knowledge graph).
3. `src/language_models`: `IntelligentSummarizer` (centrality-weighted extractive summarizer + ROUGE evaluator), `SemanticSearchEngine` (`all-MiniLM-L6-v2` 384-d embeddings + query expansion), and `ContentEnhancer` (epistemic framing & loaded-language bias detector).
4. `src/multilingual`: `LanguageDetector` (`langdetect`), `TranslationService` (`deep-translator` NMT), and `CrossLingualAnalyzer` (`EN`, `ES`, `FR`, `DE`, `SW`).
5. `src/conversation`: `IntentClassifier`, `QueryProcessor`, and `ResponseGenerator`.
6. `src/utils`: `Evaluator`, `ReportExporter`, and `visualization`.
