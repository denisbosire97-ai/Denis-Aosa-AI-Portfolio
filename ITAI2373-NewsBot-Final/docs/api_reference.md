# API Reference — NewsBot Intelligence System 2.0

| Class | Module | Primary Methods | Description |
|---|---|---|---|
| `TextPreprocessor` | `src.data_processing` | `clean_raw(text)`, `preprocess(text)` | Strips HTML/URLs, tokenizes, removes stopwords, WordNet-lemmatizes |
| `FeatureExtractor` | `src.data_processing` | `fit_transform(proc, raw)`, `transform(proc, raw)` | Builds 6,007-dim TF-IDF + leak-free scaled VADER/length matrix |
| `NewsClassifier` | `src.analysis` | `fit(X, y)`, `predict_with_confidence(x, tf, vocab)` | Soft-voting calibrated ensemble + feature attribution explanations |
| `TopicModeler` | `src.analysis` | `fit_transform(docs)`, `get_topic_words(id)`, `track_evolution()` | 10-topic LDA & NMF discovery + quarterly trend tracking |
| `SentimentAnalyzer` | `src.analysis` | `analyze(text)`, `detect_anomalies(dates, scores)` | VADER compound, 4 emotion axes, and `|z| >= 1.5` anomaly detection |
| `NERExtractor` | `src.analysis` | `extract_entities(text)`, `build_knowledge_graph(texts)` | `spaCy` NER + `NetworkX` SVO relational graph (`1,198` nodes) |
| `IntelligentSummarizer` | `src.language_models` | `summarize(text, mode)`, `evaluate_rouge(ref, hyp)` | Brief/balanced/detailed extractive summarization + ROUGE-1/2/L |
| `SemanticSearchEngine` | `src.language_models` | `fit(df)`, `search(query, top_k)` | `all-MiniLM-L6-v2` 384-d neural embeddings + query expansion |
| `ContentEnhancer` | `src.language_models` | `evaluate_framing(text)` | Computes Framing Bias Index (`[0, 1]`), loaded terms, & hedges |
| `LanguageDetector` / `TranslationService` | `src.multilingual` | `detect(text)`, `translate(text, src, tgt)` | ISO-639-1 detection (`100%` on 5-lang suite) + NMT quality scoring |
| `QueryProcessor` | `src.conversation` | `process(query)`, `extract_slots(query)` | Multi-turn conversational NL interface with slot & result memory |
