"""Streamlit Interactive Web Dashboard for NewsBot Intelligence System 2.0 (+30 Bonus)."""
import streamlit as st
from src.analysis.sentiment_analyzer import SentimentAnalyzer
from src.language_models.summarizer import IntelligentSummarizer
from src.language_models.generator import ContentEnhancer
from src.multilingual.language_detector import LanguageDetector
from src.multilingual.translator import TranslationService

st.set_page_config(page_title="NewsBot 2.0 Intelligence Platform", layout="wide")
st.title("NewsBot Intelligence System 2.0")
st.caption("ITAI-2373 Capstone | Denis Aosa — Multilingual News Analytics & Conversational NLP")

text = st.text_area("Paste any news article (EN / ES / FR / DE / SW):", height=180)
if st.button("Analyze Article") and text.strip():
    det = LanguageDetector().detect(text)
    tr = TranslationService().translate(text, source_lang=det["lang"], target_lang="en")
    en_txt = tr["translated_text"]
    sent = SentimentAnalyzer().analyze(en_txt)
    summ = IntelligentSummarizer().summarize(en_txt, mode="balanced")
    bias = ContentEnhancer().evaluate_framing(en_txt)
    c1, c2, c3 = st.columns(3)
    c1.metric("Detected Language", det["lang"].upper(), f"Conf: {det['confidence']:.2f}")
    c2.metric("VADER Sentiment", sent["label"].title(), f"{sent['compound']:+.3f}")
    c3.metric("Framing Index", bias["framing_rating"], f"{bias['framing_bias_index']:.3f}")
    st.subheader("Executive Summary")
    st.write(summ)
