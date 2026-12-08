"""Flask Web Application Frontend for NewsBot Intelligence System 2.0 (+30 Bonus Deliverable)."""
import os
from flask import Flask, render_template, request, jsonify
from src.data_processing.text_preprocessor import TextPreprocessor
from src.analysis.sentiment_analyzer import SentimentAnalyzer
from src.language_models.summarizer import IntelligentSummarizer
from src.language_models.generator import ContentEnhancer
from src.multilingual.language_detector import LanguageDetector
from src.multilingual.translator import TranslationService

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "newsbot2-dev-key")

preprocessor = TextPreprocessor()
sentiment = SentimentAnalyzer()
summarizer = IntelligentSummarizer()
enhancer = ContentEnhancer()
lang_detector = LanguageDetector()
translator = TranslationService()


@app.route("/")
def dashboard():
    return render_template("dashboard.html")


@app.route("/analyze", methods=["POST"])
def analyze_article():
    data = request.get_json(force=True)
    text = data.get("text", "")
    lang = lang_detector.detect(text)
    tr = translator.translate(text, source_lang=lang["lang"], target_lang="en")
    en_text = tr["translated_text"]
    return jsonify({
        "language": {**lang, **tr},
        "sentiment": sentiment.analyze(en_text),
        "summary_brief": summarizer.summarize(en_text, mode="brief"),
        "summary_balanced": summarizer.summarize(en_text, mode="balanced"),
        "framing": enhancer.evaluate_framing(en_text),
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
