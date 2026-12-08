import unittest
from src.conversation.intent_classifier import IntentClassifier
from src.language_models.summarizer import IntelligentSummarizer


class TestIntegration(unittest.TestCase):
    def test_intent_and_summarizer(self):
        ic = IntentClassifier()
        self.assertEqual(ic.predict_intent("Compare Business vs Politics sentiment"), "compare")
        self.assertEqual(ic.predict_intent("Summarize those articles", has_prior_results=True), "summarize")
        s = IntelligentSummarizer()
        txt = "Central banks raised interest rates on Wednesday. Markets reacted positively across Europe. Analysts expect inflation to cool steadily next quarter."
        self.assertTrue(len(s.summarize(txt, mode="brief")) > 10)


if __name__ == "__main__":
    unittest.main()
