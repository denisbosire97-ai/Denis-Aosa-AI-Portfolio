import unittest
from src.data_processing.text_preprocessor import TextPreprocessor


class TestPreprocessing(unittest.TestCase):
    def test_clean_and_lemmatize(self):
        tp = TextPreprocessor()
        out = tp.preprocess("<p>Breaking!</p> Check https://bbc.com/news for updates.")
        self.assertNotIn("http", out)
        self.assertIn("breaking", out)


if __name__ == "__main__":
    unittest.main()
