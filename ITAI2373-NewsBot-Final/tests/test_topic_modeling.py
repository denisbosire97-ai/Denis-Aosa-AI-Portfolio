import unittest
from src.analysis.topic_modeler import TopicModeler


class TestTopicModeling(unittest.TestCase):
    def test_nmf_and_lda_topics(self):
        docs = [
            "bank economy market growth investment share rate",
            "football cup match player coach goal win",
            "software mobile cloud network microsoft digital user",
        ] * 10
        tm = TopicModeler(n_topics=3, method="nmf")
        mat = tm.fit_transform(docs)
        self.assertEqual(mat.shape, (30, 3))
        self.assertEqual(len(tm.get_topic_words(0, n_words=5)), 5)


if __name__ == "__main__":
    unittest.main()
