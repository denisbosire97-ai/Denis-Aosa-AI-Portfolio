"""Named entity extraction and NetworkX Subject-Verb-Object knowledge graph (Module 8)."""
import networkx as nx
import spacy


class NERExtractor:
    """Extracts named entities, SVO relational triples, and builds an entity graph."""

    def __init__(self, model_name: str = "en_core_web_sm"):
        self.nlp = spacy.load(model_name)
        self.graph = nx.Graph()
        self.triples = []

    def extract_entities(self, text: str) -> list:
        doc = self.nlp(str(text))
        return [{"text": e.text, "label": e.label_} for e in doc.ents]

    def build_knowledge_graph(self, texts, max_docs: int = 300):
        target_labels = {"ORG", "PERSON", "GPE"}
        for doc in self.nlp.pipe(texts[:max_docs], batch_size=50):
            for sent in doc.sents:
                ents = [e for e in sent.ents if e.label_ in target_labels and len(e.text.strip()) > 2]
                if len(ents) >= 2:
                    verb = next((t.lemma_ for t in sent if t.pos_ == "VERB"), "co_mentioned_with")
                    for i in range(len(ents) - 1):
                        u, v = ents[i].text.strip(), ents[i + 1].text.strip()
                        if u.lower() != v.lower():
                            self.triples.append((u, verb, v))
                            if self.graph.has_edge(u, v):
                                self.graph[u][v]["weight"] += 1
                            else:
                                self.graph.add_edge(u, v, weight=1, relation=verb)
                                self.graph.nodes[u]["label"] = ents[i].label_
                                self.graph.nodes[v]["label"] = ents[i + 1].label_
        return self.graph
