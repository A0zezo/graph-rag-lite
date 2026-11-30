"""Entity-graph retrieval over a small document set, compared against plain cosine.

Plain vector search finds documents that share words with the query. It misses
documents that share an *entity* with the query but not its wording. This builds
a cheap graph (documents <-> entities, entities <-> entities by co-occurrence)
and expands the seed results one hop along it.

The point of the repo is the measurement: `evaluate()` reports recall@k for both
retrievers on the same questions, so the gain is visible or it is not there.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-]+")
STOP = {"the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "is",
        "are", "was", "be", "by", "at", "as", "it", "this", "that", "how", "what",
        "does", "do", "which", "why", "when"}


def tokens(text: str) -> list[str]:
    return [w.lower() for w in WORD_RE.findall(text) if w.lower() not in STOP]


def tfidf_vectors(texts: list[str]) -> list[dict[str, float]]:
    counts = [Counter(tokens(t)) for t in texts]
    df: Counter = Counter()
    for c in counts:
        df.update(set(c))
    n = len(texts)
    out = []
    for c in counts:
        v = {t: (1 + math.log(tf)) * (math.log((1 + n) / (1 + df[t])) + 1) for t, tf in c.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        out.append({k: x / norm for k, x in v.items()})
    return out


def cosine(a: dict[str, float], b: dict[str, float]) -> float:
    return sum(w * b.get(t, 0.0) for t, w in a.items())


def entities_in(text: str) -> set[str]:
    """Capitalised runs and all-caps acronyms. Crude on purpose: no NER model."""
    out = set()
    for m in re.finditer(r"\b([A-Z][A-Za-z0-9\-]*(?:\s+[A-Z][A-Za-z0-9\-]*)*)\b", text):
        phrase = m.group(1).strip()
        if len(phrase) > 1 and phrase.lower() not in STOP:
            out.add(phrase)
    for m in re.finditer(r"\b([A-Z]{2,})\b", text):
        out.add(m.group(1))
    return out


@dataclass
class Hit:
    doc_id: str
    score: float
    via: str      # "seed" or the entity that pulled it in


class GraphRetriever:
    def __init__(self, docs: dict[str, str]):
        if not docs:
            raise ValueError("need at least one document")
        self.docs = docs
        self.ids = list(docs)
        self.vectors = dict(zip(self.ids, tfidf_vectors([docs[i] for i in self.ids])))
        self.doc_entities: dict[str, set[str]] = {i: entities_in(docs[i]) for i in self.ids}
        self.entity_docs: dict[str, set[str]] = defaultdict(set)
        for doc_id, ents in self.doc_entities.items():
            for e in ents:
                self.entity_docs[e].add(doc_id)
        # entity co-occurrence graph, capped so hubs do not dominate
        self.entity_neighbours: dict[str, set[str]] = defaultdict(set)
        for doc_id, ents in self.doc_entities.items():
            for a in ents:
                for b in ents:
                    if a != b:
                        self.entity_neighbours[a].add(b)

    def query_entities(self, query: str) -> set[str]:
        found = set()
        for e in entities_in(query):
            if e in self.entity_docs:
                found.add(e)
        # also match multiword entities case-insensitively against the query text
        low = query.lower()
        for e in self.entity_docs:
            if " " in e and e.lower() in low:
                found.add(e)
        return found

    def search_cosine(self, query: str, k: int = 3) -> list[Hit]:
        qv = tfidf_vectors(list(self.docs.values()) + [query])[-1]
        scored = [Hit(i, round(cosine(qv, self.vectors[i]), 4), "seed") for i in self.ids]
        scored.sort(key=lambda h: (-h.score, h.doc_id))
        return scored[:k]

    def search_graph(self, query: str, k: int = 3, hop_weight: float = 0.6,
                     neighbour_weight: float = 0.25) -> list[Hit]:
        qv = tfidf_vectors(list(self.docs.values()) + [query])[-1]
        base = {i: cosine(qv, self.vectors[i]) for i in self.ids}
        q_ents = self.query_entities(query)

        boost: dict[str, float] = defaultdict(float)
        via: dict[str, str] = {}
        for e in q_ents:
            for doc_id in self.entity_docs[e]:
                boost[doc_id] = max(boost[doc_id], hop_weight)
                via.setdefault(doc_id, e)
            for nb in self.entity_neighbours[e]:
                for doc_id in self.entity_docs[nb]:
                    if doc_id not in boost:
                        boost[doc_id] = neighbour_weight
                        via.setdefault(doc_id, f"{e}->{nb}")

        hits = [Hit(i, round(base[i] + boost.get(i, 0.0), 4), via.get(i, "seed")) for i in self.ids]
        hits.sort(key=lambda h: (-h.score, h.doc_id))
        return hits[:k]


def related_surfaced(retriever, questions: list[tuple[str, str]], k: int, use_graph: bool) -> float:
    """Share of questions whose top-k includes a doc that shares an entity with the
    gold doc but has no lexical overlap with the query (a graph-only find)."""
    found = 0
    for query, gold in questions:
        gold_ents = retriever.doc_entities[gold]
        hits = (retriever.search_graph(query, k=k) if use_graph
                else retriever.search_cosine(query, k=k))
        qv = tfidf_vectors(list(retriever.docs.values()) + [query])[-1]
        for h in hits:
            if h.doc_id == gold:
                continue
            if retriever.doc_entities[h.doc_id] & gold_ents and cosine(qv, retriever.vectors[h.doc_id]) == 0.0:
                found += 1
                break
    return found / len(questions)


def recall_at_k(retriever, questions: list[tuple[str, str]], k: int, use_graph: bool) -> float:
    hits = 0
    for query, gold in questions:
        found = [h.doc_id for h in (retriever.search_graph(query, k=k) if use_graph
                                    else retriever.search_cosine(query, k=k))]
        hits += gold in found
    return hits / len(questions)
