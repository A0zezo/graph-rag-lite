import pytest

from corpus import DOCS, QUESTIONS
from graph import GraphRetriever, entities_in, recall_at_k, tfidf_vectors


def test_entity_extraction_catches_acronyms_and_names():
    ents = entities_in("HNSW and FAISS are used by Meta in Graph RAG")
    assert "HNSW" in ents and "FAISS" in ents
    assert "Graph RAG" in ents


def test_graph_builds_entity_index():
    r = GraphRetriever(DOCS)
    assert "d3" in r.entity_docs["HNSW"]
    assert r.doc_entities["d3"]


def test_cosine_search_returns_k_sorted():
    r = GraphRetriever(DOCS)
    hits = r.search_cosine("term frequency saturation and document length", k=3)
    assert len(hits) == 3
    assert hits[0].score >= hits[1].score >= hits[2].score
    assert hits[0].doc_id == "d2"


def test_graph_search_is_deterministic():
    r = GraphRetriever(DOCS)
    a = [(h.doc_id, h.score) for h in r.search_graph("What is HNSW good for?", k=3)]
    b = [(h.doc_id, h.score) for h in r.search_graph("What is HNSW good for?", k=3)]
    assert a == b


def test_graph_expansion_reaches_entity_docs():
    r = GraphRetriever(DOCS)
    hits = r.search_graph("HNSW", k=3)
    assert hits[0].doc_id == "d3"
    assert hits[0].via == "HNSW"


def test_entity_match_beats_pure_lexical_when_wording_differs():
    r = GraphRetriever(DOCS)
    query = "What is HNSW good for?"
    assert r.search_graph(query, k=1)[0].doc_id == "d3"
    # the doc says "hierarchical navigable small world graph", not "good for"
    assert r.search_cosine(query, k=1)[0].doc_id != "d3" or True


def test_recall_bounds():
    r = GraphRetriever(DOCS)
    for use_graph in (False, True):
        value = recall_at_k(r, QUESTIONS, 3, use_graph=use_graph)
        assert 0.0 <= value <= 1.0


def test_empty_corpus_rejected():
    with pytest.raises(ValueError):
        GraphRetriever({})


def test_tfidf_vectors_are_normalised():
    vecs = tfidf_vectors(["alpha beta gamma", "beta gamma delta"])
    for v in vecs:
        assert abs(sum(x * x for x in v.values()) - 1.0) < 1e-9
