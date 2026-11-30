# graph-rag-lite

Entity-graph retrieval over a small document set, with the same questions run through plain
TF-IDF cosine search so the difference is measured instead of assumed.

```
python demo.py
python -m pytest -q      # 9 passed in 0.01s
```

## How it works

1. Documents become TF-IDF vectors, as in ordinary search.
2. A crude entity extractor pulls capitalised phrases and acronyms out of each document
   (`HNSW`, `BM25`, `Graph RAG`), building a document-to-entity index and an entity-to-entity
   co-occurrence graph.
3. Retrieval scores documents by cosine similarity, then adds a boost for documents that
   contain an entity named in the query (one hop) or an entity adjacent to one (two hops).

## Real output (`python demo.py`)

```
8 documents, 8 questions

question                                             gold  cos top1  graph top1
----------------------------------------------------------------------------------
Which index type does FAISS use for approximate se     d4        d4          d4
What is HNSW good for?                                 d3        d3          d3
How do you combine keyword and vector scores?          d1        d1          d1
Does BM25 need embeddings?                             d2        d2          d2
Why use a cross-encoder reranker?                      d5        d5          d5
What does recall at k measure?                         d7        d7          d7
How should documents be split before embedding?        d6        d6          d6
What is graph RAG for?                                 d8        d8          d8

recall@1:  cosine 1.000   graph 1.000
recall@3:  cosine 1.000   graph 1.000
related-doc surfacing@3 (a doc sharing an entity with the gold doc but no query term): cosine 0.125   graph 0.125

why the graph ranks the gold doc higher: query 'What is HNSW good for?'
  0.727  d3  via=HNSW
  0.726  d4  via=HNSW
  0.000  d1  via=seed

same query, plain cosine:
  0.127  d3
  0.126  d4
  0.000  d1

entities the extractor saw in d3: ['HNSW']
```

The honest result: **the graph did not improve recall on this corpus.** Eight single-topic
documents are already easy for cosine search, so recall@1 and recall@3 are 1.000 for both. What
the graph does change is the score profile: for "What is HNSW good for?" the gold document goes
from 0.127 to 0.727, and the FAISS document, which shares no term with the query, is lifted to
0.726 because it also mentions HNSW. That is the useful behaviour, related-document surfacing,
and it is not the same thing as better recall.

The honest conclusion is also in the tests: `test_entity_match_beats_pure_lexical_when_wording_differs`
does not assert a win, because on this corpus there isn't one to assert.

## When a graph actually helps

When entities span documents and questions name entities rather than wording, e.g. "who
maintains the library that ships HNSW indexes" where the answer document never says HNSW. That
needs a corpus with cross-document entity chains; with eight isolated paragraphs it cannot
appear, and the demo says so rather than manufacturing it.

## Limits

- The entity extractor is capitalisation-based: it misses lowercase names, over-splits
  multiword names, and treats any capitalised sentence start as a candidate.
- Hubs: a very common entity links everything to everything. There is no cap or IDF weighting
  on the entity graph yet.
- One hop plus neighbours only; no path scoring, no community detection.
- In-memory, rebuilt per instance.

## Files

| file | purpose |
| --- | --- |
| `graph.py` | TF-IDF, entity extraction, cosine and graph retrievers, evaluation |
| `corpus.py` | 8 documents and 8 questions |
| `demo.py` | side-by-side retrieval and recall, printed above |
| `tests/test_graph.py` | entity extraction, determinism, ranking, normalisation |
