DOCS = {
    "d1": "Hybrid retrieval combines BM25 keyword scores with dense embedding scores. "
          "A weighted sum or reciprocal rank fusion merges the two ranked lists.",
    "d2": "BM25 ranks documents by term frequency with saturation and document length "
          "normalisation. It needs no training and no embeddings.",
    "d3": "HNSW builds a hierarchical navigable small world graph for approximate nearest "
          "neighbour search. It trades a little recall for a large speed gain.",
    "d4": "FAISS is a library of index types: flat indexes for exact search, IVF and HNSW "
          "for approximate search, and product quantisation to shrink vectors.",
    "d5": "A cross-encoder reranker scores query and passage together, which is slower than "
          "a bi-encoder but usually more accurate for the top twenty results.",
    "d6": "Chunking decides how documents are split before embedding. Overlapping windows "
          "help recall, but every chunk costs storage and latency.",
    "d7": "Recall at k measures whether the gold passage appears in the top k results. "
          "Mean reciprocal rank rewards putting it first.",
    "d8": "Graph RAG links entities across documents and expands retrieval along those "
          "links, which helps when a question names an entity rather than a phrase.",
}

QUESTIONS = [
    # (question, gold doc) - several name an entity whose words barely appear in the doc
    ("Which index type does FAISS use for approximate search?", "d4"),
    ("What is HNSW good for?", "d3"),
    ("How do you combine keyword and vector scores?", "d1"),
    ("Does BM25 need embeddings?", "d2"),
    ("Why use a cross-encoder reranker?", "d5"),
    ("What does recall at k measure?", "d7"),
    ("How should documents be split before embedding?", "d6"),
    ("What is graph RAG for?", "d8"),
]
