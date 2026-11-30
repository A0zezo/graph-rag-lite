from corpus import DOCS, QUESTIONS
from graph import GraphRetriever, recall_at_k, related_surfaced

r = GraphRetriever(DOCS)

print(f"{len(DOCS)} documents, {len(QUESTIONS)} questions\n")
print(f"{'question':<52}{'gold':>5}{'cos top1':>10}{'graph top1':>12}")
print("-" * 82)
for q, gold in QUESTIONS:
    cos1 = r.search_cosine(q, k=1)[0].doc_id
    gph1 = r.search_graph(q, k=1)[0].doc_id
    print(f"{q[:50]:<52}{gold:>5}{cos1:>10}{gph1:>12}")

print()
for k in (1, 3):
    c = recall_at_k(r, QUESTIONS, k, use_graph=False)
    g = recall_at_k(r, QUESTIONS, k, use_graph=True)
    print(f"recall@{k}:  cosine {c:.3f}   graph {g:.3f}")

print(f"related-doc surfacing@3 (a doc sharing an entity with the gold doc but no query "
      f"term): cosine {related_surfaced(r, QUESTIONS, 3, use_graph=False):.3f}   "
      f"graph {related_surfaced(r, QUESTIONS, 3, use_graph=True):.3f}")

print("\nwhy the graph ranks the gold doc higher: query 'What is HNSW good for?'")
for h in r.search_graph("What is HNSW good for?", k=3):
    print(f"  {h.score:.3f}  {h.doc_id}  via={h.via}")
print("\nsame query, plain cosine:")
for h in r.search_cosine("What is HNSW good for?", k=3):
    print(f"  {h.score:.3f}  {h.doc_id}")

print("\nentities the extractor saw in d3:", sorted(r.doc_entities["d3"]))
