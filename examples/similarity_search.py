"""Cosine-similarity search over a small document set.

Demonstrates a practical use case: embed a corpus of documents, then
find the most relevant ones for a query.

Prerequisites:
    export GROQ_API_KEY="your-api-key"
    pip install groq
"""

import math
from groq import Groq


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


# --- Corpus ---
documents = [
    "Python is a high-level programming language known for its readability.",
    "Groq provides fast AI inference powered by LPU hardware.",
    "Embeddings convert text into numerical vectors for semantic search.",
    "The Eiffel Tower is a wrought-iron lattice tower in Paris, France.",
    "Retrieval-augmented generation combines search with language models.",
]

query = "How do I search documents using AI?"

client = Groq()

# Embed documents + query in a single call
all_texts = documents + [query]
response = client.embeddings.create(input=all_texts, model="nomic-embed-text-v1.5")

vectors = [None] * len(all_texts)
for item in response.data:
    vectors[item.index] = item.embedding

query_vec = vectors[-1]
doc_vecs = vectors[:-1]

# Rank documents by similarity
scores = [
    (i, cosine_similarity(query_vec, dv))
    for i, dv in enumerate(doc_vecs)
]
scores.sort(key=lambda x: x[1], reverse=True)

print(f"Query: {query!r}\n")
print("Results (ranked by cosine similarity):")
for rank, (idx, score) in enumerate(scores, 1):
    print(f"  {rank}. [{score:.4f}] {documents[idx]}")
