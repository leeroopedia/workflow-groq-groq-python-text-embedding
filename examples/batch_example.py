"""Batch embedding example: embed multiple texts in a single API call.

Prerequisites:
    export GROQ_API_KEY="your-api-key"
    pip install groq
"""

from groq import Groq

client = Groq()

texts = [
    "Machine learning is a subset of artificial intelligence.",
    "Natural language processing deals with text and speech.",
    "Computer vision focuses on image and video understanding.",
]

response = client.embeddings.create(
    input=texts,
    model="nomic-embed-text-v1.5",
    encoding_format="float",
)

print(f"Model: {response.model}")
print(f"Total tokens: {response.usage.total_tokens}")
print()

for item in sorted(response.data, key=lambda e: e.index):
    vec = item.embedding
    print(f"[{item.index}] dim={len(vec)}  text={texts[item.index][:50]}...")
    print(f"      preview: {vec[:4]}...")
    print()
