"""Quick-start example: embed a single sentence and print the result.

Prerequisites:
    export GROQ_API_KEY="your-api-key"
    pip install groq
"""

from groq import Groq

client = Groq()  # reads GROQ_API_KEY from the environment

response = client.embeddings.create(
    input="The quick brown fox jumps over the lazy dog.",
    model="nomic-embed-text-v1.5",
)

vector = response.data[0].embedding
print(f"Model : {response.model}")
print(f"Dim   : {len(vector)}")
print(f"Tokens: {response.usage.total_tokens}")
print(f"First 5 values: {vector[:5]}")
