# Groq Text Embedding

> Generate dense vector embeddings from text using the Groq API and the `nomic-embed-text-v1.5` model.

## Overview

### What is this?

This project provides a ready-to-use workflow for converting text into numerical vector representations (embeddings) through the Groq inference API. Embeddings capture the semantic meaning of text, allowing you to measure how similar two pieces of text are, cluster documents by topic, or feed vectors into downstream machine-learning pipelines.

### Why use this?

Building an embedding pipeline from scratch means handling API authentication, input validation, batching, response parsing, and error handling. This workflow packages all of that into a clean, well-tested codebase so you can go from raw text to vectors with a single command.

### When to use this?

Use this workflow when you need to:

- Convert text into vectors for **semantic search** or retrieval-augmented generation (RAG)
- Compute **similarity scores** between documents or sentences
- Build **clustering** or **classification** features on top of text representations
- Prepare embedding inputs for downstream ML models

**Example use cases:**

- Index a knowledge base for semantic search
- Find duplicate or near-duplicate documents
- Power a recommendation engine based on content similarity
- Pre-compute embeddings for a RAG pipeline

---

## Quick Start

### Prerequisites

- Python 3.10+
- A Groq API key ([get one here](https://console.groq.com/keys))

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-groq-groq-python-text-embedding.git
cd workflow-groq-groq-python-text-embedding
pip install -r requirements.txt
```

### Set your API key

```bash
export GROQ_API_KEY="gsk_your_api_key_here"
```

### Basic Usage

```bash
# Embed a single text
python scripts/embed.py "Hello, world!"

# Embed multiple texts
python scripts/embed.py "first sentence" "second sentence"

# Save results to a file
python scripts/embed.py "some text" --output embeddings.json
```

---

## Project Structure

```
workflow-groq-groq-python-text-embedding/
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── config/
│   └── default.yaml            # Default model & client settings
├── src/
│   ├── __init__.py
│   ├── client/
│   │   ├── __init__.py
│   │   └── groq_client.py      # Groq client initialisation
│   ├── embeddings/
│   │   ├── __init__.py
│   │   ├── generator.py        # Embedding API request execution
│   │   └── extractor.py        # Vector extraction & base64 decoding
│   └── utils/
│       ├── __init__.py
│       └── input_prep.py       # Input validation & text chunking
├── scripts/
│   ├── embed.py                # CLI: embed text from args or file
│   └── batch_embed.py          # CLI: batch-embed a large text file
├── examples/
│   ├── quick_start.py          # Minimal single-text example
│   ├── batch_example.py        # Multi-text batch example
│   └── similarity_search.py    # Cosine-similarity search demo
└── tests/
    ├── __init__.py
    ├── test_extractor.py       # Vector extraction unit tests
    └── test_input_prep.py      # Input preparation unit tests
```

**Why this structure?** The workflow follows an inference/API-client pattern: `client/` owns authentication, `embeddings/` owns the core request-and-parse logic, and `utils/` handles input preparation. Scripts in `scripts/` are thin entry points that compose these modules. This keeps each file focused on a single responsibility and makes it straightforward to import individual pieces into your own code.

---

## Configuration

Edit `config/default.yaml` to change defaults, or pass flags directly to the CLI scripts.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model` | Embedding model identifier | `nomic-embed-text-v1.5` |
| `encoding_format` | Vector format (`float` or `base64`) | `float` |
| `client.max_retries` | Automatic retries for transient errors | `2` |
| `client.timeout` | Request timeout in seconds (`null` = SDK default) | `null` |
| `input.max_chunk_tokens` | Max tokens per chunk when splitting long texts | `8192` |
| `input.chunk_overlap` | Token overlap between consecutive chunks | `200` |

---

## Detailed Usage

### Workflow Steps

The embedding workflow follows four steps:

1. **Client Initialisation** — Create a `Groq` client, authenticated via `GROQ_API_KEY`.
2. **Input Preparation** — Validate, clean, and optionally chunk the input text.
3. **Embedding Request** — Call `client.embeddings.create()` with the text and model.
4. **Vector Extraction** — Parse the response to get float vectors and token usage.

### CLI Reference

#### `scripts/embed.py`

```bash
python scripts/embed.py [TEXT ...] [OPTIONS]

Options:
  --input-file PATH       Read texts from a file (one per line)
  --output PATH           Write results to JSON file
  --model MODEL           Embedding model (default: nomic-embed-text-v1.5)
  --encoding-format FMT   float or base64 (default: float)
  --api-key KEY           Groq API key (overrides env var)
  --verbose               Enable debug logging
  --help                  Show help
```

#### `scripts/batch_embed.py`

```bash
python scripts/batch_embed.py --input-file docs.txt --output embeddings.json

Options:
  --input-file PATH       Input file with one text per line (required)
  --output PATH           Output JSON file (required)
  --model MODEL           Embedding model (default: nomic-embed-text-v1.5)
  --batch-size N          Texts per API call (default: 128)
  --api-key KEY           Groq API key (overrides env var)
  --help                  Show help
```

### Using as a Library

```python
from src.client import create_client
from src.embeddings import generate_embeddings, extract_vectors

client = create_client()
response = generate_embeddings(client, input_texts=["Hello, world!"])
vectors = extract_vectors(response)

print(vectors[0][:5])  # first 5 dimensions
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

Tests use mock objects and do not require an API key.

### Code Style

The codebase uses type hints throughout and follows standard Python conventions. Run a linter with:

```bash
pip install ruff
ruff check src/ scripts/ tests/
```

---

## References

- [Groq Python SDK](https://github.com/groq/groq-python)
- [Groq API Documentation](https://console.groq.com/docs)
- [nomic-embed-text-v1.5 model card](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5)

---

## License

MIT
