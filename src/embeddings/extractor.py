"""Vector extraction from Groq embedding responses.

Utilities to pull embedding vectors and usage metadata out of the API
response object.
"""

from __future__ import annotations

from typing import Dict, List, Union

from groq.types.create_embedding_response import CreateEmbeddingResponse


def extract_vectors(response: CreateEmbeddingResponse) -> List[List[float]]:
    """Extract all embedding vectors from the response, ordered by index.

    Args:
        response: The :class:`CreateEmbeddingResponse` returned by the API.

    Returns:
        A list of float vectors, one per input text, sorted by their
        original index position.
    """
    sorted_data = sorted(response.data, key=lambda e: e.index)
    return [_as_float_list(e.embedding) for e in sorted_data]


def extract_single_vector(response: CreateEmbeddingResponse) -> List[float]:
    """Extract a single embedding vector from a single-input response.

    Convenience wrapper around :func:`extract_vectors` for the common case
    of embedding one text at a time.

    Args:
        response: The API response (must contain exactly one embedding).

    Returns:
        The embedding as a list of floats.

    Raises:
        ValueError: If the response contains more than one embedding.
    """
    vectors = extract_vectors(response)
    if len(vectors) != 1:
        raise ValueError(
            f"Expected exactly 1 embedding, got {len(vectors)}. "
            "Use extract_vectors() for batch results."
        )
    return vectors[0]


def get_usage(response: CreateEmbeddingResponse) -> Dict[str, int]:
    """Return token usage statistics from the response.

    Args:
        response: The API response.

    Returns:
        A dict with ``prompt_tokens`` and ``total_tokens`` keys.
    """
    return {
        "prompt_tokens": response.usage.prompt_tokens,
        "total_tokens": response.usage.total_tokens,
    }


def _as_float_list(embedding: Union[List[float], str]) -> List[float]:
    """Ensure the embedding is a list of floats.

    The API may return a base64-encoded string when ``encoding_format="base64"``
    is used. This helper handles both cases.
    """
    if isinstance(embedding, list):
        return embedding
    # base64 decoding path
    import base64
    import struct

    raw = base64.b64decode(embedding)
    return list(struct.unpack(f"<{len(raw) // 4}f", raw))
