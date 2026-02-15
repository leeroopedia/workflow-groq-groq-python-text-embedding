"""Embedding request execution.

Sends text to the Groq embeddings API and returns the raw response object.
"""

from __future__ import annotations

import logging
from typing import List, Optional, Union

from groq import Groq
from groq.types.create_embedding_response import CreateEmbeddingResponse

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "nomic-embed-text-v1.5"


def generate_embeddings(
    client: Groq,
    input_texts: Union[str, List[str]],
    model: str = DEFAULT_MODEL,
    encoding_format: Optional[str] = None,
    user: Optional[str] = None,
) -> CreateEmbeddingResponse:
    """Generate embeddings for the given text input.

    Args:
        client: An initialised :class:`groq.Groq` client.
        input_texts: A single string or list of strings to embed.
        model: Embedding model identifier (default ``nomic-embed-text-v1.5``).
        encoding_format: Vector encoding format — ``"float"`` (default) or
            ``"base64"``.
        user: Optional end-user identifier for abuse monitoring.

    Returns:
        The full :class:`CreateEmbeddingResponse` from the API.

    Raises:
        groq.BadRequestError: If input is empty or exceeds model limits.
    """
    kwargs: dict = {"input": input_texts, "model": model}
    if encoding_format is not None:
        kwargs["encoding_format"] = encoding_format
    if user is not None:
        kwargs["user"] = user

    num_inputs = 1 if isinstance(input_texts, str) else len(input_texts)
    logger.info(
        "Requesting embeddings for %d input(s) with model=%s",
        num_inputs,
        model,
    )

    response = client.embeddings.create(**kwargs)

    logger.info(
        "Received %d embedding(s) — %d tokens used",
        len(response.data),
        response.usage.total_tokens,
    )
    return response
