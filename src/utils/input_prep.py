"""Input preparation utilities for the embedding workflow.

Handles text cleaning, validation, and chunking before sending to the API.
"""

from __future__ import annotations

import logging
from typing import List, Union

logger = logging.getLogger(__name__)


def prepare_input(texts: Union[str, List[str]]) -> Union[str, List[str]]:
    """Validate and clean text input for embedding.

    Strips leading/trailing whitespace and rejects empty strings.

    Args:
        texts: A single string or list of strings.

    Returns:
        The cleaned input (same type as provided).

    Raises:
        ValueError: If any input string is empty after stripping.
    """
    if isinstance(texts, str):
        cleaned = texts.strip()
        if not cleaned:
            raise ValueError("Input text must not be empty.")
        return cleaned

    cleaned_list: List[str] = []
    for i, t in enumerate(texts):
        c = t.strip()
        if not c:
            raise ValueError(f"Input text at index {i} is empty after stripping.")
        cleaned_list.append(c)

    if not cleaned_list:
        raise ValueError("Input list must contain at least one text.")

    logger.debug("Prepared %d text input(s)", len(cleaned_list))
    return cleaned_list


def chunk_text(text: str, max_tokens: int = 8192, overlap: int = 200) -> List[str]:
    """Split a long text into overlapping chunks by approximate token count.

    Uses a simple word-based heuristic (1 token ~ 0.75 words) to stay within
    model context limits. For precise tokenisation, integrate a dedicated
    tokeniser.

    Args:
        text: The full text to split.
        max_tokens: Maximum tokens per chunk (model-dependent).
        overlap: Number of approximate tokens to overlap between chunks.

    Returns:
        A list of text chunks.
    """
    words = text.split()
    # Rough heuristic: ~1.33 words per token → max_words ≈ max_tokens * 0.75
    max_words = int(max_tokens * 0.75)
    overlap_words = int(overlap * 0.75)

    if len(words) <= max_words:
        return [text]

    chunks: List[str] = []
    start = 0
    while start < len(words):
        end = start + max_words
        chunks.append(" ".join(words[start:end]))
        start = end - overlap_words

    logger.debug("Split text (%d words) into %d chunks", len(words), len(chunks))
    return chunks
