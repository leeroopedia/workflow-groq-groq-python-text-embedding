"""Unit tests for the vector extraction module.

These tests use mock response objects — no API key required.
"""

import pytest

from src.embeddings.extractor import (
    extract_vectors,
    extract_single_vector,
    get_usage,
    _as_float_list,
)


class _FakeEmbedding:
    def __init__(self, index: int, embedding):
        self.index = index
        self.embedding = embedding
        self.object = "embedding"


class _FakeUsage:
    def __init__(self, prompt_tokens: int, total_tokens: int):
        self.prompt_tokens = prompt_tokens
        self.total_tokens = total_tokens


class _FakeResponse:
    def __init__(self, data, usage):
        self.data = data
        self.model = "nomic-embed-text-v1.5"
        self.object = "list"
        self.usage = usage


def _make_response(vectors):
    data = [_FakeEmbedding(i, v) for i, v in enumerate(vectors)]
    usage = _FakeUsage(prompt_tokens=10, total_tokens=10)
    return _FakeResponse(data, usage)


class TestExtractVectors:
    def test_single_vector(self):
        resp = _make_response([[0.1, 0.2, 0.3]])
        result = extract_vectors(resp)
        assert len(result) == 1
        assert result[0] == [0.1, 0.2, 0.3]

    def test_multiple_vectors_ordered(self):
        resp = _make_response([[1.0], [2.0], [3.0]])
        # Shuffle the data order to verify sorting
        resp.data = [resp.data[2], resp.data[0], resp.data[1]]
        result = extract_vectors(resp)
        assert result == [[1.0], [2.0], [3.0]]

    def test_empty_response(self):
        resp = _make_response([])
        result = extract_vectors(resp)
        assert result == []


class TestExtractSingleVector:
    def test_returns_vector(self):
        resp = _make_response([[0.5, 0.6]])
        result = extract_single_vector(resp)
        assert result == [0.5, 0.6]

    def test_raises_on_multiple(self):
        resp = _make_response([[0.1], [0.2]])
        with pytest.raises(ValueError, match="Expected exactly 1"):
            extract_single_vector(resp)


class TestGetUsage:
    def test_returns_dict(self):
        resp = _make_response([[1.0]])
        usage = get_usage(resp)
        assert usage == {"prompt_tokens": 10, "total_tokens": 10}


class TestAsFloatList:
    def test_passthrough_list(self):
        assert _as_float_list([1.0, 2.0]) == [1.0, 2.0]

    def test_base64_decode(self):
        import base64
        import struct

        floats = [1.0, 2.0, 3.0]
        encoded = base64.b64encode(struct.pack(f"<{len(floats)}f", *floats)).decode()
        result = _as_float_list(encoded)
        assert len(result) == 3
        assert abs(result[0] - 1.0) < 1e-6
