"""Unit tests for the input preparation module."""

import pytest

from src.utils.input_prep import prepare_input, chunk_text


class TestPrepareInput:
    def test_single_string(self):
        assert prepare_input("  hello  ") == "hello"

    def test_list_of_strings(self):
        result = prepare_input(["  a ", " b  "])
        assert result == ["a", "b"]

    def test_empty_string_raises(self):
        with pytest.raises(ValueError, match="must not be empty"):
            prepare_input("   ")

    def test_empty_item_in_list_raises(self):
        with pytest.raises(ValueError, match="index 1"):
            prepare_input(["ok", "  "])

    def test_empty_list_raises(self):
        with pytest.raises(ValueError, match="at least one"):
            prepare_input([])


class TestChunkText:
    def test_short_text_no_split(self):
        text = "Hello world"
        chunks = chunk_text(text, max_tokens=100)
        assert chunks == [text]

    def test_long_text_splits(self):
        words = ["word"] * 10000
        text = " ".join(words)
        chunks = chunk_text(text, max_tokens=1000, overlap=100)
        assert len(chunks) > 1
        # Each chunk should be non-empty
        for c in chunks:
            assert len(c) > 0
