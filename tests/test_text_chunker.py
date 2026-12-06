"""Unit tests for sentence-aware text chunking."""

from __future__ import annotations

import pytest

from src.utils.text_chunker import chunk_text


def test_chunk_text_empty_and_validation() -> None:
    assert chunk_text("") == []
    assert chunk_text("   \n\n\t  ") == []

    with pytest.raises(ValueError, match="max_chars"):
        chunk_text("Hello", max_chars=0)


def test_chunk_text_respects_paragraphs_and_sentences() -> None:
    text = (
        'He said, "First sentence." Second sentence!\n\n'
        "Third sentence? Fourth sentence."
    )
    chunks = chunk_text(text, max_chars=45)

    assert chunks == [
        'He said, "First sentence." Second sentence!',
        "Third sentence? Fourth sentence.",
    ]
    assert all(len(c) <= 45 for c in chunks)


def test_chunk_text_splits_long_sentences_and_words() -> None:
    sentence = (
        "When building reliable audio pipelines, we split clauses cleanly; "
        "otherwise requests might fail on very long inputs."
    )
    chunks = chunk_text(sentence, max_chars=50)
    assert len(chunks) >= 3
    assert all(0 < len(c) <= 50 for c in chunks)

    long_token = "a" * 125
    token_chunks = chunk_text(long_token, max_chars=50)
    assert token_chunks == ["a" * 50, "a" * 50, "a" * 25]
