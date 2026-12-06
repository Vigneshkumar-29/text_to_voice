"""Sentence-aware text chunking utilities for Text-to-Speech synthesis."""

from __future__ import annotations

import re

_SENTENCE_END_RE = re.compile(r'([.!?]+["\'\)\]]*)\s+')
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[,;:\u2014])\s+")
_WHITESPACE_RE = re.compile(r"\s+")


def _split_sentences(paragraph: str) -> list[str]:
    """Split a whitespace-normalized paragraph into individual sentences."""
    marked = _SENTENCE_END_RE.sub(r"\1\n", paragraph)
    return [part.strip() for part in marked.split("\n") if part.strip()]


def _split_oversized_segment(segment: str, max_chars: int) -> list[str]:
    """Split a single segment that exceeds `max_chars` at word or character boundaries."""
    words = segment.split(" ")
    chunks: list[str] = []
    current = ""

    for word in words:
        if not word:
            continue
        if len(word) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            for start in range(0, len(word), max_chars):
                chunks.append(word[start : start + max_chars])
            continue

        candidate = word if not current else f"{current} {word}"
        if len(candidate) <= max_chars:
            current = candidate
        else:
            chunks.append(current)
            current = word

    if current:
        chunks.append(current)

    return chunks


def _split_long_sentence(sentence: str, max_chars: int) -> list[str]:
    """Split an overlong sentence at clause punctuation before falling back to words."""
    clauses = [part.strip() for part in _CLAUSE_SPLIT_RE.split(sentence) if part.strip()]
    chunks: list[str] = []
    current = ""

    for clause in clauses:
        if len(clause) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_split_oversized_segment(clause, max_chars))
            continue

        candidate = clause if not current else f"{current} {clause}"
        if len(candidate) <= max_chars:
            current = candidate
        else:
            chunks.append(current)
            current = clause

    if current:
        chunks.append(current)

    return chunks


def chunk_text(text: str, max_chars: int = 450) -> list[str]:
    """Split `text` into TTS-ready chunks each at most `max_chars` characters long."""
    if max_chars <= 0:
        raise ValueError(f"max_chars must be > 0, got {max_chars}.")

    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return []

    paragraphs = [
        _WHITESPACE_RE.sub(" ", para).strip()
        for para in re.split(r"\n\s*\n", normalized)
    ]
    paragraphs = [para for para in paragraphs if para]

    chunks: list[str] = []
    current = ""

    for paragraph in paragraphs:
        for sentence in _split_sentences(paragraph):
            if len(sentence) > max_chars:
                if current:
                    chunks.append(current)
                    current = ""
                chunks.extend(_split_long_sentence(sentence, max_chars))
                continue

            candidate = sentence if not current else f"{current} {sentence}"
            if len(candidate) <= max_chars:
                current = candidate
            else:
                chunks.append(current)
                current = sentence

        if current:
            chunks.append(current)
            current = ""

    return chunks
