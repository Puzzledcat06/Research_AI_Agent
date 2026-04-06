"""
Chunking Layer — Sentence-aware text splitting with overlap.
Maintains semantic coherence and tags chunks with source metadata.
"""

import re
from dataclasses import dataclass
from typing import List

import config
from utils.helpers import get_logger

logger = get_logger("chunker")


@dataclass
class TextChunk:
    """A text chunk with source metadata for traceability."""
    text: str
    source_url: str
    source_title: str
    chunk_index: int


def _split_into_sentences(text: str) -> List[str]:
    """Split text into sentences using regex."""
    # Split on sentence-ending punctuation followed by space or newline
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if s.strip()]


def _jaccard_similarity(a: str, b: str) -> float:
    """Calculate Jaccard similarity between two texts (word-level)."""
    words_a = set(a.lower().split())
    words_b = set(b.lower().split())
    if not words_a or not words_b:
        return 0.0
    intersection = words_a & words_b
    union = words_a | words_b
    return len(intersection) / len(union)


def chunk_text(
    text: str,
    source_url: str,
    source_title: str,
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
) -> List[TextChunk]:
    """
    Split text into overlapping chunks at sentence boundaries.

    Args:
        text: The full text to chunk.
        source_url: URL the text came from (for traceability).
        source_title: Title of the source page.
        chunk_size: Target chunk size in characters.
        chunk_overlap: Overlap between consecutive chunks in characters.

    Returns:
        List of TextChunk objects.
    """
    if not text.strip():
        return []

    sentences = _split_into_sentences(text)
    if not sentences:
        return []

    chunks: List[TextChunk] = []
    current_chunk: List[str] = []
    current_length = 0
    chunk_index = 0

    for sentence in sentences:
        sentence_length = len(sentence)

        # If adding this sentence exceeds chunk size, finalize current chunk
        if current_length + sentence_length > chunk_size and current_chunk:
            chunk_text_str = " ".join(current_chunk)
            chunks.append(TextChunk(
                text=chunk_text_str,
                source_url=source_url,
                source_title=source_title,
                chunk_index=chunk_index,
            ))
            chunk_index += 1

            # Calculate overlap: keep trailing sentences that fit in overlap
            overlap_chars = 0
            overlap_sentences: List[str] = []
            for s in reversed(current_chunk):
                if overlap_chars + len(s) <= chunk_overlap:
                    overlap_sentences.insert(0, s)
                    overlap_chars += len(s)
                else:
                    break

            current_chunk = overlap_sentences
            current_length = overlap_chars

        current_chunk.append(sentence)
        current_length += sentence_length

    # Don't forget the last chunk
    if current_chunk:
        chunk_text_str = " ".join(current_chunk)
        if len(chunk_text_str) > 50:  # Skip tiny trailing chunks
            chunks.append(TextChunk(
                text=chunk_text_str,
                source_url=source_url,
                source_title=source_title,
                chunk_index=chunk_index,
            ))

    # Limit chunks per source
    chunks = chunks[: config.MAX_CHUNKS_PER_SOURCE]

    logger.info(
        f"Created {len(chunks)} chunks from {source_url} "
        f"(avg {sum(len(c.text) for c in chunks) // max(len(chunks), 1)} chars)"
    )

    return chunks


def deduplicate_chunks(
    chunks: List[TextChunk],
    threshold: float = config.DEDUP_SIMILARITY_THRESHOLD,
) -> List[TextChunk]:
    """
    Remove near-duplicate chunks using Jaccard similarity.

    Args:
        chunks: List of all chunks from all sources.
        threshold: Jaccard similarity above which a chunk is considered duplicate.

    Returns:
        Deduplicated list of chunks.
    """
    if not chunks:
        return []

    unique: List[TextChunk] = [chunks[0]]

    for candidate in chunks[1:]:
        is_duplicate = False
        for existing in unique:
            if _jaccard_similarity(candidate.text, existing.text) > threshold:
                is_duplicate = True
                break
        if not is_duplicate:
            unique.append(candidate)

    removed = len(chunks) - len(unique)
    if removed > 0:
        logger.info(f"Deduplicated: removed {removed} near-duplicate chunks")

    return unique
