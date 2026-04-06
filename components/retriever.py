"""
Retriever — Combines embedding + vector search to find top-K relevant chunks.
Filters results by minimum similarity threshold.
"""

from dataclasses import dataclass
from typing import List

from components.chunker import TextChunk
from components.embedder import embed_texts, embed_query
from components.vector_store import build_index, search_index

import config
from utils.helpers import get_logger

logger = get_logger("retriever")


@dataclass
class RetrievedChunk:
    """A chunk that was retrieved as relevant, with its similarity score."""
    text: str
    source_url: str
    source_title: str
    similarity: float


def retrieve(
    query: str,
    chunks: List[TextChunk],
    top_k: int = config.TOP_K,
) -> List[RetrievedChunk]:
    """
    Embed chunks, build index, and retrieve top-K relevant chunks for a query.

    Args:
        query: The user's research question.
        chunks: All text chunks from scraped sources.
        top_k: Number of top results to retrieve.

    Returns:
        List of RetrievedChunk sorted by similarity (highest first).
    """
    if not chunks:
        logger.warning("No chunks to retrieve from")
        return []

    # Embed all chunks
    chunk_texts = [c.text for c in chunks]
    chunk_embeddings = embed_texts(chunk_texts)

    # Embed the query
    query_embedding = embed_query(query)

    # Build FAISS index and search
    index = build_index(chunk_embeddings)
    distances, indices = search_index(index, query_embedding, top_k)

    # Collect results above the similarity threshold
    results: List[RetrievedChunk] = []
    for sim, idx in zip(distances[0], indices[0]):
        if idx < 0:  # FAISS returns -1 for empty slots
            continue
        if sim < config.MIN_SIMILARITY_THRESHOLD:
            logger.debug(f"Skipping chunk {idx} — similarity {sim:.3f} below threshold")
            continue

        chunk = chunks[idx]
        results.append(RetrievedChunk(
            text=chunk.text,
            source_url=chunk.source_url,
            source_title=chunk.source_title,
            similarity=float(sim),
        ))

    logger.info(
        f"Retrieved {len(results)} chunks above threshold "
        f"({config.MIN_SIMILARITY_THRESHOLD})"
    )

    return results
