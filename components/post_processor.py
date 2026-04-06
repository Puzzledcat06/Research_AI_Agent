"""
Post-Processing Layer — Structures the LLM output into a clean API response.
Calculates confidence, maps sources, and builds the final ResearchResponse.
"""

from typing import List

from components.retriever import RetrievedChunk
from models.response import ResearchResponse, SourceInfo
from utils.helpers import get_logger, truncate

import config

logger = get_logger("post_processor")

# Phrases that indicate the LLM couldn't answer from context
UNCERTAINTY_PHRASES = [
    "not enough information",
    "insufficient information",
    "cannot determine",
    "unable to provide",
    "no relevant information",
    "context does not contain",
    "sources do not",
]


def _calculate_confidence(
    retrieved_chunks: List[RetrievedChunk],
    llm_answer: str,
) -> str:
    """
    Determine confidence level based on:
    - Number of relevant chunks retrieved
    - Average similarity score
    - Whether the LLM expressed uncertainty
    """
    # Check if LLM expressed uncertainty
    answer_lower = llm_answer.lower()
    for phrase in UNCERTAINTY_PHRASES:
        if phrase in answer_lower:
            return "low"

    num_chunks = len(retrieved_chunks)
    avg_similarity = (
        sum(c.similarity for c in retrieved_chunks) / num_chunks
        if num_chunks > 0
        else 0
    )

    if (
        num_chunks >= config.HIGH_CONFIDENCE_MIN_CHUNKS
        and avg_similarity >= config.HIGH_CONFIDENCE_MIN_SIM
    ):
        return "high"
    elif num_chunks >= config.MEDIUM_CONFIDENCE_MIN_CHUNKS:
        return "medium"
    else:
        return "low"


def _build_sources(retrieved_chunks: List[RetrievedChunk]) -> List[SourceInfo]:
    """
    Build deduplicated source list from retrieved chunks.
    Groups by URL and keeps the most relevant chunk per source.
    """
    # Group chunks by URL, keep highest similarity per URL
    best_per_url: dict[str, RetrievedChunk] = {}
    for chunk in retrieved_chunks:
        url = chunk.source_url
        if url not in best_per_url or chunk.similarity > best_per_url[url].similarity:
            best_per_url[url] = chunk

    sources = []
    for url, chunk in best_per_url.items():
        sources.append(SourceInfo(
            url=url,
            title=chunk.source_title or "Untitled",
            relevant_chunk=truncate(chunk.text, max_length=300),
        ))

    return sources


def build_response(
    query: str,
    llm_answer: str,
    retrieved_chunks: List[RetrievedChunk],
    total_chunks: int,
    processing_time: float,
) -> ResearchResponse:
    """
    Construct the final structured API response.

    Args:
        query: Original user query.
        llm_answer: Raw LLM-generated answer.
        retrieved_chunks: Chunks used as context for the LLM.
        total_chunks: Total number of chunks across all sources.
        processing_time: Total pipeline execution time in seconds.

    Returns:
        A complete ResearchResponse object.
    """
    confidence = _calculate_confidence(retrieved_chunks, llm_answer)
    sources = _build_sources(retrieved_chunks)

    logger.info(
        f"Response built — confidence: {confidence}, "
        f"sources: {len(sources)}, time: {processing_time:.2f}s"
    )

    return ResearchResponse(
        query=query,
        summary=llm_answer,
        sources=sources,
        confidence=confidence,
        total_chunks_analyzed=total_chunks,
        processing_time_seconds=round(processing_time, 2),
    )
