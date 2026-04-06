"""
Orchestrator — Controls the entire research pipeline end-to-end.
Executes: rewrite -> search -> scrape -> chunk -> embed -> retrieve -> generate -> respond
Supports both regular and streaming (SSE) modes.
"""

import asyncio
import json
import time
from typing import AsyncGenerator, List

from components.query_rewriter import rewrite_query
from components.searcher import search
from components.scraper import scrape_urls
from components.chunker import chunk_text, deduplicate_chunks, TextChunk
from components.retriever import retrieve, RetrievedChunk
from components.llm import generate_answer, generate_answer_stream
from components.post_processor import build_response

from models.request import ResearchRequest
from models.response import ResearchResponse
from utils.helpers import get_logger, timer

logger = get_logger("orchestrator")


async def run_research_pipeline(request: ResearchRequest) -> ResearchResponse:
    """
    Execute the full research pipeline for a given query.

    Steps:
        0. Rewrite -> optimize query for better search results
        1. Search -> get URLs + titles
        2. Scrape -> parallel async scraping with timeout/retry
        3. Chunk -> split scraped text into semantic chunks
        4. Embed + Index -> generate vectors, build FAISS index
        5. Retrieve -> query index for top-K relevant chunks
        6. Generate -> send query + context to Groq LLM
        7. Post-process -> structure response with sources + confidence

    Args:
        request: The validated ResearchRequest.

    Returns:
        A complete ResearchResponse.
    """
    pipeline_start = time.perf_counter()
    query = request.query

    logger.info(f"{'=' * 60}")
    logger.info(f"Starting research pipeline for: '{query}'")
    logger.info(f"{'=' * 60}")

    # -- Step 0: Query Rewriting --
    with timer("Query Rewriting", logger):
        search_query = rewrite_query(query)

    # -- Step 1: Search --
    with timer("Web Search", logger):
        search_results = search(search_query, num_results=request.num_sources)

    if not search_results:
        processing_time = time.perf_counter() - pipeline_start
        return ResearchResponse(
            query=query,
            summary="No search results found for this query. Please try rephrasing.",
            sources=[],
            confidence="low",
            total_chunks_analyzed=0,
            processing_time_seconds=round(processing_time, 2),
        )

    # -- Step 2: Scrape --
    urls = [r.url for r in search_results]
    url_titles = {r.url: r.title for r in search_results}

    with timer("Web Scraping", logger):
        scraped_pages = await scrape_urls(urls)

    successful_pages = [p for p in scraped_pages if p.success and p.text]

    if not successful_pages:
        processing_time = time.perf_counter() - pipeline_start
        return ResearchResponse(
            query=query,
            summary="Could not scrape any web pages. Sources may be unavailable.",
            sources=[],
            confidence="low",
            total_chunks_analyzed=0,
            processing_time_seconds=round(processing_time, 2),
        )

    logger.info(f"{len(successful_pages)} pages scraped successfully")

    # -- Step 3: Chunk --
    with timer("Text Chunking", logger):
        all_chunks: List[TextChunk] = []
        for page in successful_pages:
            title = page.title or url_titles.get(page.url, "Untitled")
            chunks = chunk_text(
                text=page.text,
                source_url=page.url,
                source_title=title,
            )
            all_chunks.extend(chunks)

        all_chunks = deduplicate_chunks(all_chunks)

    total_chunks = len(all_chunks)
    logger.info(f"Total chunks after dedup: {total_chunks}")

    if not all_chunks:
        processing_time = time.perf_counter() - pipeline_start
        return ResearchResponse(
            query=query,
            summary="Scraped pages did not contain enough meaningful content.",
            sources=[],
            confidence="low",
            total_chunks_analyzed=0,
            processing_time_seconds=round(processing_time, 2),
        )

    # -- Step 4 & 5: Embed + Retrieve --
    with timer("Embedding & Retrieval", logger):
        retrieved_chunks = retrieve(
            query=query,
            chunks=all_chunks,
            top_k=request.top_k,
        )

    logger.info(f"Retrieved {len(retrieved_chunks)} relevant chunks")

    if not retrieved_chunks:
        processing_time = time.perf_counter() - pipeline_start
        return ResearchResponse(
            query=query,
            summary="No sufficiently relevant content found in the sources.",
            sources=[],
            confidence="low",
            total_chunks_analyzed=total_chunks,
            processing_time_seconds=round(processing_time, 2),
        )

    # -- Step 6: Generate --
    with timer("LLM Generation", logger):
        context_for_llm = [
            {
                "text": chunk.text,
                "source_url": chunk.source_url,
                "source_title": chunk.source_title,
            }
            for chunk in retrieved_chunks
        ]
        llm_answer = generate_answer(query=query, context_chunks=context_for_llm)

    # -- Step 7: Post-Process --
    processing_time = time.perf_counter() - pipeline_start

    with timer("Post-Processing", logger):
        response = build_response(
            query=query,
            llm_answer=llm_answer,
            retrieved_chunks=retrieved_chunks,
            total_chunks=total_chunks,
            processing_time=processing_time,
        )

    logger.info(f"{'=' * 60}")
    logger.info(f"Pipeline complete in {processing_time:.2f}s")
    logger.info(f"   Confidence: {response.confidence}")
    logger.info(f"   Sources: {len(response.sources)}")
    logger.info(f"{'=' * 60}")

    return response


# -- Streaming Pipeline --

async def run_research_pipeline_stream(request: ResearchRequest) -> AsyncGenerator[str, None]:
    """
    Execute the research pipeline and stream results via SSE.

    Yields SSE-formatted events for each pipeline step and
    streams the LLM answer token-by-token.
    """
    pipeline_start = time.perf_counter()
    query = request.query

    def sse_event(event: str, data: dict) -> str:
        """Format a Server-Sent Event."""
        return f"event: {event}\ndata: {json.dumps(data)}\n\n"

    # -- Step 0: Query Rewriting --
    yield sse_event("status", {"step": 0, "label": "Rewriting query...", "icon": "brain"})
    search_query = rewrite_query(query)
    yield sse_event("rewrite", {"original": query, "rewritten": search_query})

    # -- Step 1: Search --
    yield sse_event("status", {"step": 1, "label": "Searching the web...", "icon": "search"})
    search_results = search(search_query, num_results=request.num_sources)

    if not search_results:
        yield sse_event("error", {"message": "No search results found. Try rephrasing."})
        yield sse_event("done", {"processing_time": round(time.perf_counter() - pipeline_start, 2)})
        return

    yield sse_event("search_results", {
        "count": len(search_results),
        "urls": [{"url": r.url, "title": r.title} for r in search_results],
    })

    # -- Step 2: Scrape --
    yield sse_event("status", {"step": 2, "label": f"Scraping {len(search_results)} pages...", "icon": "page"})
    urls = [r.url for r in search_results]
    url_titles = {r.url: r.title for r in search_results}
    scraped_pages = await scrape_urls(urls)
    successful_pages = [p for p in scraped_pages if p.success and p.text]

    if not successful_pages:
        yield sse_event("error", {"message": "Could not scrape any web pages."})
        yield sse_event("done", {"processing_time": round(time.perf_counter() - pipeline_start, 2)})
        return

    yield sse_event("scrape_results", {
        "scraped": len(successful_pages),
        "total": len(urls),
        "total_chars": sum(p.char_count for p in successful_pages),
    })

    # -- Step 3: Chunk --
    yield sse_event("status", {"step": 3, "label": "Chunking text...", "icon": "chunk"})
    all_chunks: List[TextChunk] = []
    for page in successful_pages:
        title = page.title or url_titles.get(page.url, "Untitled")
        chunks = chunk_text(text=page.text, source_url=page.url, source_title=title)
        all_chunks.extend(chunks)
    all_chunks = deduplicate_chunks(all_chunks)
    total_chunks = len(all_chunks)

    if not all_chunks:
        yield sse_event("error", {"message": "Not enough meaningful content in sources."})
        yield sse_event("done", {"processing_time": round(time.perf_counter() - pipeline_start, 2)})
        return

    yield sse_event("chunk_results", {"total_chunks": total_chunks})

    # -- Step 4 & 5: Embed + Retrieve --
    yield sse_event("status", {"step": 4, "label": "Embedding & retrieving...", "icon": "target"})
    retrieved_chunks = retrieve(query=query, chunks=all_chunks, top_k=request.top_k)

    if not retrieved_chunks:
        yield sse_event("error", {"message": "No relevant content found."})
        yield sse_event("done", {"processing_time": round(time.perf_counter() - pipeline_start, 2)})
        return

    yield sse_event("retrieval_results", {
        "retrieved": len(retrieved_chunks),
        "avg_similarity": round(sum(c.similarity for c in retrieved_chunks) / len(retrieved_chunks), 3),
    })

    # -- Step 6: Stream LLM Answer --
    yield sse_event("status", {"step": 5, "label": "Generating answer...", "icon": "sparkle"})

    context_for_llm = [
        {"text": c.text, "source_url": c.source_url, "source_title": c.source_title}
        for c in retrieved_chunks
    ]

    full_answer = ""
    for token in generate_answer_stream(query=query, context_chunks=context_for_llm):
        full_answer += token
        yield sse_event("token", {"text": token})

    # -- Step 7: Final results --
    processing_time = time.perf_counter() - pipeline_start

    response = build_response(
        query=query,
        llm_answer=full_answer,
        retrieved_chunks=retrieved_chunks,
        total_chunks=total_chunks,
        processing_time=processing_time,
    )

    yield sse_event("sources", {
        "sources": [s.model_dump() for s in response.sources],
        "confidence": response.confidence,
    })

    yield sse_event("done", {
        "processing_time": round(processing_time, 2),
        "total_chunks_analyzed": total_chunks,
        "confidence": response.confidence,
    })
