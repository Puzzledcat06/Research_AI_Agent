"""
LLM Layer — Groq API integration for context-grounded generation.
Uses a strict RAG prompt to prevent hallucination.
Supports both regular and streaming modes.
"""

import time
from typing import Generator
from groq import Groq

import config
from utils.helpers import get_logger

logger = get_logger("llm")

# ── RAG Prompt Template ──────────────────────────────────
SYSTEM_PROMPT = """You are a research assistant. Your job is to provide accurate, well-structured answers based ONLY on the provided context from web sources.

STRICT RULES:
1. Answer ONLY using the information in the CONTEXT below.
2. If the context does not contain enough information to answer the question, respond with: "Not enough information available from the sources to provide a complete answer."
3. Do NOT make up facts or use your own prior knowledge.
4. Cite which source(s) you are drawing from when making claims.
5. If sources conflict, mention the disagreement.

Provide a comprehensive, well-structured answer that includes:
- A clear, direct summary answering the question
- Key findings from the sources
- Any caveats or limitations in the available information"""

USER_PROMPT_TEMPLATE = """CONTEXT (from web research):
{context}

---

QUESTION: {query}

Provide your research-based answer:"""


def _build_messages(query: str, context_chunks: list[dict]) -> list[dict]:
    """Build the chat messages for the LLM call."""
    context_parts = []
    for i, chunk in enumerate(context_chunks, 1):
        context_parts.append(
            f"[Source {i}: {chunk['source_title']}]\n"
            f"URL: {chunk['source_url']}\n"
            f"Content: {chunk['text']}\n"
        )

    context_str = "\n---\n".join(context_parts)
    user_prompt = USER_PROMPT_TEMPLATE.format(context=context_str, query=query)

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def generate_answer(query: str, context_chunks: list[dict]) -> str:
    """
    Generate a grounded answer using Groq LLM with retrieved context.

    Args:
        query: The user's research question.
        context_chunks: List of dicts with 'text', 'source_url', 'source_title'.

    Returns:
        The LLM-generated answer string.
    """
    if not config.GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY is not set. Check your .env file.")

    messages = _build_messages(query, context_chunks)
    client = Groq(api_key=config.GROQ_API_KEY)

    # Retry logic with exponential backoff
    for attempt in range(1, config.LLM_MAX_RETRIES + 1):
        try:
            logger.info(f"Calling Groq API (attempt {attempt}/{config.LLM_MAX_RETRIES})")

            completion = client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=messages,
                temperature=config.LLM_TEMPERATURE,
                max_tokens=config.LLM_MAX_TOKENS,
            )

            answer = completion.choices[0].message.content
            logger.info(f"LLM response received ({len(answer)} chars)")
            return answer

        except Exception as e:
            logger.error(f"Groq API error (attempt {attempt}): {e}")
            if attempt < config.LLM_MAX_RETRIES:
                wait_time = 2 ** attempt
                logger.info(f"Retrying in {wait_time}s...")
                time.sleep(wait_time)
            else:
                logger.error("All LLM retries exhausted")
                return (
                    "Unable to generate a research answer at this time. "
                    "The language model service is temporarily unavailable."
                )


def generate_answer_stream(query: str, context_chunks: list[dict]) -> Generator[str, None, None]:
    """
    Stream a grounded answer token-by-token using Groq LLM.

    Args:
        query: The user's research question.
        context_chunks: List of dicts with 'text', 'source_url', 'source_title'.

    Yields:
        Individual text tokens as they arrive from the LLM.
    """
    if not config.GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY is not set. Check your .env file.")

    messages = _build_messages(query, context_chunks)
    client = Groq(api_key=config.GROQ_API_KEY)

    try:
        logger.info("Calling Groq API (streaming mode)")

        stream = client.chat.completions.create(
            model=config.LLM_MODEL,
            messages=messages,
            temperature=config.LLM_TEMPERATURE,
            max_tokens=config.LLM_MAX_TOKENS,
            stream=True,
        )

        for chunk in stream:
            delta = chunk.choices[0].delta
            if delta.content:
                yield delta.content

    except Exception as e:
        logger.error(f"Groq streaming error: {e}")
        yield f"\n\n[Error: {str(e)}]"
