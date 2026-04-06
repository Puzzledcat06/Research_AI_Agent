"""
Query Rewriter — Uses Groq LLM to expand and optimize user queries
before searching. The agent "thinks" before it acts.
"""

from groq import Groq

import config
from utils.helpers import get_logger

logger = get_logger("query_rewriter")

REWRITE_PROMPT = """You are a search query optimizer. Given a user's research question, generate an improved search query that will return better web results.

Rules:
1. Expand abbreviations and acronyms
2. Add relevant technical terms and synonyms
3. Keep it concise (under 15 words)
4. Remove filler words
5. Return ONLY the optimized query, nothing else — no quotes, no explanation

Example:
User: "Why is the sky blue?"
Optimized: Rayleigh scattering atmosphere blue sky wavelength light physics explanation

User: "How does RAG work?"
Optimized: retrieval augmented generation RAG architecture pipeline vector search LLM"""


def rewrite_query(original_query: str) -> str:
    """
    Use LLM to rewrite/expand a user query into better search terms.

    Args:
        original_query: The user's original research question.

    Returns:
        An optimized search query string.
    """
    if not config.GROQ_API_KEY:
        logger.warning("No API key — skipping query rewriting")
        return original_query

    try:
        client = Groq(api_key=config.GROQ_API_KEY)

        completion = client.chat.completions.create(
            model="llama-3.1-8b-instant",  # Fast model for quick rewriting
            messages=[
                {"role": "system", "content": REWRITE_PROMPT},
                {"role": "user", "content": f"User query: \"{original_query}\""},
            ],
            temperature=0.3,
            max_tokens=60,
        )

        rewritten = completion.choices[0].message.content.strip().strip('"\'')

        if not rewritten or len(rewritten) < 5:
            logger.warning("Rewritten query too short, using original")
            return original_query

        logger.info(f"Query rewritten: '{original_query}' -> '{rewritten}'")
        return rewritten

    except Exception as e:
        logger.error(f"Query rewriting failed: {e}, using original query")
        return original_query
