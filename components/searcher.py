"""
Search Layer — DuckDuckGo web search.
Returns diverse, relevant URLs for a given query.
"""

from dataclasses import dataclass
from typing import List
from urllib.parse import urlparse

from duckduckgo_search import DDGS

from utils.helpers import get_logger

logger = get_logger("searcher")

# Domains that typically have low-quality or inaccessible content
BLOCKED_DOMAINS = {
    "pinterest.com",
    "instagram.com",
    "facebook.com",
    "twitter.com",
    "x.com",
    "tiktok.com",
    "youtube.com",
    "reddit.com",
}


@dataclass
class SearchResult:
    """A single search result."""
    url: str
    title: str
    snippet: str


def search(query: str, num_results: int = 8) -> List[SearchResult]:
    """
    Search DuckDuckGo and return deduplicated results.

    Args:
        query: The search query string.
        num_results: Maximum number of results to return.

    Returns:
        List of SearchResult with url, title, and snippet.
    """
    logger.info(f"Searching for: '{query}' (requesting {num_results} results)")

    results: List[SearchResult] = []
    seen_domains: set = set()

    try:
        with DDGS() as ddgs:
            # Request extra results to account for filtering
            raw_results = list(ddgs.text(query, max_results=num_results * 2))

        for r in raw_results:
            if len(results) >= num_results:
                break

            url = r.get("href", "")
            title = r.get("title", "")
            snippet = r.get("body", "")

            if not url:
                continue

            # Extract domain for dedup and blocking
            domain = urlparse(url).netloc.lower()
            base_domain = ".".join(domain.split(".")[-2:])

            # Skip blocked domains
            if base_domain in BLOCKED_DOMAINS:
                logger.debug(f"Skipping blocked domain: {base_domain}")
                continue

            # Skip duplicate domains for diversity
            if base_domain in seen_domains:
                logger.debug(f"Skipping duplicate domain: {base_domain}")
                continue

            seen_domains.add(base_domain)
            results.append(SearchResult(url=url, title=title, snippet=snippet))

        logger.info(f"Found {len(results)} unique results")

    except Exception as e:
        logger.error(f"Search failed: {e}")

    return results
