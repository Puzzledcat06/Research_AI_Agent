"""
Scraper Layer — Async web page scraping using httpx + BeautifulSoup.
Extracts clean paragraph text from web pages in parallel.
"""

import asyncio
from dataclasses import dataclass, field
from typing import List

import httpx
from bs4 import BeautifulSoup

import config
from utils.helpers import get_logger, clean_text

logger = get_logger("scraper")

# Elements to remove before extracting text
NOISE_TAGS = [
    "script", "style", "nav", "footer", "header",
    "aside", "form", "button", "iframe", "noscript",
    "svg", "img", "video", "audio",
]

# Tags that typically contain main content
CONTENT_TAGS = ["p", "article", "main", "section", "div"]


@dataclass
class ScrapedPage:
    """Result of scraping a single URL."""
    url: str
    title: str
    text: str
    char_count: int = field(init=False)
    success: bool = True

    def __post_init__(self):
        self.char_count = len(self.text)


async def _scrape_single(
    client: httpx.AsyncClient, url: str, semaphore: asyncio.Semaphore
) -> ScrapedPage:
    """Scrape a single URL with timeout and error handling."""
    async with semaphore:
        try:
            logger.info(f"Scraping: {url}")
            response = await client.get(
                url,
                timeout=config.MAX_SCRAPE_TIMEOUT,
                follow_redirects=True,
            )
            response.raise_for_status()

            soup = BeautifulSoup(response.text, "html.parser")

            # Extract page title
            title_tag = soup.find("title")
            title = title_tag.get_text(strip=True) if title_tag else ""

            # Remove noise elements
            for tag in NOISE_TAGS:
                for element in soup.find_all(tag):
                    element.decompose()

            # Try to find main content area first
            main_content = soup.find("main") or soup.find("article")

            if main_content:
                paragraphs = main_content.find_all("p")
            else:
                paragraphs = soup.find_all("p")

            # Extract and clean text
            texts = []
            for p in paragraphs:
                text = p.get_text(separator=" ", strip=True)
                if len(text) > 30:  # Skip very short paragraphs (nav items, etc.)
                    texts.append(text)

            full_text = clean_text("\n\n".join(texts))

            if len(full_text) < config.MIN_CONTENT_LENGTH:
                logger.warning(f"Too little content from {url} ({len(full_text)} chars)")
                return ScrapedPage(url=url, title=title, text="", success=False)

            logger.info(f"Scraped {len(full_text)} chars from {url}")
            return ScrapedPage(url=url, title=title, text=full_text)

        except httpx.TimeoutException:
            logger.warning(f"Timeout scraping {url}")
            return ScrapedPage(url=url, title="", text="", success=False)
        except httpx.HTTPStatusError as e:
            logger.warning(f"HTTP {e.response.status_code} from {url}")
            return ScrapedPage(url=url, title="", text="", success=False)
        except Exception as e:
            logger.warning(f"Failed to scrape {url}: {e}")
            return ScrapedPage(url=url, title="", text="", success=False)


async def scrape_urls(urls: List[str]) -> List[ScrapedPage]:
    """
    Scrape multiple URLs in parallel with concurrency limiting.

    Args:
        urls: List of URLs to scrape.

    Returns:
        List of ScrapedPage results (includes failed ones with success=False).
    """
    semaphore = asyncio.Semaphore(config.MAX_CONCURRENT_SCRAPES)

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.5",
    }

    async with httpx.AsyncClient(headers=headers) as client:
        tasks = [_scrape_single(client, url, semaphore) for url in urls]
        results = await asyncio.gather(*tasks)

    successful = [r for r in results if r.success]
    logger.info(f"Successfully scraped {len(successful)}/{len(urls)} URLs")

    return list(results)
