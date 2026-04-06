"""
Centralized configuration for the Research Agent API.
All tunable parameters live here for easy adjustment.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ── API Keys ──────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# ── Search Settings ───────────────────────────────────────
SEARCH_RESULTS_COUNT = 8          # Number of URLs to fetch per query
SEARCH_REGION = "wt-wt"          # Worldwide search

# ── Scraper Settings ─────────────────────────────────────
MAX_SCRAPE_TIMEOUT = 10           # Seconds per URL
MAX_CONCURRENT_SCRAPES = 5        # Parallel scraping limit
MIN_CONTENT_LENGTH = 200          # Skip pages with less text than this

# ── Chunking Settings ────────────────────────────────────
CHUNK_SIZE = 1600                 # Characters (~400 tokens)
CHUNK_OVERLAP = 200               # Overlap in characters (~50 tokens)
MAX_CHUNKS_PER_SOURCE = 20        # Prevent one source from dominating
DEDUP_SIMILARITY_THRESHOLD = 0.85 # Jaccard similarity for dedup

# ── Embedding Settings ───────────────────────────────────
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384         # Output dim for MiniLM-L6-v2

# ── Retrieval Settings ───────────────────────────────────
TOP_K = 5                        # Number of chunks to retrieve
MIN_SIMILARITY_THRESHOLD = 0.25  # Minimum cosine similarity to include

# ── LLM Settings ─────────────────────────────────────────
LLM_MODEL = "llama-3.3-70b-versatile"
LLM_TEMPERATURE = 0.1
LLM_MAX_TOKENS = 1024
LLM_MAX_RETRIES = 3

# ── Confidence Thresholds ────────────────────────────────
HIGH_CONFIDENCE_MIN_CHUNKS = 4
HIGH_CONFIDENCE_MIN_SIM = 0.5
MEDIUM_CONFIDENCE_MIN_CHUNKS = 2
