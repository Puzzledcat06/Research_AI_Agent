"""
Embedding Layer — Sentence-transformer embedding with singleton model loading.
Converts text chunks and queries into dense vector representations.
"""

from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

import config
from utils.helpers import get_logger

logger = get_logger("embedder")

# Singleton model instance
_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    """Load the embedding model (singleton — only loads once)."""
    global _model
    if _model is None:
        logger.info(f"Loading embedding model: {config.EMBEDDING_MODEL}")
        _model = SentenceTransformer(config.EMBEDDING_MODEL)
        logger.info("Embedding model loaded successfully")
    return _model


def preload_model() -> None:
    """Pre-load the model at startup to avoid cold-start latency."""
    _get_model()


def embed_texts(texts: List[str]) -> np.ndarray:
    """
    Encode a list of text strings into embeddings.

    Args:
        texts: List of text strings to embed.

    Returns:
        numpy array of shape (len(texts), embedding_dim).
    """
    model = _get_model()
    logger.info(f"Embedding {len(texts)} texts...")

    embeddings = model.encode(
        texts,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,  # L2-normalize for cosine similarity
    )

    logger.info(f"Generated embeddings with shape {embeddings.shape}")
    return embeddings


def embed_query(query: str) -> np.ndarray:
    """
    Encode a single query string into an embedding.

    Args:
        query: The query string.

    Returns:
        numpy array of shape (1, embedding_dim).
    """
    model = _get_model()
    embedding = model.encode(
        [query],
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return embedding
