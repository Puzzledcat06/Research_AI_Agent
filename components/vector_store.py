"""
Vector Store — FAISS index for efficient similarity search.
Uses inner product on L2-normalized vectors (equivalent to cosine similarity).
"""

import numpy as np
import faiss

from utils.helpers import get_logger

logger = get_logger("vector_store")


def build_index(embeddings: np.ndarray) -> faiss.Index:
    """
    Build a FAISS index from embeddings.

    Uses IndexFlatIP (Inner Product) on already-normalized vectors,
    which is equivalent to cosine similarity search.

    Args:
        embeddings: numpy array of shape (n, dim), L2-normalized.

    Returns:
        A FAISS index ready for searching.
    """
    dimension = embeddings.shape[1]
    n_vectors = embeddings.shape[0]

    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings.astype(np.float32))

    logger.info(f"Built FAISS index: {n_vectors} vectors, dim={dimension}")
    return index


def search_index(
    index: faiss.Index,
    query_embedding: np.ndarray,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Search the FAISS index for the top-K most similar vectors.

    Args:
        index: The FAISS index to search.
        query_embedding: Query vector of shape (1, dim).
        top_k: Number of results to return.

    Returns:
        Tuple of (distances, indices) — both arrays of shape (1, top_k).
        Distances are cosine similarities (higher = more similar).
    """
    # Ensure we don't request more results than vectors in the index
    actual_k = min(top_k, index.ntotal)

    distances, indices = index.search(
        query_embedding.astype(np.float32), actual_k
    )

    logger.info(
        f"FAISS search: top-{actual_k} similarities = "
        f"{[f'{d:.3f}' for d in distances[0]]}"
    )

    return distances, indices
