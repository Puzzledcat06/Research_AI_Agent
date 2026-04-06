"""Pydantic request schemas for the Research Agent API."""

from pydantic import BaseModel, Field


class ResearchRequest(BaseModel):
    """Input schema for the /research endpoint."""

    query: str = Field(
        ...,
        min_length=3,
        max_length=500,
        description="The research question to investigate.",
        examples=["What are the latest advances in quantum computing?"],
    )
    num_sources: int = Field(
        default=8,
        ge=1,
        le=20,
        description="Number of web sources to search and scrape.",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of most-relevant chunks to retrieve for the LLM.",
    )
