"""Pydantic response schemas for the Research Agent API."""

from typing import List
from pydantic import BaseModel, Field


class SourceInfo(BaseModel):
    """A single source used in the research answer."""

    url: str = Field(description="URL of the source page.")
    title: str = Field(description="Title of the source page.")
    relevant_chunk: str = Field(description="The text chunk used from this source.")


class ResearchResponse(BaseModel):
    """Output schema returned by the /research endpoint."""

    query: str = Field(description="The original research query.")
    summary: str = Field(description="LLM-generated research answer.")
    sources: List[SourceInfo] = Field(description="Sources that informed the answer.")
    confidence: str = Field(description="Confidence level: high, medium, or low.")
    total_chunks_analyzed: int = Field(description="Total text chunks processed.")
    processing_time_seconds: float = Field(description="Total pipeline time in seconds.")
