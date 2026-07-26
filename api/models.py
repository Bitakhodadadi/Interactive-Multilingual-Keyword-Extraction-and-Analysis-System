"""
Pydantic models for the Keyword Extraction API.
"""

from typing import Optional, Literal
from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    """Request body for the /analyze endpoint."""
    text: str = Field(
        ...,
        min_length=1,
        description="The input text to analyze (English or Persian)."
    )
    language: Optional[Literal["en", "fa", "auto"]] = Field(
        default=None,
        description="Language: 'en', 'fa', 'auto', or omit to auto-detect."
    )
    top_n: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Number of top keywords to return for each method."
    )
    save_to_db: bool = Field(
        default=False,
        description="Whether to save the analysis results to the database."
    )


class KeywordItem(BaseModel):
    """A single keyword with its score."""
    keyword: str
    score: float


class ClusterInfo(BaseModel):
    """Cluster prediction result."""
    cluster_id: Optional[int] = None
    cluster_keywords: list[str] = []
    confidence: float = 0.0
    status: str = "ok"  # "ok" or "low_confidence"


class AnalyzeResponse(BaseModel):
    """Response body for the /analyze endpoint."""
    language: str
    preprocessed_text: str
    rake_keywords: list[KeywordItem]
    tfidf_keywords: list[KeywordItem]
    fusion_keywords: list[KeywordItem]
    cluster: Optional[ClusterInfo] = None


class HealthResponse(BaseModel):
    """Response body for the /health endpoint."""
    status: str
    models_loaded: dict
    database_connected: bool


class RootResponse(BaseModel):
    """Response body for the root endpoint."""
    name: str
    version: str
    description: str
    endpoints: dict
