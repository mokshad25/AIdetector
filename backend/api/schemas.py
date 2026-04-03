# api/schemas.py
# Pydantic models define the exact shape of every request and response.
# This gives us automatic validation + auto-generated API docs for free.

from pydantic import BaseModel, Field, field_validator
from typing import Optional


class AnalyzeRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=20,
        max_length=50000,
        description="Text to analyze for AI authorship",
    )
    
    @field_validator("text")
    @classmethod
    def text_must_not_be_empty(cls, v):
        if not v.strip():
            raise ValueError("Text cannot be empty or whitespace only.")
        return v


class BatchAnalyzeRequest(BaseModel):
    texts: list[str] = Field(
        ...,
        min_length=1,
        max_length=20,
        description="List of texts to analyze (max 20)",
    )


class SentenceScore(BaseModel):
    sentence: str
    ai_probability: float
    reliable: bool


class ExplanationReason(BaseModel):
    signal: str
    detail: str
    weight: str  # "high", "medium", "low"


class Explanation(BaseModel):
    verdict: str
    ai_probability: float
    reasons: list[ExplanationReason]
    top_suspicious_sentences: list[SentenceScore]
    uncertainty_note: str


class ScoreBreakdown(BaseModel):
    bert_score: float
    stylometric_score: float
    bert_weight: float
    stylometric_weight: float


class AnalyzeResponse(BaseModel):
    ai_probability: float = Field(
        description="Final calibrated probability (0-1) that text is AI-generated"
    )
    is_ai: bool = Field(
        description="True if probability exceeds confidence threshold"
    )
    verdict: str = Field(
        description="Human-readable classification label"
    )
    confidence_threshold: float
    scores: ScoreBreakdown
    stylometric_features: dict
    sentence_scores: list[SentenceScore]
    explanation: Explanation
    chunks_analyzed: int
    word_count: int
    character_count: int


class BatchAnalyzeResponse(BaseModel):
    results: list[AnalyzeResponse]
    total: int


class HealthResponse(BaseModel):
    model_config = {"protected_namespaces": ()}  # ← add this line
    
    status: str
    model_loaded: bool
    model_id: str
    environment: str