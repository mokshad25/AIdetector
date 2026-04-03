# api/routes.py
# API endpoints — thin layer that validates input, calls core logic,
# returns structured responses. No business logic lives here.

import logging
from fastapi import APIRouter, HTTPException
from api.schemas import (
    AnalyzeRequest, AnalyzeResponse,
    BatchAnalyzeRequest, BatchAnalyzeResponse,
    HealthResponse,
)
from core.preprocessor import preprocess, split_sentences
from core.bert_scorer import bert_scorer
from core.aggregator import aggregate_scores
from config.settings import settings

# Set up logging — every request is logged for debugging
logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint.
    Render/Railway ping this to know if the service is alive.
    """
    return HealthResponse(
        status="ok",
        model_loaded=bert_scorer._pipeline is not None,
        model_id=settings.MODEL_ID,
        environment=settings.ENVIRONMENT,
    )


@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze_text(request: AnalyzeRequest):
    """
    Main endpoint — analyze a single text for AI authorship.
    
    Steps:
    1. Clean and validate input
    2. Score full text with BERT
    3. Score each sentence individually
    4. Compute stylometric features
    5. Aggregate into final score + explanation
    """
    try:
        # Step 1: Clean text
        cleaned_text = preprocess(request.text)
        logger.info(f"Analyzing text of length {len(cleaned_text)}")
        
        # Step 2: BERT score on full text
        bert_result = bert_scorer.score_text(cleaned_text)
        
        # Step 3: Sentence-level scores (for highlighting)
        sentences = split_sentences(
            cleaned_text,
            min_length=settings.MIN_SENTENCE_LENGTH,
        )
        # Cap sentences to avoid slow responses on very long texts
        sentences = sentences[:settings.MAX_SENTENCES]
        sentence_scores = bert_scorer.score_sentences(sentences)
        
        # Step 4 + 5: Aggregate everything
        result = aggregate_scores(
            bert_result=bert_result,
            text=cleaned_text,
            sentence_scores=sentence_scores,
        )
        
        # Add metadata
        result["word_count"] = len(cleaned_text.split())
        result["character_count"] = len(cleaned_text)
        
        return AnalyzeResponse(**result)
    
    except ValueError as e:
        # Input validation errors → 400
        raise HTTPException(status_code=400, detail=str(e))
    
    except Exception as e:
        # Unexpected errors → 500 with logging
        logger.error(f"Analysis failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="Analysis failed. Please try again."
        )


@router.post("/batch", response_model=BatchAnalyzeResponse)
async def batch_analyze(request: BatchAnalyzeRequest):
    """
    Batch endpoint — analyze multiple texts in one call.
    Max 20 texts per request to prevent timeout on free tier hosting.
    """
    results = []
    
    for text in request.texts:
        try:
            cleaned = preprocess(text)
            bert_result = bert_scorer.score_text(cleaned)
            sentences = split_sentences(cleaned, min_length=settings.MIN_SENTENCE_LENGTH)
            sentences = sentences[:settings.MAX_SENTENCES]
            sentence_scores = bert_scorer.score_sentences(sentences)
            result = aggregate_scores(
                bert_result=bert_result,
                text=cleaned,
                sentence_scores=sentence_scores,
            )
            result["word_count"] = len(cleaned.split())
            result["character_count"] = len(cleaned)
            results.append(AnalyzeResponse(**result))
        
        except Exception as e:
            logger.error(f"Batch item failed: {e}")
            # Skip failed items — don't crash entire batch
            continue
    
    return BatchAnalyzeResponse(results=results, total=len(results))