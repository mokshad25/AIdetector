# api/main.py
# Application entry point.
# Handles startup (model loading), CORS, and router registration.

import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from api.routes import router
from core.bert_scorer import bert_scorer
from config.settings import settings
from core.perplexity_scorer import perplexity_scorer

# Configure logging format
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager — runs setup before the app starts
    accepting requests, and cleanup when it shuts down.
    
    We load the model HERE, not on first request, so the first
    user doesn't wait 10 seconds for a cold start.
    """
    logger.info("Starting up — loading model...")
    bert_scorer.load()
    perplexity_scorer.load()
    logger.info("Model ready. API is live.")
    
    yield  # App runs here
    
    # Shutdown cleanup (if needed in future)
    logger.info("Shutting down.")


# Create FastAPI app
app = FastAPI(
    title="AI Text Detector API",
    description=(
        "Detects AI-generated text using a hybrid approach: "
        "BERT-based neural classification + stylometric feature analysis. "
        "Output is a calibrated probability — NOT a definitive verdict."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allow frontend to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routes under /api prefix
app.include_router(router, prefix="/api")


# Root endpoint
@app.get("/")
async def root():
    return {
        "name": "AI Text Detector API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/api/health",
    }