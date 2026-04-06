"""
Research Agent API — FastAPI entry point.
Provides /research, /research/stream endpoints and serves the frontend UI.
"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse

from models.request import ResearchRequest
from models.response import ResearchResponse
from orchestrator import run_research_pipeline, run_research_pipeline_stream
from components.embedder import preload_model
from utils.helpers import get_logger

logger = get_logger("api")

STATIC_DIR = Path(__file__).parent / "static"


# -- Startup / Shutdown --
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pre-load the embedding model on startup to avoid cold-start latency."""
    logger.info("Starting Research Agent API...")
    preload_model()
    logger.info("Embedding model loaded - API ready!")
    yield
    logger.info("Shutting down Research Agent API")


# -- FastAPI App --
app = FastAPI(
    title="Research Agent API",
    description=(
        "An autonomous RAG-based research agent that searches the web, "
        "scrapes pages, embeds content, and generates grounded answers "
        "using Groq LLM with source citations."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -- Endpoints --
@app.get("/health", tags=["System"])
async def health_check():
    """Check if the API is running and healthy."""
    return {
        "status": "healthy",
        "service": "Research Agent API",
        "version": "1.0.0",
    }


@app.post("/research", response_model=ResearchResponse, tags=["Research"])
async def research(request: ResearchRequest):
    """
    Execute an autonomous research pipeline (non-streaming).
    Returns the complete response after all steps finish.
    """
    try:
        logger.info(f"Research request: '{request.query}'")
        response = await run_research_pipeline(request)
        return response

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Pipeline error: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Research pipeline failed: {str(e)}",
        )


@app.post("/research/stream", tags=["Research"])
async def research_stream(request: ResearchRequest):
    """
    Execute an autonomous research pipeline with SSE streaming.
    Streams real-time pipeline progress and LLM answer token-by-token.
    """
    try:
        logger.info(f"Streaming research request: '{request.query}'")

        async def event_generator():
            async for event in run_research_pipeline_stream(request):
                yield event

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Streaming pipeline error: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Research pipeline failed: {str(e)}",
        )


# -- Frontend --
@app.get("/", tags=["Frontend"])
async def serve_frontend():
    """Serve the frontend UI."""
    index_path = STATIC_DIR / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return {"message": "Frontend not found. Visit /docs for API documentation."}


# Mount static files
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# -- Run directly --
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
