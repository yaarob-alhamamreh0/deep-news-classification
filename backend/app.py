import os
import time
from pathlib import Path
from typing import Dict, Any, Optional

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from backend.model_service import get_model_service, ModelService

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"

app = FastAPI(
    title="Deep News Classification API",
    description="Dual-Engine Deep Learning & Zero-Shot Transformer News Classification API",
    version="1.0.0"
)

# Enable CORS for development flexibility
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic Schemas
class ClassifyRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=3,
        description="The news headline or article content to classify.",
        example="NASA reveals stunning new findings about deep space galaxy clusters from James Webb Space Telescope."
    )

class ModelResult(BaseModel):
    model_type: str
    predicted_category: str
    category_icon: Optional[str] = "📰"
    category_color: Optional[str] = "#3b82f6"
    confidence_percentage: float
    probabilities: Dict[str, float]
    latency_ms: float
    status: Optional[str] = "success"
    error: Optional[str] = None

class ClassifyResponse(BaseModel):
    text: str
    bilstm: ModelResult
    transformer: ModelResult
    agreement: bool
    total_latency_ms: float

@app.on_event("startup")
async def startup_event():
    """Warm up model service at application startup."""
    try:
        print("[*] FastAPI is starting up. Pre-loading AI models...")
        service = get_model_service()
        # Test warm-up prediction
        warmup_res = service.classify("Global financial markets react to interest rate adjustments.")
        print(f"[+] AI models warmed up successfully. Bi-LSTM output: {warmup_res['bilstm']['predicted_category']}")
    except Exception as e:
        print(f"[!] Warning during model warm-up: {e}")

@app.get("/api/health")
async def health_check():
    """Health check endpoint providing status of both AI engines."""
    service = get_model_service()
    return {
        "status": "healthy",
        "bilstm_loaded": service.bilstm_model is not None,
        "tokenizer_loaded": service.tokenizer is not None,
        "transformer_loaded": service.zero_shot_pipeline is not None,
        "timestamp": time.time()
    }

@app.post("/api/classify", response_model=ClassifyResponse)
async def classify_news(payload: ClassifyRequest):
    """
    Classify input text using both the trained Bi-LSTM neural network
    and the comparative HuggingFace Zero-Shot Transformer pipeline.
    """
    cleaned_text = payload.text.strip()
    if not cleaned_text:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Input text cannot be empty or solely whitespace."
        )

    try:
        service = get_model_service()
        result = service.classify(cleaned_text)
        return result
    except RuntimeError as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred during classification: {str(e)}"
        )

# Serve Frontend static files
if not FRONTEND_DIR.exists():
    FRONTEND_DIR.mkdir(parents=True, exist_ok=True)

# Mount frontend directory for assets and root index
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

@app.get("/")
async def serve_index():
    """Serves index.html from frontend/ if it exists, otherwise a simple fallback."""
    index_file = FRONTEND_DIR / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return {
        "message": "Deep News Classifier API is running. Frontend directory is prepared at /frontend.",
        "api_docs": "/docs",
        "classify_endpoint": "/api/classify"
    }

# Catch-all for frontend routes/assets
@app.get("/{full_path:path}")
async def serve_frontend(full_path: str):
    file_path = FRONTEND_DIR / full_path
    if file_path.is_file():
        return FileResponse(str(file_path))
    index_file = FRONTEND_DIR / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    raise HTTPException(status_code=404, detail="File not found")
