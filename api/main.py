import os
import re
import logging
import joblib
import numpy as np
import __main__
from datetime import datetime 
from typing import Optional, Dict, Any, List
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from sklearn.base import BaseEstimator, TransformerMixin

# =============================================================================
# CLASE TEXTCLEANER
# =============================================================================
class TextCleaner(BaseEstimator, TransformerMixin):
    def __init__(self):
        pass
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        def clean_text(text):
            text = str(text).lower()
            text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
            text = re.sub(r'\@\w+|\#','', text)
            text = re.sub(r'[^\w\s]', '', text)
            return text.strip()
        return [clean_text(t) for t in X]

__main__.TextCleaner = TextCleaner

# =============================================================================
# CONFIGURACIÓN API
# =============================================================================
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="SentimentAPI v3.0", version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent.parent
BUNDLE_PATH = os.path.join(BASE_DIR, "sentiment_bundle.joblib")

pipeline = None
model_meta = {
    "model_version": "3.0.0-multi",
    "threshold": 0.65,
    "artifact_hash": "direct-load",
    "labels": ["Negativo", "Neutral", "Positivo"]
}

# =============================================================================
# MODELOS PYDANTIC
# =============================================================================
class TextInput(BaseModel):
    text: str = Field(..., min_length=5, max_length=2000)

class BatchInput(BaseModel):
    texts: List[str] = Field(..., min_length=1, max_length=100)

class SentimentResponse(BaseModel):
    prevision: str
    probabilidad: float
    review_required: bool
    threshold: float
    model_version: str
    artifact_hash: str

class BatchResponse(BaseModel):
    results: List[SentimentResponse]
    total: int
    successful: int
    failed: int

# =============================================================================
# LÓGICA DE PREDICCIÓN (EXTRAÍDA PARA REUTILIZAR)
# =============================================================================
def get_prediction(text: str) -> Dict[str, Any]:
    """Función interna que ejecuta la lógica del modelo."""
    proba = pipeline.predict_proba([text])[0]
    idx = int(np.argmax(proba))
    max_prob = float(proba[idx])
    
    return {
        "prevision": str(pipeline.classes_[idx]),
        "probabilidad": round(max_prob, 4),
        "review_required": max_prob < model_meta["threshold"],
        "threshold": model_meta["threshold"],
        "model_version": model_meta["model_version"],
        "artifact_hash": model_meta["artifact_hash"]
    }

# =============================================================================
# CARGA DEL MODELO
# =============================================================================
def load_bundle():
    global pipeline
    try:
        if not os.path.exists(BUNDLE_PATH):
            raise FileNotFoundError(f"No existe el archivo en: {BUNDLE_PATH}")
        
        contenido = joblib.load(BUNDLE_PATH)
        
        if isinstance(contenido, dict):
            pipeline = contenido.get("pipeline", contenido.get("model"))
            logger.info("📦 Cargado como Diccionario")
        else:
            pipeline = contenido
            logger.info("🤖 Cargado como Pipeline Directo")
            
        if pipeline is None:
            raise ValueError("No se encontró el pipeline dentro del archivo.")
            
        logger.info("✅ ¡Modelo cargado con éxito!")
    except Exception as e:
        logger.error(f"❌ ERROR CRÍTICO: {e}")
        raise

@app.on_event("startup")
async def startup_event():
    load_bundle()

# =============================================================================
# ENDPOINTS
# =============================================================================

@app.post("/sentiment", response_model=SentimentResponse)
async def analyze_sentiment(input_data: TextInput):
    if pipeline is None:
        raise HTTPException(status_code=500, detail="Modelo no cargado.")
    return get_prediction(input_data.text)

@app.post("/sentiment/batch", response_model=BatchResponse, tags=["Predicción"])
async def analyze_sentiment_batch(input_data: BatchInput):
    if pipeline is None:
        raise HTTPException(status_code=500, detail="Modelo no cargado.")
    
    results = []
    failed = 0
    
    for text in input_data.texts:
        try:
            # Validar longitud mínima igual que en TextInput
            if not text or len(text.strip()) < 5:
                failed += 1
                continue
            
            # Usamos la función extraída
            prediction = get_prediction(text.strip())
            results.append(SentimentResponse(**prediction))
            
        except Exception as e:
            logger.error(f"Error en batch: {e}")
            failed += 1
    
    return BatchResponse(
        results=results,
        total=len(input_data.texts),
        successful=len(results),
        failed=failed
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)