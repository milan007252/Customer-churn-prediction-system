from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, Any
import pandas as pd
import uvicorn

from src.inference.predictor import ChurnPredictor
from src.utils.config import load_config
from src.utils.logger import setup_logger

logger = setup_logger(__name__)
config = load_config()

app = FastAPI(
    title=config["api"]["title"],
    version=config["api"]["version"],
    description="Production-grade Customer Churn Prediction API",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

predictor: Optional[ChurnPredictor] = None


class CustomerData(BaseModel, extra="allow"):
    pass


class PredictionResponse(BaseModel):
    prediction: int
    churn_probability: float
    no_churn_probability: float
    confidence: float
    prediction_label: str


class BatchPredictionRequest(BaseModel):
    customers: list[dict[str, Any]]


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]
    total_count: int
    churn_count: int
    churn_rate: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str


@app.on_event("startup")
async def load_artifacts():
    global predictor
    try:
        predictor = ChurnPredictor(
            model_path=config["artifacts"]["model_dir"] + config["artifacts"]["model_file"],
            pipeline_path=config["artifacts"]["model_dir"] + config["artifacts"]["pipeline_file"],
        )
        logger.info("Model artifacts loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load model artifacts: {e}")
        predictor = None


@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="healthy" if predictor else "degraded",
        model_loaded=predictor is not None,
        version=config["api"]["version"],
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict_single(customer: CustomerData):
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        data = pd.DataFrame([customer.model_dump()])
        result = predictor.predict_with_confidence(data)[0]
        return PredictionResponse(**result)
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionRequest):
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        data = pd.DataFrame([c.model_dump() for c in request.customers])
        results = predictor.predict_with_confidence(data)
        predictions = [PredictionResponse(**r) for r in results]

        churn_count = sum(1 for p in predictions if p.prediction == 1)

        return BatchPredictionResponse(
            predictions=predictions,
            total_count=len(predictions),
            churn_count=churn_count,
            churn_rate=round(churn_count / len(predictions), 4) if predictions else 0.0,
        )
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=config["api"]["host"],
        port=config["api"]["port"],
        reload=False,
    )
