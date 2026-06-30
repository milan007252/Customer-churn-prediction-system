import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from typing import Any, Optional

from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class ChurnPredictor:
    def __init__(
        self,
        model_path: str = "models/churn_model.joblib",
        pipeline_path: str = "models/preprocessing_pipeline.joblib",
    ):
        self.model = self._load_artifact(model_path)
        self.pipeline = self._load_artifact(pipeline_path)
        logger.info("ChurnPredictor initialized")

    def _load_artifact(self, path: str) -> Any:
        if not Path(path).exists():
            raise FileNotFoundError(f"Artifact not found: {path}")
        return joblib.load(path)

    def preprocess(self, data: pd.DataFrame) -> np.ndarray:
        return self.pipeline.transform(data)

    def predict(self, data: pd.DataFrame) -> np.ndarray:
        processed = self.preprocess(data)
        predictions = self.model.predict(processed)
        return predictions

    def predict_proba(self, data: pd.DataFrame) -> np.ndarray:
        processed = self.preprocess(data)
        probabilities = self.model.predict_proba(processed)
        return probabilities

    def predict_with_confidence(
        self, data: pd.DataFrame, threshold: float = 0.5
    ) -> list[dict]:
        processed = self.preprocess(data)
        predictions = self.model.predict(processed)
        probabilities = self.model.predict_proba(processed)

        results = []
        for pred, prob in zip(predictions, probabilities):
            churn_prob = prob[1]
            confidence = max(churn_prob, 1 - churn_prob)
            results.append(
                {
                    "prediction": int(pred),
                    "churn_probability": round(float(churn_prob), 4),
                    "no_churn_probability": round(float(prob[0]), 4),
                    "confidence": round(float(confidence), 4),
                    "prediction_label": "Churn" if pred == 1 else "No Churn",
                }
            )
        return results

    def predict_single(self, customer_data: dict) -> dict:
        df = pd.DataFrame([customer_data])
        results = self.predict_with_confidence(df)
        return results[0]
