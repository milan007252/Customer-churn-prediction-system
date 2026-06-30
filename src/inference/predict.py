#!/usr/bin/env python
import argparse
import json
import sys
import pandas as pd
from pathlib import Path

from src.inference.predictor import ChurnPredictor
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Customer Churn Prediction Inference")
    parser.add_argument(
        "--input", "-i", type=str, required=True,
        help="Path to input CSV or JSON file"
    )
    parser.add_argument(
        "--output", "-o", type=str, default=None,
        help="Path to save predictions (optional)"
    )
    parser.add_argument(
        "--model", "-m", type=str, default="models/churn_model.joblib",
        help="Path to trained model"
    )
    parser.add_argument(
        "--pipeline", "-p", type=str, default="models/preprocessing_pipeline.joblib",
        help="Path to preprocessing pipeline"
    )
    parser.add_argument(
        "--threshold", "-t", type=float, default=0.5,
        help="Classification threshold"
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        logger.error(f"Input file not found: {args.input}")
        sys.exit(1)

    if input_path.suffix == ".csv":
        data = pd.read_csv(input_path)
    elif input_path.suffix == ".json":
        data = pd.read_json(input_path)
    else:
        logger.error(f"Unsupported file format: {input_path.suffix}")
        sys.exit(1)

    predictor = ChurnPredictor(
        model_path=args.model,
        pipeline_path=args.pipeline,
    )

    results = predictor.predict_with_confidence(data, threshold=args.threshold)

    output_df = pd.DataFrame(results)
    output_df = pd.concat([data, output_df], axis=1)

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.suffix == ".csv":
            output_df.to_csv(output_path, index=False)
        else:
            output_df.to_json(output_path, orient="records", indent=2)
        logger.info(f"Predictions saved to {args.output}")
    else:
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
