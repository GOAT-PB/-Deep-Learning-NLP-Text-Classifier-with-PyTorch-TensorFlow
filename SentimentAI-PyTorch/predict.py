"""Standalone sentiment inference (no retraining needed).

    python predict.py --text "This movie was amazing!"
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import torch

import config
from src.model import SentimentMLP
from src.preprocessing import clean_text

MAX_CHARS = 20_000


class SentimentPredictor:
    """Holds the saved vectorizer + model so they are loaded once and reused."""

    def __init__(self, models_dir: Path = config.MODELS_DIR, device: str | None = None):
        models_dir = Path(models_dir)
        needed = [config.MODEL_PATH.name, config.VECTORIZER_PATH.name,
                  config.MODEL_CONFIG_PATH.name, config.LABEL_MAP_PATH.name]
        missing = [n for n in needed if not (models_dir / n).exists()]
        if missing:
            raise FileNotFoundError(f"Missing artifacts in {models_dir}: {missing}. "
                                    "Train first with `python -m src.train` or run the notebook.")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        cfg = json.loads((models_dir / config.MODEL_CONFIG_PATH.name).read_text())
        self.id2label = {int(k): v for k, v in
                         json.loads((models_dir / config.LABEL_MAP_PATH.name).read_text())["id2label"].items()}
        self.vectorizer = joblib.load(models_dir / config.VECTORIZER_PATH.name)
        self.model = SentimentMLP.from_config(cfg)
        self.model.load_state_dict(torch.load(models_dir / config.MODEL_PATH.name, map_location=self.device))
        self.model.to(self.device).eval()

    def predict(self, text: str) -> dict:
        if not isinstance(text, str):
            raise TypeError(f"text must be a string, got {type(text).__name__}")
        if not text.strip():
            raise ValueError("text is empty")
        if len(text) > MAX_CHARS:
            raise ValueError(f"text is too long ({len(text):,} characters; limit {MAX_CHARS:,})")
        cleaned = clean_text(text)
        if not any(ch.isalnum() for ch in cleaned):
            raise ValueError("text contains no words (only punctuation or symbols)")
        X = self.vectorizer.transform([cleaned])
        if X.nnz == 0:
            raise ValueError("none of the words are in the model vocabulary; cannot make a prediction")
        x = torch.from_numpy(X.toarray()).to(self.device)             # one dense row only
        probs = self.model.predict_proba(x)[0].cpu().tolist()         # Softmax
        pred = max(range(len(probs)), key=probs.__getitem__)
        by_name = {self.id2label[i]: p for i, p in enumerate(probs)}
        return {"text": text, "sentiment": self.id2label[pred], "confidence": probs[pred],
                "positive_probability": by_name["positive"], "negative_probability": by_name["negative"]}


_PREDICTOR: SentimentPredictor | None = None


def predict_sentiment(text: str, predictor: SentimentPredictor | None = None) -> dict:
    """Predict sentiment for one review. Reuses a cached predictor unless one is passed in."""
    global _PREDICTOR
    if predictor is None:
        if _PREDICTOR is None:
            _PREDICTOR = SentimentPredictor()
        predictor = _PREDICTOR
    return predictor.predict(text)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Predict movie-review sentiment with confidence")
    parser.add_argument("--text", required=True, help="review text")
    parser.add_argument("--models-dir", type=Path, default=config.MODELS_DIR)
    args = parser.parse_args(argv)
    try:
        r = predict_sentiment(args.text, SentimentPredictor(args.models_dir))
    except (ValueError, TypeError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    print(f"Sentiment  : {r['sentiment'].upper()}")
    print(f"Confidence : {r['confidence']:.2%}  (model-estimated probability, not a guarantee of correctness)")
    print(f"P(positive): {r['positive_probability']:.4f} | P(negative): {r['negative_probability']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
