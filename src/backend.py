# FastAPI service wrapping the trained BERT-SPC checkpoint.

import os
from pathlib import Path

import torch
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from aspect_lexicon import rule_based_fallback, suggest_aspects
from config import LABEL_NAMES, MODEL_PATH, TOKENIZER_NAME

load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env")

PORT = int(os.getenv("PORT", "8000"))
CONFIDENCE_THRESHOLD = 0.60

app = FastAPI(title="Metis ABSA Reviewer Engine")

_device = torch.device("cpu")
_tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
_model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH).to(_device)
_model.eval()


class AnalyzeRequest(BaseModel):
    review: str
    aspects: list[str] | None = None


class AspectResult(BaseModel):
    aspect: str
    sentiment: str
    confidence: float
    source: str  # "model" or "rule_fallback" if confidence are low


class AnalyzeResponse(BaseModel):
    suggestions: list[str]
    results: list[AspectResult]


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_PATH}


@app.post("/metis", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest):
    if not req.review or not req.review.strip():
        raise HTTPException(status_code=400, detail="Empty review")

    suggestions = suggest_aspects(req.review)
    aspects = req.aspects or suggestions
    if not aspects:
        raise HTTPException(
            status_code=400, detail="No aspects provided and none auto-detected"
        )

    # One (review, aspect) pair per aspect
    enc = _tokenizer(
        [req.review] * len(aspects),
        aspects,
        max_length=128,
        truncation=True,
        padding=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        probs = torch.softmax(_model(**enc).logits, dim=-1).cpu()

    results = []
    for aspect, p in zip(aspects, probs):
        conf, idx = float(p.max()), int(p.argmax())
        # If results are unconfident, fall back to rules based
        if conf < CONFIDENCE_THRESHOLD:
            results.append(rule_based_fallback(req.review, aspect))
        else:
            results.append(
                {
                    "aspect": aspect,
                    "sentiment": LABEL_NAMES[idx],
                    "confidence": round(conf, 4),
                    "source": "model",
                }
            )

    return AnalyzeResponse(
        suggestions=suggestions, results=[AspectResult(**r) for r in results]
    )


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
