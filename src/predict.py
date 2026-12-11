import argparse
import json
from typing import Dict, List

import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

from config import LABEL_NAMES, MODEL_PATH
from dataset import build_datasets
from model import build_model


def predict_review(
    model_path: str,
    review: str,
    aspects: List[str],
    tokenizer_name: str = "distilbert-base-uncased",
    max_length: int = 128,
):
    """
    Classify the polarity sentiment for each given aspect in a given raw review.

    Returns a list of Dicts in format {aspect, sentiment, confidence, probs}
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)

    model.eval()

    # Build one (review, aspect) pair per aspect
    enc = tokenizer(
        [review] * len(aspects),
        aspects,
        max_length=max_length,
        truncation=True,
        padding=True,
        return_tensors="pt",
    )
    enc = {k: v.to(device) for k, v in enc.items()}

    with torch.no_grad():
        logits = model(**enc).logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()

    results = []
    for aspect, p in zip(aspects, probs):
        pred_id = int(p.argmax())
        results.append(
            {
                "aspect": aspect,
                "sentiment": LABEL_NAMES[pred_id],
                "confidence": float(p[pred_id]),
                "probs": {LABEL_NAMES[i]: float(p[i]) for i in range(len(LABEL_NAMES))},
            }
        )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--review", required=True)
    p.add_argument("--aspects", nargs="+", required=True)
    args = p.parse_args()

    results = predict_review(MODEL_PATH, args.review, args.aspects)
    print("--- Predicted ASBA Review ---")
    print("Review : ", args.review)
    print("Aspects : ", args.aspects, "\n")
    print("Model's polarity : ")
    for r in results:
        print(f"* {r['aspect']}: {r['sentiment']} [Confidence {r['confidence']:.4f}]")

    print("\nRaw results :")
    print(json.dumps(results, indent=2))
