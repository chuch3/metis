import argparse
import csv
import logging
import os
from typing import Dict, List

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
)

from config import LABEL_NAMES, MODEL_PATH, TEST_FILE
from dataset import ABSADataset

logger = logging.getLogger(__name__)


def collect_predictions(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
):
    """
    Return labels, preds, and softmax probabilities.
    """

    model.eval()
    all_labels, all_preds, all_probs = [], [], []

    with torch.no_grad():
        for batch in tqdm(loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch).logits
            probs = torch.softmax(logits, dim=-1)
            all_probs.append(probs.cpu().numpy())
            all_preds.append(torch.argmax(logits, dim=-1).cpu().numpy())
            all_labels.append(batch["labels"].cpu().numpy())

    return {
        "labels": np.concatenate(all_labels),
        "preds": np.concatenate(all_preds),
        "probs": np.concatenate(all_probs, axis=0),
    }


def compute_metrics(
    labels: np.ndarray,
    preds: np.ndarray,
    probs: np.ndarray,
    num_labels: int = 3,
) -> Dict:
    """
    Compute accuracy, macro-F1, per-class F1, confusion matrix, ROC-AUC
    """

    metrics = {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro", zero_division=0),
        "per_class_f1": f1_score(
            labels, preds, average=None, labels=list(range(num_labels)), zero_division=0
        ).tolist(),
        "confusion_matrix": confusion_matrix(
            labels, preds, labels=list(range(num_labels))
        ).tolist(),
    }

    # ROC-AUC one-vs-rest with macro average.
    # Needs all classes present in y_true or roc-auc raises.
    try:
        metrics["roc_auc_ovr_macro"] = roc_auc_score(
            labels, probs, multi_class="ovr", average="macro"
        )
        metrics["roc_auc_per_class"] = roc_auc_score(
            labels, probs, multi_class="ovr", average=None
        ).tolist()
    except ValueError as e:
        logger.warning("ROC-AUC skipped: %s", e)
        metrics["roc_auc_ovr_macro"] = float("nan")
        metrics["roc_auc_per_class"] = [float("nan")] * num_labels

    return metrics


def print_report(metrics: Dict, label_names: List[str]) -> None:
    """
    Output evaluation metrics
    """
    print("\n--- Evaluation ---")
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Macro-F1 : {metrics['macro_f1']:.4f}")
    print(f"ROC-AUC (OvR macro): {metrics['roc_auc_ovr_macro']:.4f}")

    print("\nPer-class F1:")
    for name, f1 in zip(label_names, metrics["per_class_f1"]):
        print(f"  {name:<10s} {f1:.4f}")

    print("\nPer-class ROC-AUC (OvR):")
    for name, auc in zip(label_names, metrics["roc_auc_per_class"]):
        print(f"  {name:<10s} {auc:.4f}")

    print("\nConfusion matrix (rows = true, cols = predicted):")
    header = "           " + " ".join(f"{n:>10s}" for n in label_names)
    print(header)
    for name, row in zip(label_names, metrics["confusion_matrix"]):
        print(f"  {name:<10s} " + " ".join(f"{v:>10d}" for v in row))


def dump_misclassified(
    rows: List[Dict],
    labels: np.ndarray,
    preds: np.ndarray,
    probs: np.ndarray,
    out_csv: str,
):
    """
    Logs misclassified samples to CSV for the report's error analysis.
    """
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    wrong = np.where(labels != preds)[0]

    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "id",
                "sentence",
                "aspect",
                "true_label",
                "pred_label",
                "prob_true",
                "prob_pred",
                "max_prob",
            ]
        )
        for i in wrong:
            true_id, pred_id = int(labels[i]), int(preds[i])
            writer.writerow(
                [
                    rows[i]["id"],
                    rows[i]["sentence"],
                    rows[i]["aspect"],
                    LABEL_NAMES[true_id],
                    LABEL_NAMES[pred_id],
                    f"{probs[i, true_id]:.4f}",
                    f"{probs[i, pred_id]:.4f}",
                    f"{probs[i].max():.4f}",
                ]
            )
    logger.info("Wrote %d misclassified samples to %s", len(wrong), out_csv)


def evaluate(
    model_path: str = MODEL_PATH,
    test_path: str = TEST_FILE,
    tokenizer_name: str = "distilbert-base-uncased",
    max_length: int = 128,
    batch_size: int = 32,
    num_labels: int = 3,
    out_csv: str = "./results/misclassified.csv",
):
    """
    Load a checkpoint, then evaluate on test set, and output metrics
    """

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )

    device = torch.device("cpu")

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)

    ds = ABSADataset(test_path, tokenizer, max_length=max_length)
    collator = DataCollatorWithPadding(tokenizer)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collator)

    out = collect_predictions(model, loader, device)
    metrics = compute_metrics(out["labels"], out["preds"], out["probs"], num_labels)

    print_report(metrics, LABEL_NAMES)
    dump_misclassified(ds.rows, out["labels"], out["preds"], out["probs"], out_csv)

    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out_csv", default="./results/misclassified.csv")

    args = p.parse_args()
    evaluate(out_csv=args.out_csv)
