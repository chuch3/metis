import json
import logging
import os

import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

from config import DEV_FILE, TRAIN_AUG_FILE, TRAIN_FILE, TUNED_PATH
from dataset import build_datasets
from model import FGM, build_model

logger = logging.getLogger(__name__)


def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    loss_fn: torch.nn.Module = None,
):
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0.0
    n_batches = 0

    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            logits = outputs.logits
            if loss_fn is not None:
                total_loss += loss_fn(logits, batch["labels"]).item()
                n_batches += 1
            preds = torch.argmax(logits, dim=-1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(batch["labels"].cpu().tolist())

    metrics = {
        "accuracy": accuracy_score(all_labels, all_preds),
        "macro_f1": f1_score(all_labels, all_preds, average="macro", zero_division=0),
        "loss": total_loss / n_batches if n_batches else float("nan"),
    }
    return metrics


def train(
    train_path: str,
    dev_path: str,
    best_label: str,
    tokenizer_name: str = "distilbert-base-uncased",
    output_dir: str = "./checkpoints",
    num_labels: int = 3,
    max_length: int = 128,
    batch_size: int = 16,
    epochs: int = 3,
    lr: float = 2e-5,
    warmup_ratio: float = 0.1,
    use_class_weights: bool = True,
    use_fgm: bool = True,
    random_state: int = 42,
    model_path: str = None,
    run_name: str = None,
) -> tuple[str, dict]:
    """
    Train BERT-SPC, save best checkpoint by dev Macro-F1.

    Training loop taken reference from AIT202 lecture slides
    """

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    torch.manual_seed(random_state)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(output_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    train_ds, dev_ds, class_weights = build_datasets(
        train_path=train_path,
        test_path=dev_path,
        tokenizer=tokenizer,
        max_length=max_length,
    )
    collator = DataCollatorWithPadding(tokenizer)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, collate_fn=collator
    )
    dev_loader = DataLoader(
        dev_ds, batch_size=batch_size * 2, shuffle=False, collate_fn=collator
    )

    if model_path:
        # Load the already fine-tuned model from the specified path
        logger.info(f"Resuming from checkpoint: {model_path}")
        model = AutoModelForSequenceClassification.from_pretrained(model_path).to(
            device
        )
    else:
        # Load a fresh pre-trained model for the first time
        logger.info(f"Loading new model: {tokenizer_name}")
        model = build_model(num_labels=num_labels, model_name=tokenizer_name).to(device)

    weight = class_weights.to(device) if use_class_weights else None

    loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(warmup_ratio * total_steps),
        num_training_steps=total_steps,
    )

    best_f1 = -1.0
    best_path = os.path.join(output_dir, best_label)
    history = []

    model.train()

    if use_fgm:
        logger.info("Using FGM Adversial Regularization")
        print("Bruh")
        fgm = FGM(model)

    for epoch in tqdm(range(1, epochs + 1)):
        running_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = loss_fn(outputs.logits, batch["labels"])
            loss.backward()

            if use_fgm:
                fgm.attack(epsilon=1.0)

                # Second forward pass with noisy embeddings
                outputs_adv = model(**batch)
                loss_adv = loss_fn(outputs_adv.logits, batch["labels"])

                # Second backward pass (accumulates gradients from adversarial example)
                loss_adv.backward()

                # Restore the original embeddings (so weights update cleanly)
                fgm.restore()

            # Update weights
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            running_loss += loss.item()
            if step % 50 == 0:
                logger.info(
                    "epoch %d step %d/%d train_loss=%.4f",
                    epoch,
                    step,
                    len(train_loader),
                    running_loss / step,
                )

        train_loss = running_loss / len(train_loader)
        dev_metrics = evaluate(model, dev_loader, device, loss_fn)
        logger.info(
            "epoch %d | train_loss=%.4f | dev_loss=%.4f | dev_acc=%.4f | dev_macro_f1=%.4f",
            epoch,
            train_loss,
            dev_metrics["loss"],
            dev_metrics["accuracy"],
            dev_metrics["macro_f1"],
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "dev_loss": dev_metrics["loss"],
                "dev_accuracy": dev_metrics["accuracy"],
                "dev_macro_f1": dev_metrics["macro_f1"],
            }
        )

        if dev_metrics["macro_f1"] > best_f1:
            best_f1 = dev_metrics["macro_f1"]
            model.save_pretrained(best_path)
            tokenizer.save_pretrained(best_path)
            logger.info("  saved new best (macro_f1=%.4f) to %s", best_f1, best_path)

    # Save history + run config next to the checkpoint
    history_path = os.path.join(output_dir, "history.json")
    config_path = os.path.join(output_dir, "run_config.json")

    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    with open(config_path, "w") as f:
        json.dump(
            {
                "run_name": run_name,
                "train_path": str(train_path),
                "dev_path": str(dev_path),
                "tokenizer_name": tokenizer_name,
                "num_labels": num_labels,
                "max_length": max_length,
                "batch_size": batch_size,
                "epochs": epochs,
                "lr": lr,
                "warmup_ratio": warmup_ratio,
                "use_class_weights": use_class_weights,
                "random_state": random_state,
                "best_dev_macro_f1": best_f1,
                "best_checkpoint": str(best_path),
                "history": str(history_path),
            },
            f,
            indent=2,
        )

    # Re-evaluate the best checkpoint so returned metrics match the saved model
    best_model = AutoModelForSequenceClassification.from_pretrained(best_path).to(
        device
    )
    best_metrics = evaluate(best_model, dev_loader, device, loss_fn)

    logger.info("Training done. Best dev macro_f1=%.4f at %s", best_f1, best_path)

    return best_path, best_metrics


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--best_label", default="best_model")
    p.add_argument("--output_dir", default="./checkpoints")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--use_fgm", action="store_true")
    p.add_argument("--use_augmented", action="store_true")
    p.add_argument("--use_best_params", action="store_true")
    p.add_argument("--no_class_weights", action="store_true")
    args = p.parse_args()

    train_path = TRAIN_AUG_FILE if args.use_augmented else TRAIN_FILE

    if args.use_best_params:
        with open("results/best_params.json", "r") as f:
            best_params = json.load(f)["best_params"]

        lr, batch_size, use_class_weights = (
            best_params["lr"],
            best_params["batch_size"],
            best_params["use_class_weights"],
        )
    else:
        lr, batch_size, use_class_weights = (
            args.lr,
            args.batch_size,
            not args.no_class_weights,
        )

    best_path, metrics = train(
        best_label=args.best_label,
        model_path=TUNED_PATH,
        train_path=train_path,
        dev_path=DEV_FILE,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=batch_size,
        lr=lr,
        use_class_weights=use_class_weights,
        use_fgm=args.use_fgm,
    )
    print(f"Best checkpoint: {best_path}")
    print(f"Best dev Macro-F1: {metrics['macro_f1']:.4f}")
