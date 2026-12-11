# Manual knowledge distillation: BERT-SPC teacher with DistilBERT student.
# Loss: alpha * CE(student, labels) + (1 - alpha) * T^2 * KL(student/T || teacher/T)
#

import argparse
import logging
import os

import torch
import torch.nn.functional as F
from evaluate import evaluate
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

from dataset import build_datasets
from model import build_model

logger = logging.getLogger(__name__)


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    alpha: float = 0.5,
    temperature: float = 2.0,
    class_weights: torch.Tensor = None,
) -> torch.Tensor:
    """
    Combined hard and soft distillation loss to measure student's understanding
    with the teacher model.

    Hard loss:
    - Trained on the true labels with inverse-frequency weighting
    - CE(student_logits, labels), optionally class-weighted.

    Soft loss:
    -  Both teacher and student logits are divided by temperature before softmax.
    - Higher temperature reduce the distributions, so the student models sees more
    than only "positive" but other distibutions.
    - KL(log_softmax(student/T) || softmax(teacher/T)) * T^2

    Reference for knowledge distillation with temperature:

    Hinton et al., 2015 "Distilling the Knowledge in a Neural Network"
    (https://arxiv.org/abs/1503.02531)
    """
    hard_loss = F.cross_entropy(student_logits, labels, weight=class_weights)

    soft_loss = F.kl_div(  # KL Divergence needs
        F.log_softmax(student_logits / temperature, dim=-1),
        F.softmax(teacher_logits / temperature, dim=-1),
        reduction="batchmean",
    ) * (temperature**2)

    return (
        alpha * hard_loss + (1.0 - alpha) * soft_loss
    )  # alpha balances the hard and soft loss, 0.5 alphs is standard in literature


def train_distilled(
    teacher_path: str,
    train_path: str,
    dev_path: str,
    tokenizer_name: str = "distilbert-base-uncased",
    output_dir: str = "./checkpoints/distilled",
    num_labels: int = 3,
    max_length: int = 128,
    batch_size: int = 16,
    epochs: int = 3,
    lr: float = 2e-5,
    warmup_ratio: float = 0.1,
    alpha: float = 0.5,
    temperature: float = 2.0,
    use_class_weights: bool = True,
    seed: int = 42,
) -> str:
    """
    Distill a trained teacher into a fresh student. Returns best checkpoint path.
    """

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    torch.manual_seed(seed)
    device = torch.device("cpu")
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

    teacher = AutoModelForSequenceClassification.from_pretrained(teacher_path).to(
        device
    )
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    logger.info("Loaded teacher from %s (frozen)", teacher_path)

    # --- Student: fresh weights (reuse build_model for consistency) ---
    student = build_model(num_labels=num_labels, model_name=tokenizer_name).to(device)

    weight = class_weights.to(device) if use_class_weights else None
    optimizer = torch.optim.AdamW(student.parameters(), lr=lr)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(warmup_ratio * total_steps),
        num_training_steps=total_steps,
    )

    # --- Loop ---
    best_f1 = -1.0
    best_path = os.path.join(output_dir, "best_model")

    for epoch in range(1, epochs + 1):
        student.train()
        running_loss = 0.0

        for step, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch["labels"]

            student_logits = student(**batch).logits

            with torch.no_grad():
                teacher_logits = teacher(**batch).logits

            loss = distillation_loss(
                student_logits=student_logits,
                teacher_logits=teacher_logits,
                labels=labels,
                alpha=alpha,
                temperature=temperature,
                class_weights=weight,
            )

            loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            running_loss += loss.item()
            if step % 50 == 0:
                logger.info(
                    "epoch %d step %d/%d loss=%.4f",
                    epoch,
                    step,
                    len(train_loader),
                    running_loss / step,
                )

        train_loss = running_loss / len(train_loader)
        dev_metrics = evaluate(student, dev_loader, device)
        logger.info(
            "epoch %d | train_loss=%.4f | dev_acc=%.4f | dev_macro_f1=%.4f",
            epoch,
            train_loss,
            dev_metrics["accuracy"],
            dev_metrics["macro_f1"],
        )

        if dev_metrics["macro_f1"] > best_f1:
            best_f1 = dev_metrics["macro_f1"]
            student.save_pretrained(best_path)
            tokenizer.save_pretrained(best_path)
            logger.info("  saved new best (macro_f1=%.4f) to %s", best_f1, best_path)

    logger.info("Distillation done. Best dev macro_f1=%.4f at %s", best_f1, best_path)
    return best_path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--teacher_path", required=True, help="e.g. ./checkpoints/best_model"
    )
    p.add_argument("--train_path", required=True)
    p.add_argument("--dev_path", required=True)
    p.add_argument("--output_dir", default="./checkpoints/distilled")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--temperature", type=float, default=2.0)
    p.add_argument("--no_class_weights", action="store_true")
    args = p.parse_args()

    train_distilled(
        teacher_path=args.teacher_path,
        train_path=args.train_path,
        dev_path=args.dev_path,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        alpha=args.alpha,
        temperature=args.temperature,
        use_class_weights=not args.no_class_weights,
    )
