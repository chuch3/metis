import ast
import json
import logging
from collections import Counter
from typing import Dict, List

import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from config import DEV_FILE, TEST_FILE, TRAIN_FILE

logger = logging.getLogger(__name__)


pol_to_id = {
    "positive": 0,
    "negative": 1,
    "neutral": 2,
}
id_to_pol = {v: k for k, v in pol_to_id.items()}
num_labels = len(pol_to_id)


class ABSADataset(Dataset):
    """
    Read the flattened SemEval CSV and return a list of dicts.

    It will output each dict of {"id": str, "sentence": str, "aspect": str, "label": int}
    """

    def __init__(
        self,
        path: str,
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 128,
        drop_conflict: bool = True,  # kept for API compatibility; MAMS has no conflict
    ):
        self.rows = self.load_mams_jsonl(path)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.encodings = self._tokenize_all()

    def _tokenize_all(self) -> Dict[str, torch.Tensor]:
        """
        Tokenizes (sentence, aspect) pairs for later BERT-SPC classification.
        Sentence-pair encoding: [CLS] sentence [SEP] aspect [SEP]

        Reference for BERT-SPC sentence-pair methodology:

           Sun et al., 2019 "Utilizing BERT for Aspect-Based Sentiment Analysis via
           Constructing Auxiliary Sentence" (https://arxiv.org/abs/1903.09588)
        """

        sentences = [r["sentence"] for r in self.rows]
        aspects = [r["aspect"] for r in self.rows]
        enc = self.tokenizer(
            sentences,
            aspects,
            max_length=self.max_length,
            truncation=True,
            padding=False,  # dynamic padding via collator
            return_tensors=None,
        )
        return enc

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Returns a dict in format {label: encoding}
        """
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.rows[idx]["label"], dtype=torch.long)
        return item

    def load_mams_jsonl(self, path: str) -> List[Dict]:
        rows: List[Dict] = []
        skipped_bad = 0
        with open(path, "r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                sentence = rec["input"][0].strip()

                # output is a list of list in format [[aspect, polarity], ...]
                try:
                    pairs = ast.literal_eval(rec["output"])
                except (ValueError, SyntaxError):
                    skipped_bad += 1
                    continue

                for pair_idx, pair in enumerate(pairs):
                    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                        skipped_bad += 1
                        continue
                    aspect, polarity = pair[0].strip(), pair[1].strip().lower()
                    if polarity not in pol_to_id:
                        skipped_bad += 1
                        continue
                    if not sentence or not aspect or aspect.lower() == "null":
                        continue
                    rows.append(
                        {
                            "id": f"{line_idx}_{pair_idx}",
                            "sentence": sentence,
                            "aspect": aspect,
                            "label": pol_to_id[polarity],
                        }
                    )
        logger.info(
            "Loaded %d aspect-level samples from %s (skipped %d bad).",
            len(rows),
            path,
            skipped_bad,
        )
        if not rows:
            raise ValueError(f"No usable rows loaded from {path}.")

        return rows


def compute_class_weights(rows: List[Dict], num_labels: int) -> torch.Tensor:
    """
    Inverse-frequency class weights for CrossEntropyLoss to handle rare
    case scenarios for 'neutral' / 'conflict' are rare.
    During evaluation, Macro-F1 will be sensitive to minority-class predictions.
    """

    counts = torch.zeros(num_labels, dtype=torch.float)
    for r in rows:
        counts[r["label"]] += 1

    # Avoid division by zero for absent classes.
    counts = counts.clamp(min=1.0)
    weights = counts.sum() / (num_labels * counts)
    logger.info("Class counts: %s | weights: %s", counts.tolist(), weights.tolist())
    return weights


def report_split_counts(train_ds, dev_ds, test_ds) -> None:
    """Log sample counts per split."""
    print("\n=== Split counts ===")
    for name, ds in [("train", train_ds), ("dev", dev_ds), ("test", test_ds)]:
        print(f"  {name:<6s} {len(ds):>7d} aspect-level samples")


def report_class_distribution(ds, name: str = "train") -> Counter:
    """Log per-class counts and percentages."""
    labels = [r["label"] for r in ds.rows]
    counts = Counter(labels)
    total = len(labels)
    print(f"\n=== Class distribution ({name}) ===")
    for label_id in sorted(id_to_pol):
        c = counts.get(label_id, 0)
        print(f"- {id_to_pol[label_id]:<10s} {c:>7d} ({100 * c / total:5.1f}%)")
    return counts


def report_truncation(
    ds, tokenizer: PreTrainedTokenizerBase, max_length: int = 128
) -> Dict:
    """Measure how often truncation removes the aspect term.

    Returns dict with over_limit, aspect_lost, aspect_partial, and percentages.
    """
    total = len(ds.rows)
    over_limit = aspect_lost = aspect_partial = 0
    examples = []

    for r in ds.rows:
        sent_ids = tokenizer(r["sentence"], add_special_tokens=False)["input_ids"]
        asp_ids = tokenizer(r["aspect"], add_special_tokens=False)["input_ids"]
        # [CLS] sent [SEP] aspect [SEP]
        full_len = 1 + len(sent_ids) + 1 + len(asp_ids) + 1
        if full_len <= max_length:
            continue
        over_limit += 1
        budget_for_aspect = max_length - 1 - len(sent_ids) - 1 - 1
        if budget_for_aspect <= 0:
            aspect_lost += 1
            if len(examples) < 3:
                examples.append((r["sentence"][:60], r["aspect"], "LOST"))
        elif budget_for_aspect < len(asp_ids):
            aspect_partial += 1
            if len(examples) < 3:
                examples.append(
                    (
                        r["sentence"][:60],
                        r["aspect"],
                        f"PARTIAL {budget_for_aspect}/{len(asp_ids)}",
                    )
                )

    print(f"\n=== Truncation coverage (max_length={max_length}) ===")
    print(f"  Exceed limit : {over_limit:>6d} ({100 * over_limit / total:5.2f}%)")
    print(
        f"  Aspect entirely lost : {aspect_lost:>6d} ({100 * aspect_lost / total:5.2f}%)"
    )
    print(
        f"  Aspect partially cut : {aspect_partial:>6d} ({100 * aspect_partial / total:5.2f}%)"
    )
    for sent, asp, status in examples:
        print(f"    [{status}] aspect='{asp}' | '{sent}...'")

    affected_pct = 100 * (aspect_lost + aspect_partial) / total
    if affected_pct > 3.0:
        print(f"  WARNING: {affected_pct:.2f}% affected — raise max_length to 256.")
    else:
        print(f"  OK: {affected_pct:.2f}% affected.")

    return {
        "over_limit": over_limit,
        "aspect_lost": aspect_lost,
        "aspect_partial": aspect_partial,
        "affected_pct": affected_pct,
    }


def diagnose(
    train_path: str,
    test_path: str,
    dev_path: str,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 128,
):

    train_ds = ABSADataset(train_path, tokenizer, max_length=max_length)
    test_ds = ABSADataset(test_path, tokenizer, max_length=max_length)
    dev_ds = ABSADataset(dev_path, tokenizer, max_length=max_length)
    report_split_counts(train_ds, dev_ds, test_ds)
    report_class_distribution(train_ds, "train")
    report_class_distribution(dev_ds, "dev")
    report_class_distribution(test_ds, "test")
    report_truncation(train_ds, tokenizer, max_length)


def build_datasets(
    train_path: str,
    test_path: str,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 128,
):
    """
    Load wrapper for both train/test splits, return dataset and class weights.
    """

    train_ds = ABSADataset(train_path, tokenizer, max_length=max_length)
    test_ds = ABSADataset(test_path, tokenizer, max_length=max_length)

    class_weights = compute_class_weights(train_ds.rows, num_labels)

    return train_ds, test_ds, class_weights


if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    diagnose(TRAIN_FILE, TEST_FILE, DEV_FILE, tokenizer)
