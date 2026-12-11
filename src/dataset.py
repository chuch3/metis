import ast
import json
import logging
from typing import Dict, List

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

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


def build_datasets(
    train_path: str,
    test_path: str,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 128,
):
    """
    Load wrapper for both train/test splits, return datasets + class weights.
    """

    train_ds = ABSADataset(train_path, tokenizer, max_length=max_length)
    test_ds = ABSADataset(test_path, tokenizer, max_length=max_length)

    class_weights = compute_class_weights(train_ds.rows, num_labels)

    return train_ds, test_ds, class_weights
