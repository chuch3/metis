from pathlib import Path

PROJECT_DIR = Path.cwd().parent

DATA_DIR = Path(*[PROJECT_DIR, "mams_data/Generation/ATSA"])
CHECKPOINT_DIR = Path(*[PROJECT_DIR, "src/checkpoints"])
LABEL_NAMES = ["positive", "negative", "neutral"]

MODEL_PATH = Path(*[CHECKPOINT_DIR, "best_model"])
TUNED_PATH = Path(*[CHECKPOINT_DIR, "tuned_best_model/model"])

TOKENIZER_NAME = "distilbert-base-uncased"

DEV_FILE = Path(*[DATA_DIR, "dev.jsonl"])
TEST_FILE = Path(*[DATA_DIR, "test.jsonl"])
TRAIN_FILE = Path(*[DATA_DIR, "train.jsonl"])
