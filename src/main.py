from transformers import AutoTokenizer

from config import TEST_FILE, TRAIN_FILE
from dataset import build_datasets


def main():
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

    train_ds, test_ds, class_weights = build_datasets(
        TRAIN_FILE,
        TEST_FILE,
        tokenizer,
        max_length=128,
    )

    sample = train_ds[0]
    print("\nKeys:", sample.keys())
    print("Input IDs shape:", sample["input_ids"].shape)
    print("Label:", sample["labels"].item())

    # Decode back to text — this is the key check
    tokens = tokenizer.convert_ids_to_tokens(sample["input_ids"])
    print("\nDecoded tokens:", tokens)
    print("\nDecoded string:", tokenizer.decode(sample["input_ids"]))

    """
    train_loader = DataLoader(
        train_ds, batch_size=16, shuffle=True, collate_fn=collator
    )
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, collate_fn=collator)
    """


if __name__ == "__main__":
    main()
