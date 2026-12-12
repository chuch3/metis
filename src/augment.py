import json
import random

from nltk.corpus import wordnet
from tqdm import tqdm

from config import TRAIN_AUG_FILE, TRAIN_FILE

# Prevent these words from being paraphrased, as they
# determine the sentiment
SENTIMENT_BLOCKLIST = {
    "not",
    "no",
    "never",
    "very",
    "too",
    "so",
    "highly",
    "good",
    "bad",
    "great",
    "terrible",
    "awful",
    "amazing",
    "excellent",
    "poor",
    "best",
    "worst",
    "love",
    "hate",
}


def get_synonym(word):
    """
    Get a single synonym for a word using WordNet
    """
    synsets = wordnet.synsets(word)
    for syn in synsets:
        for lemma in syn.lemmas():
            # Ensure it is a single word and not the same as the original
            name = lemma.name().replace("_", " ")
            if name.lower() != word.lower() and " " not in name:
                return name
    return None


def selective_paraphrase(sentence, aspect):
    """
    Replace non-aspect or non-sentiment words with synonyms
    """
    words = sentence.split()
    new_words = []

    # Get the parts of the aspect and handles multi-word aspects like "battery life"
    aspect_words = [w.lower() for w in aspect.split()]

    for word in words:
        clean_word = word.strip(".,!?\"'").lower()

        # Skip if part of the aspect
        if clean_word in aspect_words:
            new_words.append(word)
            continue

        # Skip if in the sentiment blocklist
        if clean_word in SENTIMENT_BLOCKLIST:
            new_words.append(word)
            continue

        # 30% chance to replace with a synonym to avoid over-changing
        if random.random() < 0.3:
            synonym = get_synonym(clean_word)
            if synonym:
                # Preserve original capitalization
                if word[0].isupper():
                    synonym = synonym.capitalize()
                new_words.append(synonym)
                continue

        new_words.append(word)

    return " ".join(new_words)


def generate_augmented_data(input_path, output_path, max_samples=2000):
    print("Loading original data...")
    with open(input_path, "r") as f:
        og_lines = f.readlines()

    # Write the original data to the combined file first
    with open(output_path, "w") as f_out:
        for line in og_lines:
            f_out.write(line)

    lines = og_lines[:max_samples]

    with open(output_path, "w") as f_out:
        for line in tqdm(lines, desc="Paraphrasing"):
            rec = json.loads(line)
            original_text = rec["input"][0]

            # MAMS output format "[['aspect', 'sentiment']]"
            pairs = eval(rec["output"])
            if not pairs:
                continue

            aspect, sentiment = pairs[0]

            # Generate the augmented sentence
            new_text = selective_paraphrase(original_text, aspect)

            # Only save if the sentence actually changed
            if new_text != original_text:
                new_rec = {
                    "task_type": rec.get("task_type", "generation"),
                    "dataset": "mams_augmented",
                    "input": [new_text],
                    "output": rec["output"],
                    "situation": rec.get("situation", "none"),
                    "label": "",
                    "extra": "",
                    "instruction": rec.get("instruction", ""),
                }
                f_out.write(json.dumps(new_rec) + "\n")

    print(f"\nDone! Augmented samples saved to {output_path}")

    print("Loading original data...")
    with open(input_path, "r") as f:
        original_lines = f.readlines()

    # 1. Write the ORIGINAL data to the combined file first


if __name__ == "__main__":
    import nltk

    nltk.download("wordnet")
    generate_augmented_data(
        input_path=TRAIN_FILE,
        output_path=TRAIN_AUG_FILE,
        max_samples=2000,
    )
