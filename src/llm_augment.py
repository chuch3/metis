import json

import ollama
from sentence_transformers import SentenceTransformer, util
from tqdm import tqdm

from config import TRAIN_AUG_FILE, TRAIN_FILE

# Lightweight embedding model to check semantic similarity
filter_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def generate_augmented_data(input_path, output_path, max_samples=500):
    print("Loading original data")

    with open(input_path, "r") as f:
        lines = f.readlines()

    # Subset for reasonable augmented data at around 500 more samples
    lines = lines[:max_samples]

    valid_generated = 0

    with open(output_path, "w") as f_out:
        for line in tqdm(lines, desc="Generating Augmented Data"):
            rec = json.loads(line)
            original_text = rec["input"][0]

            # Parse the MAMS output to get aspect and sentiment
            pairs = eval(rec["output"])
            if not pairs:
                continue

            # We'll just augment the first aspect pair per sentence
            aspect, sentiment = pairs[0]

            prompt = f"""
            You are a data augmentation assistant. 
            Rewrite the following product review to use different phrasing, but you MUST keep the exact same sentiment toward the aspect.
            
            Review: "{original_text}"
            Aspect: "{aspect}"
            Sentiment: "{sentiment}"
            
            Return ONLY a JSON object with a single key "rewritten_review".
            Example: {{"rewritten_review": "The battery life on this is fantastic."}}
            """

            try:
                response = ollama.chat(
                    model="qwen2.5:1.5b",
                    messages=[{"role": "user", "content": prompt}],
                    format="json",
                    options={"temperature": 0.7},
                )

                # Parse LLM output
                result = json.loads(response["message"]["content"])
                new_text = result.get("rewritten_review", "")

                if not new_text:
                    continue

                # Compare original vs new
                emb_orig = filter_model.encode(original_text, convert_to_tensor=True)
                emb_new = filter_model.encode(new_text, convert_to_tensor=True)
                similarity = util.cos_sim(emb_orig, emb_new).item()

                # Keep only if similarity is high enough
                if similarity > 0.75:
                    new_rec = {
                        "task_type": rec.get("task_type", "generation"),
                        "dataset": "mams_augmented",
                        "input": [new_text],
                        "output": str([[aspect, sentiment]]),
                        "situation": rec.get("situation", "none"),
                        "label": "",
                        "extra": "",
                        "instruction": rec.get("instruction", ""),
                    }
                    f_out.write(json.dumps(new_rec) + "\n")
                    valid_generated += 1

            except Exception as e:
                print(e)
                continue

    print(f"\nLLM-Generated {valid_generated} valid augmented samples.")
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    generate_augmented_data(
        input_path=TRAIN_FILE,
        output_path=TRAIN_AUG_FILE,
        max_samples=500,  # Limit to 500 for resonable samples
    )
