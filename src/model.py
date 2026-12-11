from transformers import AutoModelForSequenceClassification


def build_model(num_labels=3, model_name="distilbert-base-uncased"):
    return AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=num_labels
    )
