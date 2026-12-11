import torch
from transformers import AutoModelForSequenceClassification


def build_model(num_labels=3, model_name="distilbert-base-uncased"):
    return AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=num_labels
    )


class FGM:
    def __init__(self, model, emb_name="embeddings"):
        self.model = model
        self.emb_name = emb_name
        self.backup = {}

    def attack(self, epsilon=1.0):
        for name, param in self.model.named_parameters():
            if param.requires_grad and self.emb_name in name:
                self.backup[name] = param.data.clone()
                grad_norm = torch.norm(param.grad)
                if grad_norm != 0:
                    r_at = epsilon * param.grad / (grad_norm + 1e-12)
                    param.data.add_(r_at)

    def restore(self):
        for name, param in self.model.named_parameters():
            if name in self.backup:
                param.data = self.backup[name]
        self.backup = {}
