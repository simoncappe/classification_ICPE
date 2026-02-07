from transformers import (
    CamembertForSequenceClassification
)
import torch
from torch.utils.data import Dataset


class TextDataset(Dataset):
    """
    Custom pyTorch dataset for tokenizing text data for Camembert.
    """
    def __init__(self,
                 texts: list[str],
                 labels: list[int],
                 tokenizer: CamembertForSequenceClassification.tokenizer_class,
                 max_length: int = 512
                 ):
        self.texts: list[str] = texts
        self.labels: list[int] = labels
        self.tokenizer: CamembertForSequenceClassification.tokenizer_class = tokenizer
        self.max_length: int = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )
        item: dict = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item

def freeze_base_model(model: CamembertForSequenceClassification)-> None:
    """
    Freeze the base Camembert model to prevent its weights from being updated during training.

    Args
    ----------
    model
        A CamembertForSequenceClassification model whose base model (the Camembert encoder) will be frozen. 
    """
    for param in model.base_model.parameters():
        param.requires_grad = False


def make_camembert_classifier(num_labels: int,
                              freeze_encoder: bool = True
                              )->CamembertForSequenceClassification:
    """
    Creates a CamembertForSequenceClassification model and freezes it if asked

    Args
    ----------
    num_labels
        The number of label to predict in the classification task
    freeze_encoder
        Boolean indicating if you should freeze the encoder in order to train onlt the classification head
        (default : True)

    Returns
    ----------
    model
        A pretrained model with freezed encoder if needed. 
    """
    model = CamembertForSequenceClassification.from_pretrained(
        "camembert-base",
        num_labels=num_labels
    )

    if freeze_encoder:
        freeze_base_model(model)

    return model



