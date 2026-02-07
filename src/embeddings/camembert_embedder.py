import torch
from transformers import AutoTokenizer, AutoModel

class CamembertEmbedder:
    """
    Simple embedder using CamemBERT. Supports CLS and mean pooling.

    Args
    ----------
    model_name: str
        HuggingFace model name (default: "camembert-base")
    device: str
        Device to run the model on 
    max_length: int
        Maximum sequence length (default: 512)
    """
    def __init__(
        self,
        model_name="camembert-base",
        device=None,
        max_length=512
    ):
        self.device: str = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length: int = max_length

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def embed(self, texts, pooling="cls"):
        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        ).to(self.device)

        outputs = self.model(**inputs)
        hidden_states: torch.Tensor = outputs.last_hidden_state  # (B, T, H)

        if pooling == "cls":
            return hidden_states[:, 0, :].cpu().numpy()

        if pooling == "mean":
            mask: torch.Tensor = inputs.attention_mask.unsqueeze(-1)
            return (hidden_states * mask).sum(1) / mask.sum(1)

        raise ValueError("Unknown pooling")
