"""PyTorch multi-layer neural network for TF-IDF sentiment classification."""
from __future__ import annotations

import torch
from torch import nn

import config


class SentimentMLP(nn.Module):
    """Input -> [Linear -> BatchNorm -> ReLU -> Dropout] x N -> Linear(num_classes).

    ``forward`` returns raw logits (what ``nn.CrossEntropyLoss`` expects).
    Use :meth:`predict_proba` to obtain Softmax probabilities at inference time.
    """

    def __init__(self, input_dim: int, hidden_dims=config.HIDDEN_DIMS,
                 dropouts=config.DROPOUTS, num_classes: int = config.NUM_CLASSES):
        super().__init__()
        if len(hidden_dims) != len(dropouts):
            raise ValueError("hidden_dims and dropouts must have the same length")
        self.input_dim = int(input_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.dropouts = tuple(float(d) for d in dropouts)
        self.num_classes = int(num_classes)

        layers: list[nn.Module] = []
        in_features = self.input_dim
        for hidden, p in zip(self.hidden_dims, self.dropouts):
            layers += [nn.Linear(in_features, hidden), nn.BatchNorm1d(hidden),
                       nn.ReLU(), nn.Dropout(p)]
            in_features = hidden
        layers.append(nn.Linear(in_features, self.num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)                       # raw logits

    @torch.inference_mode()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Softmax probabilities; switches to eval mode (BatchNorm/Dropout) first."""
        self.eval()
        return torch.softmax(self(x), dim=1)

    def get_config(self) -> dict:
        return {"input_dim": self.input_dim, "hidden_dims": list(self.hidden_dims),
                "dropouts": list(self.dropouts), "num_classes": self.num_classes}

    @classmethod
    def from_config(cls, cfg: dict) -> "SentimentMLP":
        return cls(cfg["input_dim"], cfg["hidden_dims"], cfg["dropouts"], cfg["num_classes"])


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return (trainable, total) parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


def model_summary(model: SentimentMLP) -> str:
    trainable, total = count_parameters(model)
    return (f"{model}\n\nInput dimension : {model.input_dim}\n"
            f"Output dimension: {model.num_classes}\n"
            f"Trainable parameters: {trainable:,} (total {total:,})")
