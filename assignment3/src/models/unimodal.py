"""Image-only and text-only heads over frozen encoder features."""

from torch import nn

from assignment3.src.models.mlp import MLPClassifier
from assignment3.src.models.representations import TokenProjection, mean_pool, masked_mean_pool


class ImageOnlyClassifier(nn.Module):
    modalities = ("image",)

    def __init__(self, num_classes, fusion_dim=256, hidden_dim=256, dropout=0.1):
        super().__init__()
        self.projection = TokenProjection(512, fusion_dim)
        self.norm = nn.LayerNorm(fusion_dim)
        self.head = MLPClassifier(fusion_dim, (hidden_dim,), num_classes, dropout)

    def forward(self, features):
        pooled = mean_pool(self.norm(self.projection(features["image_features"])))
        return self.head(pooled)


class TextOnlyClassifier(nn.Module):
    modalities = ("text",)

    def __init__(self, num_classes, fusion_dim=256, hidden_dim=256, dropout=0.1):
        super().__init__()
        self.projection = TokenProjection(768, fusion_dim)
        self.norm = nn.LayerNorm(fusion_dim)
        self.head = MLPClassifier(fusion_dim, (hidden_dim,), num_classes, dropout)

    def forward(self, features):
        tokens = self.norm(self.projection(features["text_features"]))
        return self.head(masked_mean_pool(tokens, features["attention_mask"]))
