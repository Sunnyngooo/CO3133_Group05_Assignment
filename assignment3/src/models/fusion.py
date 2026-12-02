"""Simple feature concatenation baseline, with shared projection/pooling rules."""

import torch
from torch import nn

from assignment3.src.models.mlp import MLPClassifier
from assignment3.src.models.representations import TokenProjection, mean_pool, masked_mean_pool


class ConcatClassifier(nn.Module):
    modalities = ("image", "text")

    def __init__(self, num_classes, fusion_dim=256, hidden_dim=256, dropout=0.1):
        super().__init__()
        self.image_projection = TokenProjection(512, fusion_dim)
        self.text_projection = TokenProjection(768, fusion_dim)
        self.image_norm = nn.LayerNorm(fusion_dim)
        self.text_norm = nn.LayerNorm(fusion_dim)
        self.head = MLPClassifier(2 * fusion_dim, (hidden_dim,), num_classes, dropout)

    def forward(self, features):
        image = mean_pool(self.image_norm(self.image_projection(features["image_features"])))
        text = masked_mean_pool(self.text_norm(self.text_projection(features["text_features"])),
                                features["attention_mask"])
        return self.head(torch.cat((image, text), dim=1))


class CrossAttentionClassifier(ConcatClassifier):
    """Add text-to-image attention before the same F1 normalization/pooling/head.

    F1 is the exact remove-attention architecture: using the inherited projections,
    norms and head without this attention branch reproduces ConcatClassifier.
    """

    def __init__(self, num_classes, fusion_dim=256, hidden_dim=256, dropout=0.1,
                 attention_heads=4, use_attention=True):
        super().__init__(num_classes, fusion_dim, hidden_dim, dropout)
        if fusion_dim % attention_heads:
            raise ValueError("fusion_dim must be divisible by attention_heads")
        self.use_attention = use_attention
        if use_attention:
            self.attention = nn.MultiheadAttention(fusion_dim, attention_heads,
                                                   dropout=dropout, batch_first=True)

    def forward(self, features):
        image_tokens = self.image_projection(features["image_features"])
        text_tokens = self.text_projection(features["text_features"])
        if self.use_attention:
            attended, _ = self.attention(text_tokens, image_tokens, image_tokens,
                                         need_weights=True)
            text_tokens = text_tokens + attended
        image = mean_pool(self.image_norm(image_tokens))
        text = masked_mean_pool(self.text_norm(text_tokens), features["attention_mask"])
        return self.head(torch.cat((image, text), dim=1))
