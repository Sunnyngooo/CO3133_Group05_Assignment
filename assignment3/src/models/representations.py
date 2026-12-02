"""Projection and pooling shared by unimodal and multimodal classifiers."""

import torch
from torch import nn


class TokenProjection(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, tokens):
        return self.linear(tokens)


def mean_pool(tokens):
    return tokens.mean(dim=1)


def masked_mean_pool(tokens, attention_mask):
    if tokens.shape[:2] != attention_mask.shape:
        raise ValueError("Token and mask batch/sequence dimensions must agree")
    counts = attention_mask.sum(dim=1, keepdim=True)
    if (counts == 0).any():
        raise ValueError("Every headline must have at least one valid token")
    # masked_fill also discards NaN/Inf in ignored positions instead of NaN * 0.
    masked = tokens.masked_fill(~attention_mask.bool().unsqueeze(-1), 0)
    return masked.sum(dim=1) / counts.to(tokens.dtype)
