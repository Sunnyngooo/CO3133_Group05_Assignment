"""Deterministic preprocessing matching the planned frozen image encoder."""

from torchvision.models import ResNet18_Weights


def build_image_transform():
    # Enum preprocessing does not download the model weights.
    # Identical train/eval transforms keep frozen-feature caching reproducible.
    return ResNet18_Weights.IMAGENET1K_V1.transforms()
