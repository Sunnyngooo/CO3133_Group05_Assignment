"""Frozen pretrained encoders that retain spatial image/text token features."""

import hashlib
from pathlib import Path
from urllib.parse import urlsplit

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from transformers import AutoModel

from assignment3.src.utils.config import resolve_path


class FrozenEncoder(nn.Module):
    """Keep frozen BatchNorm/dropout in eval even when a parent calls train()."""

    def freeze(self):
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        super().train(False)
        return self


class ImageEncoder(FrozenEncoder):
    output_dim = 512

    def __init__(self, cache_dir, pretrained=True, local_files_only=False):
        super().__init__()
        model = resnet18(weights=None)
        self.weight_path = None
        if pretrained:
            weights = ResNet18_Weights.IMAGENET1K_V1
            filename = Path(urlsplit(weights.url).path).name
            self.weight_path = Path(cache_dir) / filename
            if local_files_only and not self.weight_path.is_file():
                raise FileNotFoundError(f"Image encoder weights are not cached: {self.weight_path}")
            state = torch.hub.load_state_dict_from_url(
                weights.url, model_dir=str(cache_dir), map_location="cpu",
                check_hash=True, weights_only=True,
            )
            # torch.hub checks during download; verify previously cached files too.
            digest = hashlib.sha256(self.weight_path.read_bytes()).hexdigest()
            expected_prefix = filename.rsplit("-", 1)[1].split(".", 1)[0]
            if not digest.startswith(expected_prefix):
                raise ValueError("Cached ResNet-18 weights do not match the expected SHA-256 prefix")
            model.load_state_dict(state)
        self.backbone = nn.Sequential(*list(model.children())[:-2])
        self.freeze()

    def forward(self, images):
        # no_grad creates normal tensors that downstream trainable heads can save
        # for backward; inference_mode tensors would restrict that use.
        with torch.no_grad():
            feature_map = self.backbone(images)
            return feature_map.flatten(2).transpose(1, 2).contiguous()


class TextEncoder(FrozenEncoder):
    def __init__(self, model_name=None, revision=None, cache_dir=None,
                 local_files_only=False, backbone=None):
        super().__init__()
        if backbone is None:
            if not model_name or not revision or cache_dir is None:
                raise ValueError("Pretrained text encoder needs model name, revision and cache directory")
            backbone = AutoModel.from_pretrained(
                model_name, revision=revision, cache_dir=str(cache_dir),
                local_files_only=local_files_only, use_safetensors=True,
                attn_implementation="eager",
            )
        self.backbone = backbone
        self.output_dim = self.backbone.config.dim
        self.freeze()

    def forward(self, input_ids, attention_mask):
        with torch.no_grad():
            return self.backbone(input_ids=input_ids, attention_mask=attention_mask,
                                 return_dict=True).last_hidden_state


def build_encoders(config, local_files_only=False):
    model = config["model"]
    return {
        "image": ImageEncoder(resolve_path("data/assignment3/cache/torch/checkpoints"),
                              local_files_only=local_files_only),
        "text": TextEncoder(model["text_encoder"], model["text_revision"],
                            resolve_path(config["cache_dir"]), local_files_only),
    }
