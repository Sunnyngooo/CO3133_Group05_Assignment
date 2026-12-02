"""Build a feature classifier or its end-to-end frozen-encoder wrapper."""

from torch import nn

from assignment3.src.models.encoders import ImageEncoder, TextEncoder
from assignment3.src.models.fusion import ConcatClassifier, CrossAttentionClassifier
from assignment3.src.models.unimodal import ImageOnlyClassifier, TextOnlyClassifier
from assignment3.src.utils.config import resolve_path


def build_classifier(config, num_classes):
    settings = config["model"]
    classes = {"image_only": ImageOnlyClassifier, "text_only": TextOnlyClassifier,
               "concat": ConcatClassifier, "cross_attention": CrossAttentionClassifier}
    name = settings["name"]
    if name not in classes:
        raise ValueError(f"Unknown classifier: {name}")
    kwargs={"num_classes":num_classes,"fusion_dim":settings.get("fusion_dim",256),
            "hidden_dim":settings.get("hidden_dim",256),"dropout":settings.get("dropout",0.1)}
    if name=="cross_attention":
        kwargs["attention_heads"]=settings.get("attention_heads",4)
    return classes[name](**kwargs)


class NewsClassifier(nn.Module):
    def __init__(self, classifier, encoders):
        super().__init__()
        self.classifier = classifier
        self.encoders = nn.ModuleDict(encoders)

    def forward(self, batch):
        features = {}
        if "image" in self.encoders:
            features["image_features"] = self.encoders["image"](batch["images"])
        if "text" in self.encoders:
            features["text_features"] = self.encoders["text"](batch["input_ids"], batch["attention_mask"])
            features["attention_mask"] = batch["attention_mask"]
        return self.classifier(features)


def build_model(config, num_classes, local_files_only=False):
    classifier = build_classifier(config, num_classes)
    settings = config["model"]
    encoders = {}
    if "image" in classifier.modalities:
        encoders["image"] = ImageEncoder(resolve_path("data/assignment3/cache/torch/checkpoints"),
                                         local_files_only=local_files_only)
    if "text" in classifier.modalities:
        encoders["text"] = TextEncoder(settings["text_encoder"], settings["text_revision"],
                                       resolve_path(config["cache_dir"]), local_files_only)
    return NewsClassifier(classifier, encoders)
