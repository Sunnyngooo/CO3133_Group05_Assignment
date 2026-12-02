"""Shared plotting setup and model labels."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def display_name(run):
    names = {"image_only": "U1 Image-only", "text_only": "U2 Text-only",
             "concat": "F1 Concat", "cross_attention": "F2 Cross-attention"}
    label = names[run["summary"]["model"]]
    return label + " *" if run["config"].get("continuation") else label
