# Multimodal Deep Learning

_Topic_ — News topic classification from images and headlines using N24News.

- Group G-05 — Đàm Hoài An, Nguyễn Hữu Minh Khôi, and Ngô Diễm Quyên.
- Course — CO3133 Deep Learning and Its Applications, Semester 261.
- Instructor — Lê Thành Sách.

This M2 draft reports results on the shared validation split.

## 1. Problem and Data

Given an article's RGB image and English headline, predict one of 24 editorial topics. We use N24News to compare how much each input contributes and whether token-level cross-attention improves on concatenating pooled features.

| Split | Image–headline pairs |
|---|---:|
| Train | 48,976 |
| Validation | 6,122 |
| Test | 6,120 |
| **Total** | **61,218** |

Preparation verified image decoding and complete image–headline pairs, with zero exclusions. Class frequencies range from 681 to 3,000 pairs, and the median headline contains nine whitespace-separated words. The group-aware split uses seed 44 and keeps groups formed by canonical URLs, image duplicates, and exact normalized headlines together. The split retains approximately 80/10/10 of each class across train, validation, and test. See the [dataset proposal](assignment3-proposal.md) for the dataset version, preparation details, and usage conditions.

![Class counts in the full metadata and prepared dataset](assets/assignment3/class_distribution.png)

![Headline length, image dimensions, and split counts](assets/assignment3/input_and_split_stats.png)

## 2. Methodology

Each model sees the same article IDs and labels. Images are resized and center-cropped to 224 × 224 before ImageNet normalization. Headlines are tokenized and padded to 64 tokens. The pretrained ResNet-18 and DistilBERT encoders remain frozen. Image projection and text projection map encoder features to 256 dimensions before the trainable classification head.

| Model | Architecture |
|---|---|
| **U1 — Image-only** | ResNet-18 spatial features → projection and LayerNorm → mean pooling → MLP |
| **U2 — Text-only** | DistilBERT token features → projection and LayerNorm → masked mean pooling → MLP |
| **F1 — Simple fusion** | Pool the image and text features separately → concatenate both vectors → MLP |
| **F2 — Cross-attention** | Headline tokens query image regions through four-head cross-attention → residual, normalization and pooling → concatenate with pooled image features → MLP |

All four models use cross-entropy loss. F1 also provides the no-attention counterpart to F2, sharing the pooling and classification design.

## 3. Experimental Setup

| Setting | Value |
|---|---|
| Optimizer | AdamW, learning rate 0.0003, weight decay 0.01 |
| Training | Batch size 32, dropout 0.1, seed 44 |
| Checkpoint selection | Highest validation macro-F1, with lower validation loss as a tiebreaker |
| Epoch budget | Up to 20 epochs, early-stopping patience of 3 |
| Environment | Windows, NVIDIA RTX 4060 Laptop GPU (8 GB), Python 3.11.9, PyTorch 2.6.0+cu126, Transformers 4.57.1 |

The frozen encoders run online. All scores below use the selected checkpoints on the same 6,122 validation examples.

## 4. Results

| Model | Validation accuracy | Validation macro-F1 | Selected epoch | Trainable parameters |
|---|---:|---:|---:|---:|
| U1 — Image-only | 38.32% | 35.52% | 5 | 203,800 |
| U2 — Text-only | 67.66% | 66.64% | 16 | 269,336 |
| **F1 — Simple fusion** | **71.43%** | **70.12%** | **7** | **466,712** |
| F2 — Cross-attention | 70.29% | 68.80% | 5 | 729,880 |

F1 reached its best score at epoch 7 in the run started from scratch. After an interruption, training restarted from that checkpoint with a reset RNG and shuffle state. Epochs 8–10 did not improve on epoch 7.

![Validation accuracy and macro-F1 for all four models](assets/assignment3/m2/comparison.png)

| Model | Training and validation curves |
|---|---|
| U1 | [Loss, accuracy, and macro-F1](assets/assignment3/m2/u1_learning_curves.png) |
| U2 | [Loss, accuracy, and macro-F1](assets/assignment3/m2/u2_learning_curves.png) |
| F1 | [Loss, accuracy, and macro-F1 with the restart boundary](assets/assignment3/m2/f1_learning_curves.png) |
| F2 | [Loss, accuracy, and macro-F1](assets/assignment3/m2/f2_learning_curves.png) |

## 5. Comparison and Error Analysis

Text-only outperformed image-only by 31.12 percentage points in macro-F1. Simple fusion improved on text-only by 3.48 points. Cross-attention improved on text-only by 2.15 points and trailed simple fusion by 1.32 points. For F2, training accuracy rose from 74.53% at epoch 5 to 78.67% at epoch 8, while validation accuracy fell from 70.29% to 69.59%. The train–validation divergence suggests overfitting after the selected epoch.

F2 classified 69 of the 268 validation articles labeled **Style** as **Fashion**. Style F1 fell from 35.67% with F1 to 25.74% with F2, while Education F1 increased from 68.79% to 70.73%. The effects of changing fusion vary by class.

![Per-class validation F1 for all four models, with sample counts](assets/assignment3/m2/per_class_comparison.png)

[F1 normalized confusion matrix](assets/assignment3/m2/f1_cm_normalized.png) · [F2 normalized confusion matrix](assets/assignment3/m2/f2_cm_normalized.png)

For one article about a plaster artwork, U2 predicted **Dance**, while U1 and F2 correctly predicted **Art & Design**. In another example, U2 correctly identified a headline about Kobe Bryant's memorial as **Sports**, while F2 predicted **Music**. Across validation, F2 was correct on 628 examples missed by U2 and wrong on 686 examples where at least one unimodal model was correct. These disagreements identify candidates for inspecting when the modalities help or conflict.

## 6. Limitations and Conclusion

The comparison uses one split and one training seed. The F1 continuation changed its shuffle sequence, and the selected checkpoint predates that continuation. The dataset's editorial categories can overlap, and the grouping rules cannot rule out all event-level overlap. Test evaluation and measured inference latency remain pending.

Under this setup, pooled concatenation gave the strongest validation result. Cross-attention added about 263,000 trainable parameters and improved on the text-only baseline, while its macro-F1 remained below F1.

## 7. Project Links

- [M1 Dataset Proposal](assignment3-proposal.md)
- [M2 validation results CSV](assets/assignment3/m2/comparison.csv)
- [Dataset preparation on the A3 branch](https://github.com/Sunnyngooo/CO3133_Group05_Assignment/tree/A3/assignment3)
- [N24News paper](https://aclanthology.org/2022.lrec-1.729/) and [authors' repository](https://github.com/billywzh717/N24News)
