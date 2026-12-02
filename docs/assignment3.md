# Multimodal Deep Learning

_Topic_ — News topic classification from images and headlines using N24News.

- Group G-05 — Đàm Hoài An, Nguyễn Hữu Minh Khôi, and Ngô Diễm Quyên.
- Course — CO3133 Deep Learning and Its Applications, Semester 261.
- Instructor — Lê Thành Sách.

This M3 submission reports validation results for checkpoint selection, held-out test scores, and measured inference latency.

## 1. Problem and Data

Given an article's RGB image and English headline, predict one of 24 editorial topics. We use N24News to compare how much each input contributes and whether token-level cross-attention improves on concatenating pooled features.

| Split | Image–headline pairs |
|---|---:|
| Train | 48,976 |
| Validation | 6,122 |
| Test | 6,120 |
| **Total** | **61,218** |

Preparation verified image decoding and complete image–headline pairs, with zero exclusions. Class frequencies range from 681 to 3,000 pairs, and the median headline contains nine whitespace-separated words. The group-aware split uses seed 44 and keeps groups formed by canonical URLs, image duplicates, and exact normalized headlines together. The split retains approximately 80/10/10 of each class across train, validation, and test. See the [dataset proposal](assignment3-proposal.md) for the dataset version and preparation details.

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

F1 reached its best validation score at epoch 7 of 10 completed epochs.

![Validation accuracy and macro-F1 for all four models](assets/assignment3/m2/comparison.png)

| Model | Training and validation curves |
|---|---|
| U1 | [Loss, accuracy, and macro-F1](assets/assignment3/m2/u1_learning_curves.png) |
| U2 | [Loss, accuracy, and macro-F1](assets/assignment3/m2/u2_learning_curves.png) |
| F1 | [Loss, accuracy, and macro-F1](assets/assignment3/m2/f1_learning_curves.png) |
| F2 | [Loss, accuracy, and macro-F1](assets/assignment3/m2/f2_learning_curves.png) |

## 5. Comparison and Error Analysis

Text-only outperformed image-only by 31.12 percentage points in macro-F1. Simple fusion improved on text-only by 3.48 points. Cross-attention improved on text-only by 2.15 points and trailed simple fusion by 1.32 points. For F2, training accuracy rose from 74.53% at epoch 5 to 78.67% at epoch 8, while validation accuracy fell from 70.29% to 69.59%. The train–validation divergence suggests overfitting after the selected epoch.

F2 classified 69 of the 268 validation articles labeled **Style** as **Fashion**. Style F1 fell from 35.67% with F1 to 25.74% with F2, while Education F1 increased from 68.79% to 70.73%. The effects of changing fusion vary by class.

![Per-class validation F1 for all four models, with sample counts](assets/assignment3/m2/per_class_comparison.png)

[F1 normalized confusion matrix](assets/assignment3/m2/f1_cm_normalized.png) · [F2 normalized confusion matrix](assets/assignment3/m2/f2_cm_normalized.png)

For one article about a plaster artwork, U2 predicted **Dance**, while U1 and F2 correctly predicted **Art & Design**. In another example, U2 correctly identified a headline about Kobe Bryant's memorial as **Sports**, while F2 predicted **Music**. Across validation, F2 was correct on 628 examples missed by U2 and wrong on 686 examples where at least one unimodal model was correct. These disagreements identify candidates for inspecting when the modalities help or conflict.

## 6. Held-Out Test and Inference

The four checkpoints selected on validation were evaluated on the same 6,120 held-out articles.

| Model | Best epoch | Test accuracy | Test macro-F1 | Test loss |
|---|---:|---:|---:|---:|
| U1 | 5 | 37.63% | 34.19% | 2.1301 |
| U2 | 16 | 65.70% | 64.08% | 1.1615 |
| F1 | **7** | **69.77%** | **67.51%** | **1.0104** |
| F2 | 5 | 68.42% | 65.83% | 1.0533 |

F1 leads the held-out comparison. Its macro-F1 is 3.43 percentage points above U2 and 1.67 points above F2.

Inference was measured on an NVIDIA GeForce RTX 4060 Laptop GPU with PyTorch 2.6.0+cu126. Each run used eight warm-up batches and 30 measured validation batches of 32. Forward timing includes encoder and classifier execution on device. End-to-end timing includes data loading, preprocessing, transfers, and returning predicted labels.

| Model | Forward median (ms) | Forward p95 (ms) | End-to-end median (ms) | End-to-end p95 (ms) | End-to-end samples/s |
|---|---:|---:|---:|---:|---:|
| U1 | 57.0 | 67.8 | 430.0 | 498.1 | 72.5 |
| U2 | 29.4 | 30.8 | 32.2 | 33.7 | 996.5 |
| F1 | 69.5 | 85.2 | 450.7 | 490.8 | 70.8 |
| F2 | 69.3 | 78.6 | 450.3 | 475.4 | 71.2 |

F1 and F2 had similar end-to-end latency at about 450 ms per batch. U2 processed about 997 headlines per second and gives a faster text-only reference.

## 7. Limitations and Conclusion

The comparison uses one split and one training seed. The dataset's editorial categories can overlap, and the grouping rules cannot rule out all event-level overlap. Inference measurements reflect this hardware, batch size, and preprocessing pipeline.

Under this setup, pooled concatenation gave the strongest validation result. Cross-attention added about 263,000 trainable parameters and improved on the text-only baseline, while its macro-F1 remained below F1.

## 8. Project Links

- [Source code and reproduction instructions](https://github.com/Sunnyngooo/CO3133_Group05_Assignment/tree/main/assignment3)
- [Final report PDF](assets/assignment3/m3/G-05_A3_Report.pdf)
- [YouTube presentation](https://www.youtube.com/watch?v=K04gHUjBox8)

### Additional Links

- [Held-out results and inference benchmark CSV](assets/assignment3/evaluation/test_and_inference.csv)
- [M1 Dataset Proposal](assignment3-proposal.md)
- [M2 validation results CSV](assets/assignment3/m2/comparison.csv)
- [Presentation slides on Canva](https://www.canva.com/design/DAHbz3LjCHw/xpa4HlshX2OP7se1GdDFuA/edit)
- [Checkpoint reconstruction instructions](https://github.com/Sunnyngooo/CO3133_Group05_Assignment/blob/main/assignment3/README.md#checkpoint-reconstruction)
- [Saved run evidence](https://github.com/Sunnyngooo/CO3133_Group05_Assignment/tree/main/outputs/assignment3/runs)
- [N24News paper](https://aclanthology.org/2022.lrec-1.729/) and [authors' repository](https://github.com/billywzh717/N24News)

## AI Usage Disclosure — Assignment 3

### AI Tool Disclosure

- **Tool:** OpenAI Codex.
- **Used by:** Nguyễn Hữu Minh Khôi.
- **Time / Development stage:** October–November 2026, during dataset preparation, implementation, training support, evaluation, analysis, and report and slide preparation.
- **Task:** Multimodal experiment planning, code implementation and debugging, data inspection, interpretation of saved results, visualization, and LaTeX formatting.
- **Prompt summary:** Requested an A3 workflow consistent with the earlier assignments, implementation of unimodal and fusion baselines, explanations of frozen encoders and cross-attention, test and inference commands, and report and slide revisions against the handbook.
- **AI contribution:** Generated and revised Python modules, configurations, checks, figures, explanatory text, LaTeX sources and presentation layouts. Codex also assisted with the preliminary inspection of 120 image–headline pairs. This exploratory review supplies descriptive observations and does not establish semantic correctness for the entire dataset.
- **Student editing and verification:** Directed implementation and layout revisions, reviewed reported outputs in the conversation, and ran the final test and inference commands locally. The group completed its final review of the submitted content.
- **Assistant verification:** Checked selected checkpoint epochs, sample IDs, labels, saved predictions, calculated metrics, configuration and manifest records. Cross-checked reported scores against saved run artifacts, inspected representative original images, compiled the LaTeX report, and reviewed rendered report pages and slides.
- **Affected files/sections:** A3 data preparation, models, training and evaluation scripts, metrics and visualization modules, configuration files, methodology and results, report sources, presentation slides, and the A3 assignment page.
- **Sources used for verification:** Course handbook, N24News paper and source metadata, project Python code and configurations, prepared manifests, saved training histories, checkpoint records, validation and test predictions, and inference benchmark JSON files.

- **Responsible member for final verification:** Nguyễn Hữu Minh Khôi.

### AI Usage Responsibility

The group retains responsibility for the implementation, experimental design, analysis, and submitted content. Reported quantitative results come from saved training and evaluation artifacts. AI-assisted explanations and qualitative interpretations require review alongside the code, data, and recorded outputs.
