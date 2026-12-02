# Assignment 3 Report Outline

**Title**: Multimodal News Topic Classification with Images and Headlines

**Front matter**: HCMUT cover, group and course details, table of contents, and a summary of the research questions and validation findings.

1. **Problem and Data Description**
   - Motivation, prediction unit, input modalities, output labels, research questions.
   - N24News provenance, eligibility and completeness, class distribution, headline length, pair-quality audit.
   - Group-aware split, leakage checks, and preprocessing with verified batch shapes.
2. **Methodology**
   - Diagram from paired inputs to encoders, fusion, logits and evaluation.
   - U1 and U2 as unimodal references, F1 pooled concatenation, F2 text-to-image cross-attention.
   - Loss, metrics, trainable parameters, training recipe and checkpoint selection.
   - Experimental controls for modality comparison and cross-attention ablation.
3. **Implementation Results**
   - Run and checkpoint provenance, learning curves, and validation comparison.
   - Attention ablation, per-class differences and confusion matrices.
   - Case-level review of complementary cues, conflicting cues and shared failures.
   - Model size, training wall time, peak allocated CUDA memory and inference measurement status.
   - Limitations and conclusions tied to the research questions.

**Back matter**: References, artifact map, reproduction instructions, and AI usage disclosure.

**Completion criteria for the validation draft**: All report sections contain prose, every reported number is traceable to a saved run or data audit, and test metrics and inference latency are reported with their measurement protocols.
