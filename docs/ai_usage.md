# AI Usage Disclosure — Assignment 1

This document records the use of AI assistance during Assignment 1. The activities below describe AI contributions and the corresponding student verification. Each member remains responsible for implementing, reviewing, and validating their submitted work.

## 1. Model Architecture and Experimental Design

- **Tool:** ChatGPT (OpenAI, GPT-6)
- **Used by:** Ngô Diễm Quyên
- **Task:** Planning model architectures and a consistent experimental protocol.
- **Prompt summary:** Requested recommendations on selecting model configurations and training strategies for five Fashion-MNIST classifiers.
- **AI contribution:** Suggested layer configurations for CNN, LSTM and Transformers.
- **Student verification:** Reviewed the proposed configurations, implemented the models, performed sanity checks, and evaluated their behavior through training and validation results.
- **Affected files/sections:** `src/models/`, `configs/`
- **Responsible member:** Ngô Diễm Quyên

## 2. Code Implementation Guidance

- **Tool:** ChatGPT (OpenAI, GPT-6)
- **Used by:** Ngô Diễm Quyên
- **Task:** Implementing the model training, evaluation, and analysis pipeline.
- **Prompt summary:** Requested recommendations on organizing modules to satisfy the handbook requirements.
- **AI contribution:** Explained implementation logic, function responsibilities, expected inputs and outputs, and recommended module organization.
- **Student verification:** Independently implemented the main pipeline, integrated the components, and executed the scripts to verify functionality.
- **Affected files/sections:** `src/engine/`, `src/metrics/`, `src/models/`, `src/visualization/`, `scripts/`
- **Responsible member:** Ngô Diễm Quyên

## 3. Code Review and Debugging

- **Tool:** ChatGPT (OpenAI, GPT-6)
- **Used by:** Ngô Diễm Quyên
- **Task:** Assisting with debugging coding errors.
- **Prompt summary:** Requested assistance with debugging and explanations of errors involving tensor handling, configuration, checkpoint loading, JSON serialization, and visualization.
- **AI contribution:** Explained the causes of identified errors and suggested targeted corrections without replacing the overall implementation.
- **Student verification:** Applied the relevant corrections, reran affected functions and scripts, and inspected the resulting outputs.
- **Affected files/sections:** `src/models/`, `src/metrics/`, `src/visualization/`, `scripts/`
- **Responsible member:** Ngô Diễm Quyên

## 4. Sanity Test Generation and Debugging Support

- **Tool:** ChatGPT (OpenAI, GPT-6)
- **Used by:** Ngô Diễm Quyên
- **Task:** Creating sanity tests.
- **Prompt summary:** Requested test cases for model forward passes, tensor dimensions, parameter counts, gradient propagation, inference benchmarking, confusion matrices, and classification error analysis to ensure that the code worked as expected.
- **AI contribution:** Generated example sanity-test code, expected outputs, and validation assertions for detecting implementation errors.
- **Student verification:** Reviewed the generated tests to ensure they covered the requirements, executed the tests locally, reviewed the results, and corrected identified issues before running the full experiments.
- **Affected files/sections:** `tests/`
- **Responsible member:** Ngô Diễm Quyên

## 5. Evaluation and Visualization Support

- **Tool:** ChatGPT (OpenAI, GPT-6)
- **Used by:** Ngô Diễm Quyên
- **Task:** Designing evaluation procedures and visualizations for model comparison.
- **Prompt summary:** Requested guidance on inference benchmarking, learning curves, and correct/incorrect prediction visualizations.
- **AI contribution:** Recommended evaluation procedures, visualization layouts, and approaches to organizing experimental results.
- **Student verification:** Implemented the evaluation and visualization functions, checked generated figures, and compared calculated metrics with saved test results.
- **Affected files/sections:** `src/metrics/`, `src/visualization/`, `scripts/compare.py`, `scripts/analyze_error.py`; report Results section.
- **Responsible member:** Ngô Diễm Quyên

## 6. Report Writing and LaTeX Editing

- **Tool:** OpenAI Codex (exact model/version not recorded).
- **Used by:** Nguyễn Hữu Minh Khôi.
- **Task:** Report drafting, artifact review and LaTeX formatting, 24–28 October 2026.
- **Prompt summary:** Asked to complete the report from branch `a1`, clarify methodology and limitations, and revise layout and AI disclosure against the handbook.
- **AI contribution:** Drafted/revised text, tables and the pipeline diagram; organized original figures; checked saved artifacts and LaTeX compilation.
- **Student verification:** Directed content, layout and figure revisions. Codex cross-checked the handbook and committed `a1` records at `27ef182`, reconciled metrics and selected epochs, and compiled the LaTeX source. Final student verification remains the responsible member's task.
- **Affected files/sections:** `assignment1/report/`; cover, Sections 1–3, references and AI disclosure.
- **Responsible member:** Nguyễn Hữu Minh Khôi.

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
