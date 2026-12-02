# Assignment 3 — Multimodal News Topic Classification

Group G-05 uses N24News images and headlines to classify 24 editorial sections.
The prepared data contains 61,218 pairs with 48,976 training, 6,122 validation
and 6,120 test examples, split by duplicate-aware groups with seed 44.
All four models use frozen pretrained encoders.

## Deliverables

- [Assignment page](https://sunnyngooo.github.io/CO3133_Group05_Assignment/assignment3/)
- [Final report PDF](../docs/assets/assignment3/m3/G-05_A3_Report.pdf)
- [LaTeX report source](report/main.tex)
- [Presentation slides](https://www.canva.com/design/DAHbz3LjCHw/xpa4HlshX2OP7se1GdDFuA/edit)
- [YouTube presentation](https://www.youtube.com/watch?v=K04gHUjBox8)
- [Test and inference CSV](../docs/assets/assignment3/evaluation/test_and_inference.csv)
- [AI disclosure](../docs/assignment3.md#ai-usage-disclosure-assignment-3)

| Model | Best epoch | Validation macro-F1 | Test accuracy | Test macro-F1 |
|---|---:|---:|---:|---:|
| U1 image-only | 5 | 35.52% | 37.63% | 34.19% |
| U2 headline-only | 16 | 66.64% | 65.70% | 64.08% |
| F1 concatenation | 7 | 70.12% | 69.77% | 67.51% |
| F2 cross-attention | 5 | 68.80% | 68.42% | 65.83% |

F1 uses pooled concatenation. F2 adds four-head text-to-image attention.
Both use 256-dimensional projections and a 256-unit hidden classifier.
The recipe uses cross-entropy, AdamW, batch size 32, learning rate 0.0003,
weight decay 0.01, dropout 0.1, at most 20 epochs and patience 3.
Highest validation macro-F1 selects the checkpoint, with lower validation
loss breaking ties. Selected checkpoints receive held-out test evaluation.

## Installation

The recorded environment is Windows, Python 3.11.9, RTX 4060 Laptop GPU,
PyTorch 2.6.0+cu126, torchvision 0.21.0+cu126 and Transformers 4.57.1.
Run these PowerShell commands from the repository root.

~~~powershell
py -3.11 -m venv .venv-a3
$py = '.\.venv-a3\Scripts\python.exe'
& $py -m pip install --extra-index-url https://download.pytorch.org/whl/cu126 -r assignment3/requirements-training.txt
~~~

The [training lock file](requirements-training-lock.txt) records additional
installed packages. Package versions, GPU hardware and source assets affect
repeatability.

## Dataset preparation

Retrieve the metadata from the pinned authors' repository revision.

~~~powershell
New-Item -ItemType Directory -Force data/assignment3/raw | Out-Null
Invoke-WebRequest -Uri 'https://raw.githubusercontent.com/billywzh717/N24News/047a2bc3f4df0ea738b847a4ac3a6bd6aa2e4106/nytimes_dataset.json' -OutFile data/assignment3/raw/nytimes_dataset.json
(Get-FileHash data/assignment3/raw/nytimes_dataset.json -Algorithm SHA256).Hash
~~~

Expected metadata SHA-256 is
47145500b7161cf90914c2dfc7e4d269931e06f74958d7b89d8a6d40f82b2ede.

~~~powershell
& $py -m assignment3.scripts.audit_metadata --source-revision 047a2bc3f4df0ea738b847a4ac3a6bd6aa2e4106 --retrieved-date 2026-10-14
& $py -m assignment3.scripts.download_images --per-class 0 --workers 16 --run-name full_seed44_original --image-source original
& $py -m assignment3.scripts.prepare_data --run-name full_seed44_original --seed 44
~~~

Use the actual retrieval date for a new audit. Downloads can resume valid
files. Original images occupy about 6.36 GB. Compare image exclusions and
regenerated manifest hashes with the saved run configurations if upstream
assets change. Preparation creates train.jsonl, validation.jsonl, test.jsonl
and label_mapping.json under data/assignment3/processed/full_seed44_original/.
It groups normalized headlines, canonical URLs and duplicate images before
split allocation.

The [EDA notebook](notebooks/eda_full.ipynb) reads the preparation outputs.
[Data documentation](DATASET.md) describes the audit and split.

## Download pretrained weights

Populate the weight and tokenizer caches before training. This command
downloads the frozen encoders and tokenizer, then exits.

~~~powershell
@'
from assignment3.src.models.encoders import build_encoders
from assignment3.src.data.loader import build_tokenizer
from assignment3.src.utils.config import load_config
config = load_config()
build_encoders(config, local_files_only=False)
build_tokenizer(config, local_files_only=False)
print("Pretrained weights and tokenizer are ready.")
'@ | & $py -
~~~

The text revision is 12040accade4e8a0f71eabdb258fecc2e7e948be.
The image checkpoint is torchvision ResNet-18 IMAGENET1K_V1.
Both encoders run online with frozen pretrained weights.

## Tests

Offline tests use synthetic inputs and temporary directories.

~~~powershell
& $py -m unittest discover -s assignment3/test -p 'test_*.py'
~~~

## Checkpoint reconstruction

Generate new checkpoints with these independent runs. Each command uses
the published recipe. Choose new names if the output directories exist.

~~~powershell
& $py -u -m assignment3.scripts.run_training --config configs/assignment3-training.yaml --model image_only --run-name reproduce_u1
& $py -u -m assignment3.scripts.run_training --config configs/assignment3-training.yaml --model text_only --run-name reproduce_u2
& $py -u -m assignment3.scripts.run_training --config configs/assignment3-remove-attention.yaml --model concat --run-name reproduce_f1
& $py -u -m assignment3.scripts.run_training --config configs/assignment3-cross-attention.yaml --model cross_attention --run-name reproduce_f2
~~~

For a one-batch integration check, use a new run name and add --smoke.
Training saves best.pt under checkpoints/assignment3/RUN_NAME/.
Run folders under outputs/assignment3/runs/RUN_NAME/ contain config,
status, history, metrics, predictions and a source archive.

Evaluate the reconstructed checkpoint after model selection.

~~~powershell
$run = 'reproduce_f1'
& $py -u -m assignment3.scripts.evaluate --run-dir "outputs/assignment3/runs/$run" --split test --device cuda
& $py -u -m assignment3.scripts.benchmark_inference --run-dir "outputs/assignment3/runs/$run" --warmup 8 --batches 30
~~~

Repeat for U1, U2 and F2. Evaluation writes evaluation_test.json.
Benchmarking writes inference_benchmark.json using validation batches,
batch size 32 and synchronized forward and end-to-end timings.
Existing evaluations are preserved. Exact numerical replay depends on
the software environment, data hashes and recorded random execution state.

## Recorded experiments

| Model | Saved run ID |
|---|---|
| U1 | online_baselines_20261109_image_only |
| U2 | online_baselines_20261109_text_only |
| F1 | concat_seed44_20261117_193815 |
| F2 | f2_smoke_verified_20261114_cross_attention |

The [run folders](../outputs/assignment3/runs/) include configuration,
history, summaries, validation predictions, test metrics and predictions,
inference benchmarks and original source archives.
The [validation export](../outputs/assignment3/reports/reviewed_20261117/)
provides numeric per-class tables and confusion matrices.
Retraining with the instructions above reconstructs checkpoints for the
same model variants. Report tables identify selected epochs and compute scope.

## Report build

Compile main.tex from assignment3/report/ with XeLaTeX, using at least
two passes for references and contents. The public PDF is
docs/assets/assignment3/m3/G-05_A3_Report.pdf.
