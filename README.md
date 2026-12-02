# CO3133 Group 5

Repository structure and reproducibility details for all three assignments.

## Assignment 3 - M1 Dataset Proposal

Assignment 3 studies N24News image/headline topic classification. M1 covers the
dataset proposal, preliminary EDA and planned experiments. The main scope is
61,218 valid pairs across 24 classes, split into 48,976 train / 6,122 validation /
6,120 test pairs using group-aware splitting with seed 44.

- [M1 assignment page](docs/assignment3.md)
- [Dataset proposal](assignment3/PROPOSAL.md)
- [Public proposal](docs/assignment3-proposal.md)
- [Data-preparation materials on A3](https://github.com/Sunnyngooo/CO3133_Group05_Assignment/tree/A3/assignment3)

## Repository layout

```text
assignment_1/      # Assignment 1 code
assignment_2/      # Assignment 2 code
assignment_3/      # Assignment 3 code
configs/           # Assignment configs (includes seeds)
requirements.txt   # Pinned dependency versions
AI_USAGE.md        # AI usage declaration
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset preparation

Set up the dataset path for each assignment in the corresponding config file:

- `configs/assignment1.yaml`
- `configs/assignment2.yaml`
- `configs/assignment3.yaml`

Then prepare data:

```bash
python assignment_1/train.py --config configs/assignment1.yaml --prepare-only
python assignment_2/train.py --config configs/assignment2.yaml --prepare-only
python -m assignment3.scripts.prepare_data --run-name full_seed44_original
```

## Train

```bash
python assignment_1/train.py --config configs/assignment1.yaml
python assignment_2/train.py --config configs/assignment2.yaml
python -m assignment3.scripts.run_training --config configs/assignment3-training.yaml --model concat
```

## Evaluate

```bash
python assignment_1/evaluate.py --config configs/assignment1.yaml
python assignment_2/evaluate.py --config configs/assignment2.yaml
python -m assignment3.scripts.evaluate --run-dir outputs/assignment3/runs/RUN_NAME --split test
```

## Reproducibility details

- **Seed settings**: Stored in each config file (`seed` field).
- **Dependency versions**: Pinned in `requirements.txt`.
- **Hardware information**: Experiments were run on a Linux machine with CPU-only execution (minimum 8 GB RAM recommended). If GPU is available, set device in config as needed.
- **Checkpoints**: Use `checkpoint_dir` from each config. If a checkpoint is missing, rerun the train command for that assignment to reconstruct it.

## Links

- Report: [Report placeholder](./report/README.md)
- Assignment page: [Assignment brief](./ASSIGNMENT_PAGE.md)

## Additional documentation

- [AI usage statement](./AI_USAGE.md)

## Assignment 3 final submission

Use the [A3 README](assignment3/README.md) for its Windows CUDA environment,
dataset and pretrained-weight downloads, training, evaluation and checkpoint
reconstruction instructions.

- [Final report](docs/assets/assignment3/m3/G-05_A3_Report.pdf)
- [Assignment 3 page](https://sunnyngooo.github.io/CO3133_Group05_Assignment/assignment3/)
- [Slides](https://www.canva.com/design/DAHbz3LjCHw/xpa4HlshX2OP7se1GdDFuA/edit)
- [YouTube presentation](https://www.youtube.com/watch?v=K04gHUjBox8)
