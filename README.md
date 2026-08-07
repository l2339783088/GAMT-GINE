# GAMT-GINE

GAMT-GINE is a geometry-aware multi-task graph neural network for protein–ligand
binding-affinity prediction. A protein–ligand complex is represented as an
atom-level intermolecular graph. Atom types are encoded as node features, while
protein–ligand interatomic distances within 5.0 Å are expanded with Gaussian
radial basis functions (RBFs) and used as continuous edge features. The model
jointly learns a primary Kd/Ki pK task and an auxiliary IC50 pK task.

This repository is the public reproducibility package accompanying the
manuscript. It contains source code, exact released split identifiers, pretrained
five-fold models, derived predictions, filtering and similarity analyses,
runtime benchmarks, and the retrospective multi-target candidate-prioritization
case study added during revision.

Public repository: https://github.com/l2339783088/GAMT-GINE

## Reproducibility resources at a glance

- `docs/REPRODUCIBILITY.md` — end-to-end reproduction guide.
- `docs/ENVIRONMENT.md` — tested software stack and hardware information.
- `docs/DATA_LAYOUT.md` — expected local PDBbind/CASF folder layout.
- `docs/EXPERIMENT_MATRIX.md` — script/input/output mapping for each analysis.
- `configs/experiment_manifest.yaml` — machine-readable model/training settings.
- `reproduce.py` — convenience wrapper for the principal workflows.
- `verify_release.py` — automated integrity and consistency checks.
- `CHECKSUMS.sha256` — SHA-256 release checksums.
- `release_inventory.json` — file inventory for the release snapshot.

## What is included

- GAMT-GINE and architecture-ablation model definitions.
- Raw, structure-filtered, label-filtered, and jointly filtered workflows.
- Five-fold training and ensemble evaluation scripts.
- Exact CASF-2013 and CASF-2016 split identifiers.
- Five pretrained models for the CASF-2013 workflow in `weights/`.
- Five pretrained models for the CASF-2016 workflow in `weights_gen/`.
- Thirty pretrained models for the TM-score-controlled similarity experiment.
- Derived per-complex prediction tables and runtime benchmark outputs.
- Target annotation and training/test similarity diagnostic scripts.
- Retrospective multi-target candidate-prioritization analysis and curated
  outputs, including the representative PDE10A case.

## What is not included

The original PDBbind/CASF protein and ligand structure files and the complete
PDBbind affinity index are not redistributed. Obtain the required source data
from the official provider under its applicable access and use conditions, then
arrange the files as described in `docs/DATA_LAYOUT.md`.

The third-party US-align executable is also not redistributed. Obtain US-align
from its official project and provide its executable path to
`batch_tm_align.py --usalign` when reproducing the TM-score analysis.

## Tested environment

The released code was verified with:

- Python 3.9.25
- PyTorch 2.7.1+cu118
- CUDA runtime reported by PyTorch: 11.8
- PyTorch Geometric 2.6.1
- RDKit 2025.09.2
- NumPy 2.0.2
- SciPy 1.13.1
- pandas 2.3.3
- scikit-learn 1.6.1
- NVIDIA GeForce RTX 4090

The complete package snapshot is preserved in `requirements-full.txt` and a
compact environment record is provided in `environment-summary.txt`. See
`docs/ENVIRONMENT.md` for the installation order and the hardware information
used for the reported runtime benchmark.

## Installation

Create a Python 3.9 environment, install a PyTorch/PyTorch Geometric stack
compatible with the local operating system, NVIDIA driver, and CUDA setup, then
install the remaining direct dependencies:

```bash
python -m pip install -r requirements.txt
```

CUDA-specific PyTorch and PyG wheels are platform dependent; the exact package
versions present in the tested environment are recorded in
`requirements-full.txt`.

Confirm the installation:

```bash
python -c "import torch, torch_geometric, rdkit, numpy, scipy, pandas, sklearn; print(torch.__version__, torch.version.cuda, torch_geometric.__version__, rdkit.__version__, numpy.__version__, scipy.__version__, pandas.__version__, sklearn.__version__)"
```

## Verify the release

From the repository root:

```bash
python verify_release.py
```

This checks required release files, split sizes, duplicate identifiers,
train/test overlap, similarity-subset membership, checkpoint counts, prediction
file dimensions, Python 3.9 syntax, accidental private absolute user paths, and
release checksums. When PyTorch/PyG are available, the main checkpoints are also
checked against `model.py`.

A lightweight GitHub Actions workflow under `.github/workflows/` runs the same
release-integrity smoke test after repository updates.

## Quick start

The exact published split files and pretrained checkpoints are already included.
Raw structure files are required only for regenerating graph objects or analyses
that inspect the source structures.

### 1. Arrange the source data

Follow `docs/DATA_LAYOUT.md`. The expected top-level layout is:

```text
dataset/
├── index/
│   ├── v2016/
│   └── v2020.R1/
├── P-L_v2020.R1/
├── coreset_CASF-2013/
└── coreset_CASF-2016/
```

### 2. Regenerate split lists and graph objects

```bash
python split.py
python generate_graphs.py
```

The graph builder writes `processed_data/graphs/<pdb_id>.pt`. Generated graph
objects are intentionally ignored by Git because they can be reconstructed from
the licensed source data.

The same two steps can be launched through:

```bash
python reproduce.py prepare
```

### 3. Evaluate the released CASF-2013 ensemble

```bash
python test.py
```

The script loads the five released checkpoints from `weights/`, evaluates the
published 195-complex CASF-2013 test split, reports Pearson Rp, RMSE, and MAE,
and writes the per-complex prediction table to:

```text
results/CASF2013_predictions.csv
```

### 4. Evaluate the released CASF-2016 ensemble

```bash
python test_gen.py
```

The script loads the five released checkpoints from `weights_gen/`, evaluates
the published 285-complex CASF-2016 test split, reports Pearson Rp, RMSE, and
MAE, and writes:

```text
results/CASF2016_gen_predictions.csv
```

Both main evaluations can be run with:

```bash
python reproduce.py evaluate --benchmark all
```

## Main training protocol

The principal workflows use the following settings:

| Setting | Value |
| --- | --- |
| Atom node features | 17 dimensions |
| GINE layers | 4 |
| Hidden dimension | 128 |
| Distance cutoff | 5.0 Å |
| Gaussian RBF kernels | 32 |
| Activation | GELU |
| Batch normalization | not used |
| Dropout | 0.2 |
| Primary task | Kd/Ki pK prediction |
| Auxiliary task | IC50 pK prediction |
| Auxiliary loss weight | 0.5 |
| Loss | Smooth L1 |
| Optimizer | AdamW |
| Initial learning rate | 1e-4 |
| Weight decay | 1e-2 |
| Maximum epochs | 100 |
| Batch size | 16 |
| Scheduler | ReduceLROnPlateau |
| Scheduler patience | 10 epochs |
| Scheduler factor | 0.5 |
| Cross-validation | 5 folds |
| Fold assignment | KFold, shuffle=True, random_state=42 |
| Checkpoint criterion | highest validation Pearson Rp |
| Final prediction | mean of five fold-model predictions |

The same information is preserved in `configs/experiment_manifest.yaml`. Runtime
values remain defined directly in the released training scripts so that the
configuration can be audited against the implementation.

The fold assignment is fixed by `random_state=42`. Neural-network initialization,
mini-batch ordering, and GPU operations are not forced into a fully deterministic
mode, so independent retraining runs may show normal numerical variation.

### Retrain the CASF-2013 workflow

```bash
python train.py
```

### Retrain the CASF-2016 workflow

```bash
python train_gen.py
```

Or run both:

```bash
python reproduce.py train --benchmark all
```

## Data-filtering analyses

The repository includes three screening branches used to evaluate how data
filtering affects sample composition and external test performance:

- structure filtering;
- affinity-label filtering;
- joint structure + label filtering.

Their preparation, training, evaluation scripts, released splits, and output
locations are mapped in `docs/EXPERIMENT_MATRIX.md`.

## Architecture and feature ablations

Architecture ablations:

```bash
python train_ablation.py
python test_ablation.py
```

Node/edge feature masking using the main checkpoints:

```bash
python test_feature_ablation.py
```

## Similarity-controlled experiment

The training/test similarity experiment varies the fraction of training proteins
with TM-score > 0.5 relative to CASF-2016 test proteins while keeping each
training subset at 2,600 complexes.

```bash
python extract_pdb.py
python batch_tm_align.py --usalign /path/to/USalign
python sample_data.py
python train_similarity.py
python plot_similarity_results.py
```

The six released subset lists are in
`processed_data/splits/similarity_experiments/` and the 30 released checkpoints
are in `saved_models/similarity_5fold/`. Target-composition and prediction-error
diagnostics are available through `01_*.py`–`06_*.py` and
`results/similarity_diagnostics/`.

## Multi-target retrospective candidate prioritization

The revised manuscript includes a retrospective multi-target analysis based on
the CASF-2016 prediction table. The implementation is:

```text
analysis/multitarget_candidate_prioritization.py
```

After preparing the PDBbind affinity index, CASF-2016 structures, and target
annotations generated by `01_*.py`–`04_*.py`, run:

```bash
python analysis/multitarget_candidate_prioritization.py
```

or:

```bash
python reproduce.py multitarget
```

The released settings use a minimum of 4 complexes per target, an experimental
pK range of at least 1.5, homogeneous Kd or Ki measurements, a Top-2 follow-up
budget, 5,000 target-level bootstrap iterations, 10,000 random-ranking
iterations, and seed 42 for the statistical resampling/simulation analysis.

Curated outputs are under:

```text
results/multitarget_candidate_prioritization/
```

The released analysis contains 22 eligible target groups and 108 complexes. The
macro Top-2 retention rate is 0.682, exact Top-2 recovery rate is 0.364, and
macro pairwise ranking accuracy is 0.779. PDE10A (UniProt Q9Y233) is the
representative target selected by the predefined deterministic rule. See
`docs/MULTITARGET_CASE_STUDY.md` for details and interpretation limits.

## Runtime benchmark

```bash
python benchmark_gamt_gine.py inference --folds 5 --batch-size 32 --device cuda
python benchmark_gamt_gine.py preprocess --workers 8 --repeats 3
```

Released benchmark outputs are in `results/runtime_benchmark/`. The benchmark
hardware and software environment are documented in `docs/ENVIRONMENT.md`.

## Repository map

```text
GAMT-GINE/
├── model.py
├── train.py / test.py
├── train_gen.py / test_gen.py
├── reproduce.py
├── verify_release.py
├── configs/
│   └── experiment_manifest.yaml
├── analysis/
│   └── multitarget_candidate_prioritization.py
├── docs/
│   ├── DATA_LAYOUT.md
│   ├── ENVIRONMENT.md
│   ├── REPRODUCIBILITY.md
│   ├── EXPERIMENT_MATRIX.md
│   ├── MULTITARGET_CASE_STUDY.md
│   └── THIRD_PARTY.md
├── processed_data/
│   └── ... released split identifiers and derived labels
├── weights/
├── weights_gen/
├── saved_models/similarity_5fold/
├── results/
└── outputs/
```

The root-level filtering, ablation, target-annotation, similarity, and plotting
scripts are retained under their original filenames to avoid changing the
scientific workflow or path assumptions used in the experiments.

## Data and code availability

The source code, exact released split identifiers, pretrained models, derived
prediction tables, and scripts used to reproduce the principal analyses are
publicly available in this repository. Raw PDBbind/CASF files are not
redistributed and must be obtained from their official provider under the
applicable terms.

Ready-to-use availability wording is provided in
`docs/AVAILABILITY_STATEMENTS.md`.

## Release integrity and provenance

- `CHECKSUMS.sha256` contains SHA-256 hashes for the release files.
- `release_inventory.json` summarizes the release contents.
- `RELEASE_NOTES.md` records the reviewer-revision documentation update.
- `verify_release.py` provides an automated local integrity check.

## License

This repository is distributed under the MIT License. See `LICENSE` for details.
