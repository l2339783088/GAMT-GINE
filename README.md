# GAMT-GINE

GAMT-GINE is a geometry-aware multi-task graph neural network for protein–ligand
binding-affinity prediction. The model represents a protein–ligand complex as an
atom-level intermolecular graph, expands continuous interatomic distances with
Gaussian radial basis functions, and jointly learns a primary Kd/Ki task and an
auxiliary IC50 task.

This repository is the reproducibility package accompanying the manuscript. It
contains the source code, published split identifiers, five-fold pretrained
models for CASF-2013 and CASF-2016, similarity-experiment weights, derived
predictions, and runtime benchmark outputs.

## What is included

- GAMT-GINE and ablation model definitions.
- Raw, structure-filtered, label-filtered, and jointly filtered workflows.
- Five-fold training and ensemble evaluation scripts.
- CASF-2013 and CASF-2016 split identifiers.
- Pretrained five-fold models in `weights/` and `weights_gen/`.
- Thirty pretrained models for the TM-score-controlled similarity experiment.
- Reported per-complex prediction tables and runtime benchmark outputs.
- Target-class and similarity-diagnostic analysis scripts.

## What is not included

The original PDBbind/CASF protein and ligand structure files and the complete
PDBbind affinity index are not redistributed. Obtain the required data from the
official data provider under its applicable terms, then arrange it as described
in `docs/DATA_LAYOUT.md`.

The third-party US-align executable is also not redistributed. Download or
compile US-align from its official project page and pass its path to
`batch_tm_align.py --usalign`.

## Tested environment

The reported experiments used:

- Python 3.9.25
- PyTorch 2.7.1+cu118
- CUDA runtime used by PyTorch: 11.8
- PyTorch Geometric 2.6.1
- RDKit 2025.09.2
- NumPy 2.0.2
- SciPy 1.13.1
- pandas 2.3.3
- scikit-learn 1.6.1
- NVIDIA GeForce RTX 4090

The exact installed package list is preserved in `requirements-full.txt`.
Because CUDA-specific PyTorch and PyG wheels depend on the operating system and
CUDA configuration, install a compatible PyTorch/PyG stack first and then use
`requirements.txt` for the remaining dependencies.

## Quick verification

From the repository root:

```bash
python verify_release.py
```

This checks the split sizes, duplicate identifiers, train–test overlap, expected
weight counts, Python 3.9 syntax compatibility, and (when PyTorch is available)
checkpoint compatibility with `model.py`.

## Core workflow

### 1. Generate the published split lists

The published lists are already included under `processed_data/`. To regenerate
the baseline lists from local PDBbind index files:

```bash
python split.py
```

### 2. Build atom-level graph files

```bash
python generate_graphs.py
```

Graph files are written to `processed_data/graphs/` and are ignored by Git.

### 3. Train and evaluate the CASF-2013 workflow

```bash
python train.py
python test.py
```

The included pretrained models are in `weights/`.

### 4. Train and evaluate the CASF-2016 workflow

```bash
python train_gen.py
python test_gen.py
```

The included pretrained models are in `weights_gen/`.

### 5. Filtering experiments

The repository contains preparation, graph-generation, training, and evaluation
scripts for structure filtering, affinity-label filtering, and their joint
application. Exact split lists and reported predictions are included under
`processed_data/*_pipeline/splits/` and `outputs/`.

### 6. Similarity-controlled experiment

```bash
python extract_pdb.py
python batch_tm_align.py --usalign /path/to/USalign
python sample_data.py
python train_similarity.py
python plot_similarity_results.py
```

The published `tm_score_results.csv`, six 2,600-complex training lists, and all
30 pretrained similarity models are already included.

### 7. Runtime benchmark

```bash
python benchmark_gamt_gine.py inference --folds 5 --batch-size 32 --device cuda
python benchmark_gamt_gine.py preprocess --workers 8 --repeats 3
```

Reported benchmark outputs are in `results/runtime_benchmark/`.

## Repository map

- `model.py`: GAMT-GINE architecture.
- `generate_graphs.py`: raw PDB/SDF to PyTorch Geometric graph conversion.
- `train.py`, `test.py`: CASF-2013 workflow.
- `train_gen.py`, `test_gen.py`: CASF-2016 workflow.
- `prepare_*`, `train_*`, `test_*`: filtering experiments.
- `train_ablation.py`, `test_ablation.py`: architecture ablation experiments.
- `test_feature_ablation.py`: node/edge feature masking.
- `01_*.py`–`06_*.py`: target annotation and similarity diagnostics.
- `processed_data/`: published split identifiers and derived labels only.
- `weights/`, `weights_gen/`: main pretrained models.
- `saved_models/similarity_5fold/`: similarity-experiment checkpoints.
- `results/`, `outputs/`: reported derived predictions and benchmarks.

## Data and code availability text

Ready-to-paste manuscript and reviewer-response wording is provided in
`docs/AVAILABILITY_STATEMENTS.md` and `docs/REVIEWER_RESPONSE_TEMPLATE.md`.
Replace the repository placeholder with the final public GitHub URL after
publication.

## License

An MIT license template is provided as `LICENSE_TEMPLATE_MIT.txt`. Confirm that
this license is compatible with institutional and coauthor requirements, rename
it to `LICENSE`, and replace the copyright holder before public release.
