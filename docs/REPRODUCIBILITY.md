# Reproducibility guide

This guide gives a single end-to-end path from source data to the principal
GAMT-GINE analyses. All commands are intended to be executed from the repository
root.

## 1. What is included in the release

The repository contains the model source code, published PDB identifier splits,
main five-fold checkpoints, similarity-experiment checkpoints, evaluation
scripts, derived prediction files, runtime benchmark outputs, and the
multi-target retrospective candidate-prioritization analysis.

Raw PDBbind/CASF structures and the complete PDBbind affinity index are not
redistributed. Obtain them from the official provider under the applicable
terms, then arrange them according to `docs/DATA_LAYOUT.md`.

## 2. Verify the downloaded release

Before running experiments:

```bash
python verify_release.py
```

The verifier checks published split sizes, duplicate identifiers, train/test
overlap, similarity-subset membership, checkpoint counts, required release
files, and Python 3.9 syntax. If PyTorch and PyTorch Geometric are installed, it
also checks that the main checkpoints are compatible with `model.py`.

For a concise wrapper around the principal workflows, use:

```bash
python reproduce.py --help
```

## 3. Prepare the source-data layout

Required local structure:

```text
dataset/
├── index/
│   ├── v2016/INDEX_general_PL_data.2016
│   └── v2020.R1/INDEX_general_PL.2020R1.lst
├── P-L_v2020.R1/<pdb_id>/
├── coreset_CASF-2013/<pdb_id>/
└── coreset_CASF-2016/<pdb_id>/
```

Each complex directory is expected to contain `<pdb_id>_protein.pdb` and
`<pdb_id>_ligand.sdf`. See `docs/DATA_LAYOUT.md` for details.

## 4. Recreate the published split lists

The exact released lists are already stored under `processed_data/splits/`.
They can be regenerated from the local PDBbind indices and CASF directories:

```bash
python split.py
```

Expected main split sizes are:

| Workflow | Training complexes | Independent test complexes |
| --- | ---: | ---: |
| CASF-2013 workflow | 12,795 | 195 |
| CASF-2016 workflow | 18,752 | 285 |

## 5. Build graph objects

```bash
python generate_graphs.py
```

The script creates `processed_data/graphs/<pdb_id>.pt`. Generated graph objects
are intentionally excluded from version control because they can be recreated
from the licensed source structures.

## 6. Evaluate the released five-fold checkpoints

This is the fastest way to verify that the released model files and evaluation
pipeline work with a locally prepared graph directory.

CASF-2013:

```bash
python test.py
```

CASF-2016:

```bash
python test_gen.py
```

Equivalent wrapper:

```bash
python reproduce.py evaluate --benchmark all
```

The evaluation scripts load the five checkpoints, average their predictions for
each complex, calculate Pearson Rp, RMSE, and MAE, and write per-complex
predictions under `results/`.

## 7. Retrain the two main workflows

CASF-2013 workflow:

```bash
python train.py
```

CASF-2016 workflow:

```bash
python train_gen.py
```

Or:

```bash
python reproduce.py train --benchmark all
```

Both workflows use five-fold KFold splitting with `shuffle=True` and
`random_state=42` for the fold assignment. Neural-network initialization,
mini-batch ordering, and GPU kernels are not forced into a fully deterministic
execution mode; therefore, independent retraining runs can exhibit normal
run-to-run numerical variation.

The complete model and optimization settings are summarized in
`configs/experiment_manifest.yaml` and `docs/EXPERIMENT_MATRIX.md`. The values
used at runtime are defined directly in the released Python scripts.

## 8. Filtering experiments

Three data-screening branches are included:

- structure filtering;
- affinity-label filtering;
- joint structure + label filtering (clean pipeline).

The corresponding split files and released prediction outputs are under
`processed_data/*_pipeline/` and `outputs/`. See `docs/EXPERIMENT_MATRIX.md` for
the exact script mapping.

## 9. Architecture and feature ablations

Architecture ablations:

```bash
python train_ablation.py
python test_ablation.py
```

Feature masking using the released main checkpoints:

```bash
python test_feature_ablation.py
```

## 10. Similarity-controlled experiment

The released similarity workflow uses TM-score to control the fraction of
training proteins structurally similar to the CASF-2016 test proteins.

```bash
python extract_pdb.py
python batch_tm_align.py --usalign /path/to/USalign
python sample_data.py
python train_similarity.py
python plot_similarity_results.py
```

US-align is a third-party executable and is not redistributed. The six released
2,600-complex training lists and 30 pretrained checkpoints are included.

## 11. Multi-target retrospective candidate prioritization

The revised study includes a retrospective multi-target analysis based on the
CASF-2016 prediction table. The analysis script is:

```text
analysis/multitarget_candidate_prioritization.py
```

It requires the CASF-2016 prediction file, the PDBbind v2020.R1 affinity index,
CASF-2016 structures, and target annotations generated by the included target
annotation pipeline (`01_*.py` to `04_*.py`). With the expected local data
layout, run:

```bash
python analysis/multitarget_candidate_prioritization.py
```

The released analysis settings are:

- minimum 4 complexes per target;
- minimum experimental affinity range of 1.5 pK units;
- homogeneous Kd or Ki measurements within a target group;
- follow-up budget of Top-2 candidates per target;
- 5,000 target-level bootstrap iterations;
- 10,000 within-target random-ranking iterations;
- random seed 42 for the statistical resampling/simulation analysis.

Curated outputs are stored in `results/multitarget_candidate_prioritization/`.
The released analysis contains 22 eligible target groups and 108 complexes. Its
macro Top-2 retention rate is 0.682, exact Top-2 recovery rate is 0.364, and
macro pairwise ranking accuracy is 0.779. PDE10A (UniProt Q9Y233) is selected by
the predefined deterministic representative-target rule.

This analysis is retrospective. It is not prospective screening, temporal
external validation, or wet-laboratory confirmation.

## 12. Runtime benchmark

```bash
python benchmark_gamt_gine.py inference --folds 5 --batch-size 32 --device cuda
python benchmark_gamt_gine.py preprocess --workers 8 --repeats 3
```

Released outputs are under `results/runtime_benchmark/`. The hardware and
software environment are documented in `docs/ENVIRONMENT.md`.

## 13. Configuration and provenance

Use the following files when auditing an experiment:

- `configs/experiment_manifest.yaml`: machine-readable experiment settings;
- `docs/EXPERIMENT_MATRIX.md`: script/input/output map;
- `docs/ENVIRONMENT.md`: software and hardware environment;
- `processed_data/splits/`: exact released split identifiers;
- `CHECKSUMS.sha256`: SHA-256 checksums for release files;
- `release_inventory.json`: release file inventory;
- `verify_release.py`: automated integrity checks.
