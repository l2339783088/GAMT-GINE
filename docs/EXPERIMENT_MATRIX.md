# Experiment and script matrix

This document maps the principal manuscript analyses to their released scripts,
inputs, and outputs. All paths are relative to the repository root.

## Main prediction workflows

| Analysis | Preparation | Training | Evaluation | Released checkpoints | Primary output |
| --- | --- | --- | --- | --- | --- |
| CASF-2013 | `split.py`, `generate_graphs.py` | `train.py` | `test.py` | `weights/` | `results/CASF2013_predictions.csv` |
| CASF-2016 | `split.py`, `generate_graphs.py` | `train_gen.py` | `test_gen.py` | `weights_gen/` | `results/CASF2016_gen_predictions.csv` |

## Data-filtering analyses

| Analysis | Preparation / graph build | Training | Evaluation | Released split/output location |
| --- | --- | --- | --- | --- |
| Structure filtering | `prepare_Structure_filtering.py` | `train_Structure_filtering.py`, `train_Structure_filtering_gen.py` | `test_Structure_filtering.py`, `test_Structure_filtering_gen.py` | `processed_data/structure_filtering_pipeline/`, `outputs/filtering_comparison/structure_filtering/` |
| Label filtering | `prepare_Label_filtering.py` | `train_Label_filtering.py`, `train_Label_filtering_gen.py` | `test_Label_filtering.py`, `test_Label_filtering_gen.py` | `processed_data/label_filtering_pipeline/`, `outputs/filtering_comparison/label_filtering/` |
| Joint filtering | `clean_and_split.py`, `generate_graphs_clean.py` | `train_clean.py`, `train_gen_clean.py` | `test_clean.py`, `test_gen_clean.py` | `processed_data/clean_pipeline/`, `outputs/clean_pipeline/` |

## Model-component analyses

| Analysis | Scripts | Notes |
| --- | --- | --- |
| Architecture ablation | `model_ablation.py`, `train_ablation.py`, `test_ablation.py`, `plot_ablation.py` | Compares model variants under the same overall workflow. |
| Feature masking | `test_feature_ablation.py` | Masks atom-type node features or RBF distance edge features using the main checkpoints. |

## Training/test similarity analysis

| Step | Script / data |
| --- | --- |
| Extract structures | `extract_pdb.py` |
| Structural comparison | `batch_tm_align.py --usalign <path>` |
| Construct 0–50% controlled subsets | `sample_data.py` |
| Train five models for each subset | `train_similarity.py` |
| Plot main similarity results | `plot_similarity_results.py` |
| Target annotation | `01_extract_target_chains.py` → `02_fetch_rcsb_annotations.py` → `03_fetch_uniprot_classify_and_analyze.py` → `04_reclassify_target_annotations_strict.py` |
| Composition diagnostics | `05_analyze_similarity_subset_composition.py` |
| Prediction-error diagnostics | `06_analyze_similarity_prediction_errors.py` |
| Released subset lists | `processed_data/splits/similarity_experiments/` |
| Released checkpoints | `saved_models/similarity_5fold/` |
| Released diagnostics | `results/similarity_diagnostics/` |

## Multi-target retrospective candidate prioritization

| Item | Path / setting |
| --- | --- |
| Analysis script | `analysis/multitarget_candidate_prioritization.py` |
| Prediction input | `results/CASF2016_gen_predictions.csv` |
| Target annotation source | Outputs of `01_*.py`–`04_*.py` |
| Affinity annotation source | `dataset/index/v2020.R1/INDEX_general_PL.2020R1.lst` |
| CASF structures | `dataset/coreset_CASF-2016/` |
| Minimum group size | 4 |
| Minimum pK range | 1.5 |
| Main measurement restriction | homogeneous Kd or homogeneous Ki within each target |
| Follow-up budget | Top-2 |
| Bootstrap | 5,000 target-level iterations |
| Random baseline | 10,000 within-target permutations |
| Statistical seed | 42 |
| Released outputs | `results/multitarget_candidate_prioritization/` |

## Runtime benchmark

| Analysis | Command |
| --- | --- |
| Five-model inference | `python benchmark_gamt_gine.py inference --folds 5 --batch-size 32 --device cuda` |
| Structure preprocessing | `python benchmark_gamt_gine.py preprocess --workers 8 --repeats 3` |

## Main hyperparameters

| Setting | Value |
| --- | --- |
| Node feature dimension | 17 |
| Hidden dimension | 128 |
| GINE layers | 4 |
| RBF kernels | 32 |
| Distance cutoff | 5.0 Å |
| Activation | GELU |
| Batch normalization | not used |
| Dropout | 0.2 |
| Optimizer | AdamW |
| Initial learning rate | 1e-4 |
| Weight decay | 1e-2 |
| Loss | Smooth L1 |
| Auxiliary-task weight | 0.5 |
| Maximum epochs | 100 |
| Batch size | 16 |
| Scheduler | ReduceLROnPlateau |
| Scheduler patience | 10 epochs |
| Scheduler factor | 0.5 |
| Cross-validation | 5 folds |
| Fold split seed | 42 |
| Checkpoint criterion | highest validation Pearson Rp |
| Final prediction | mean of five fold-model predictions |

The same settings are also recorded in machine-readable form in
`configs/experiment_manifest.yaml`.
