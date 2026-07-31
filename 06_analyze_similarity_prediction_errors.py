#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
06_analyze_similarity_prediction_errors.py

使用已经训练完成的相似度实验权重，对CASF-2016逐复合物重新预测，
定位Figure 6中20%相似度点的局部性能下降来自哪些测试靶点或蛋白家族。

本脚本不重新训练模型。

自动寻找历史路径：
图数据：
- processed_data/graphs/
- processed_data/graphs_raw/

测试列表：
- processed_data/splits/test_generalization_2016.txt
- processed_data/splits_raw/test_generalization_2016.txt

权重：
- saved_models/similarity_5fold/
- weights/similarity/

输出：
results/similarity_diagnostics/
├── 06_fold_metrics.csv
├── 06_ensemble_metrics.csv
├── 06_bootstrap_metric_differences.csv
├── 06_per_complex_predictions.csv
├── 06_test_target_class_error_differences.csv
├── 06_test_specific_family_error_differences.csv
├── 06_top_20pct_error_increases.csv
└── 06_similarity_prediction_error_summary.txt

运行：
python .\06_analyze_similarity_prediction_errors.py

正式bootstrap：
python .\06_analyze_similarity_prediction_errors.py --bootstrap 5000
"""

from __future__ import annotations

import argparse
import math
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, wilcoxon
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
)
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from model import GeometryAwareGNN


PROJECT_ROOT = Path(__file__).resolve().parent

RATIOS = [0, 10, 20, 30, 40, 50]
FOLDS = [1, 2, 3, 4, 5]

GRAPH_DIR_CANDIDATES = [
    PROJECT_ROOT
    / "processed_data"
    / "graphs",
    PROJECT_ROOT
    / "processed_data"
    / "graphs_raw",
]

TEST_LIST_CANDIDATES = [
    PROJECT_ROOT
    / "processed_data"
    / "splits"
    / "test_generalization_2016.txt",
    PROJECT_ROOT
    / "processed_data"
    / "splits_raw"
    / "test_generalization_2016.txt",
]

WEIGHT_DIR_CANDIDATES = [
    PROJECT_ROOT
    / "saved_models"
    / "similarity_5fold",
    PROJECT_ROOT
    / "weights"
    / "similarity",
]

ANNOTATION_FILE = (
    PROJECT_ROOT
    / "processed_data"
    / "target_class_analysis"
    / "04_combined_target_annotations_strict.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "similarity_diagnostics"
)

SUMMARY_FILE = (
    OUTPUT_DIR
    / "06_similarity_prediction_error_summary.txt"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze per-complex errors of the "
            "TM-score similarity experiment."
        )
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=5000,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20260727,
    )
    parser.add_argument(
        "--minimum-group-size",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
    )
    return parser.parse_args()


def normalize_text(value: object) -> str:
    if value is None:
        return ""

    if isinstance(value, float) and math.isnan(value):
        return ""

    return str(value).strip()


def read_id_list(path: Path) -> List[str]:
    return [
        line.strip().lower()
        for line in path.read_text(
            encoding="utf-8",
            errors="ignore",
        ).splitlines()
        if line.strip()
    ]


def choose_test_and_graph_paths() -> Tuple[
    Path,
    Path,
    List[str],
]:
    existing_tests = [
        path
        for path in TEST_LIST_CANDIDATES
        if path.exists()
    ]
    existing_graphs = [
        path
        for path in GRAPH_DIR_CANDIDATES
        if path.exists()
    ]

    if not existing_tests:
        raise FileNotFoundError(
            "No CASF-2016 test list was found."
        )

    if not existing_graphs:
        raise FileNotFoundError(
            "No graph directory was found."
        )

    candidates = []

    for test_path in existing_tests:
        ids = read_id_list(test_path)

        for graph_dir in existing_graphs:
            available = sum(
                (
                    graph_dir
                    / f"{pdb_id}.pt"
                ).exists()
                for pdb_id in ids
            )
            candidates.append(
                (
                    available,
                    len(ids),
                    test_path,
                    graph_dir,
                    ids,
                )
            )

    candidates.sort(
        key=lambda item: (
            item[0],
            item[1],
        ),
        reverse=True,
    )

    (
        available,
        total,
        test_path,
        graph_dir,
        ids,
    ) = candidates[0]

    if available == 0:
        raise RuntimeError(
            "None of the test IDs has a graph file."
        )

    print(
        f"Selected test/graph pair with "
        f"{available}/{total} available graphs."
    )

    return (
        test_path,
        graph_dir,
        ids,
    )


def count_weight_files(
    directory: Path,
) -> int:
    count = 0

    for ratio in RATIOS:
        for fold in FOLDS:
            path = (
                directory
                / (
                    f"best_model_sim_{ratio}"
                    f"pct_fold_{fold}.pth"
                )
            )

            if path.exists():
                count += 1

    return count


def choose_weight_dir() -> Path:
    candidates = [
        directory
        for directory
        in WEIGHT_DIR_CANDIDATES
        if directory.exists()
    ]

    if not candidates:
        raise FileNotFoundError(
            "No similarity weight directory was found."
        )

    candidates.sort(
        key=count_weight_files,
        reverse=True,
    )
    selected = candidates[0]
    count = count_weight_files(selected)

    if count == 0:
        raise RuntimeError(
            f"No expected weight files in {selected}"
        )

    print(
        f"Selected weight directory: "
        f"{selected} ({count}/30 files)"
    )

    return selected


class GraphDataset(
    torch.utils.data.Dataset
):
    def __init__(
        self,
        graph_dir: Path,
        ids: Sequence[str],
    ) -> None:
        self.graph_dir = graph_dir
        self.ids = [
            pdb_id
            for pdb_id in ids
            if (
                graph_dir
                / f"{pdb_id}.pt"
            ).exists()
        ]

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int):
        pdb_id = self.ids[index]
        return torch.load(
            self.graph_dir
            / f"{pdb_id}.pt",
            weights_only=False,
        )


def load_state_dict(
    path: Path,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    payload = torch.load(
        path,
        map_location=device,
        weights_only=False,
    )

    if isinstance(payload, dict):
        for key in [
            "model_state_dict",
            "state_dict",
            "model",
        ]:
            value = payload.get(key)

            if isinstance(value, dict):
                return value

    if not isinstance(payload, dict):
        raise RuntimeError(
            f"Unsupported checkpoint format: {path}"
        )

    return payload


def predict_one_model(
    weight_path: Path,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    model = GeometryAwareGNN().to(device)
    state_dict = load_state_dict(
        weight_path,
        device,
    )
    model.load_state_dict(state_dict)
    model.eval()

    predictions = []
    labels = []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)

            with torch.amp.autocast(
                device_type=device.type,
                enabled=(
                    use_amp
                    and device.type == "cuda"
                ),
            ):
                main_prediction, _ = model(
                    batch
                )

            main_prediction = (
                main_prediction
                .reshape(-1)
            )
            true_values = (
                batch.y[:, 0]
                .reshape(-1)
            )
            mask = true_values > 0

            predictions.extend(
                main_prediction[
                    mask
                ]
                .detach()
                .cpu()
                .float()
                .numpy()
                .tolist()
            )
            labels.extend(
                true_values[
                    mask
                ]
                .detach()
                .cpu()
                .float()
                .numpy()
                .tolist()
            )

    return (
        np.asarray(
            predictions,
            dtype=float,
        ),
        np.asarray(
            labels,
            dtype=float,
        ),
    )


def calculate_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
) -> Dict[str, float]:
    if len(labels) < 2:
        return {
            "Rp": np.nan,
            "RMSE": np.nan,
            "MAE": np.nan,
        }

    rp = pearsonr(
        labels,
        predictions,
    )[0]
    rmse = math.sqrt(
        mean_squared_error(
            labels,
            predictions,
        )
    )
    mae = mean_absolute_error(
        labels,
        predictions,
    )

    return {
        "Rp": float(rp),
        "RMSE": float(rmse),
        "MAE": float(mae),
    }


def clean_family_label(row: pd.Series) -> str:
    text = normalize_text(
        row.get("UniProt_Protein_Family")
    )
    candidates = []

    for token in text.split("|"):
        token = token.strip()
        lower = token.lower()

        if (
            token
            and (
                "family" in lower
                or "superfamily" in lower
            )
            and not lower.startswith(
                "eco:"
            )
            and lower
            not in {
                "similarity",
                "prosite-prorule",
            }
        ):
            candidates.append(token)

    if candidates:
        candidates.sort(
            key=lambda value: (
                0
                if "belongs to"
                in value.lower()
                else 1,
                len(value),
            )
        )
        return candidates[0]

    protein_name = normalize_text(
        row.get("Selected_Protein_Name")
    )

    if protein_name:
        return (
            "Protein-name group: "
            + protein_name
        )

    return "Unclassified family"


def load_annotations() -> pd.DataFrame:
    if not ANNOTATION_FILE.exists():
        raise FileNotFoundError(
            f"Annotation file not found: {ANNOTATION_FILE}"
        )

    annotation = pd.read_csv(
        ANNOTATION_FILE,
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
    )

    annotation["PDB_ID"] = (
        annotation["PDB_ID"]
        .str.strip()
        .str.lower()
    )
    annotation["Specific_Family"] = (
        annotation.apply(
            clean_family_label,
            axis=1,
        )
    )

    keep = [
        "PDB_ID",
        "Strict_Target_Class",
        "Specific_Family",
        "Selected_UniProt_ID",
        "Selected_Protein_Name",
        "Structure_Filter_Group",
        "Resolution_Raw",
        "PDB_Construct_Length",
        "Strict_Classification_Confidence",
        "Strict_Manual_Review",
    ]

    missing = (
        set(keep)
        - set(annotation.columns)
    )

    if missing:
        raise RuntimeError(
            "Annotation file is missing: "
            + ", ".join(sorted(missing))
        )

    return annotation[keep]


def bootstrap_analysis(
    labels: np.ndarray,
    ensemble_predictions: Dict[
        int,
        np.ndarray,
    ],
    bootstrap_count: int,
    seed: int,
) -> Tuple[
    pd.DataFrame,
    pd.DataFrame,
]:
    rng = np.random.default_rng(seed)
    sample_n = len(labels)

    ratios = sorted(
        ensemble_predictions
    )

    metric_values = {
        ratio: {
            "Rp": np.empty(
                bootstrap_count,
                dtype=float,
            ),
            "RMSE": np.empty(
                bootstrap_count,
                dtype=float,
            ),
            "MAE": np.empty(
                bootstrap_count,
                dtype=float,
            ),
        }
        for ratio in ratios
    }

    difference_values = {
        "Rp": np.empty(
            bootstrap_count,
            dtype=float,
        ),
        "RMSE": np.empty(
            bootstrap_count,
            dtype=float,
        ),
        "MAE": np.empty(
            bootstrap_count,
            dtype=float,
        ),
    }

    for iteration in tqdm(
        range(bootstrap_count),
        desc="Bootstrap",
    ):
        indices = rng.integers(
            0,
            sample_n,
            size=sample_n,
        )
        sampled_labels = labels[
            indices
        ]

        current = {}

        for ratio in ratios:
            sampled_predictions = (
                ensemble_predictions[
                    ratio
                ][indices]
            )
            metrics = calculate_metrics(
                sampled_labels,
                sampled_predictions,
            )
            current[ratio] = metrics

            for metric_name in [
                "Rp",
                "RMSE",
                "MAE",
            ]:
                metric_values[
                    ratio
                ][metric_name][
                    iteration
                ] = metrics[
                    metric_name
                ]

        if all(
            ratio in current
            for ratio in [10, 20, 30]
        ):
            for metric_name in [
                "Rp",
                "RMSE",
                "MAE",
            ]:
                difference_values[
                    metric_name
                ][iteration] = (
                    current[20][
                        metric_name
                    ]
                    - 0.5
                    * (
                        current[10][
                            metric_name
                        ]
                        + current[30][
                            metric_name
                        ]
                    )
                )
        else:
            for metric_name in [
                "Rp",
                "RMSE",
                "MAE",
            ]:
                difference_values[
                    metric_name
                ][iteration] = np.nan

    metric_rows = []

    for ratio in ratios:
        for metric_name in [
            "Rp",
            "RMSE",
            "MAE",
        ]:
            values = metric_values[
                ratio
            ][metric_name]
            metric_rows.append(
                {
                    "Ratio_Percent": ratio,
                    "Metric": metric_name,
                    "Bootstrap_Mean": (
                        float(
                            np.nanmean(values)
                        )
                    ),
                    "CI_2.5_Percent": (
                        float(
                            np.nanquantile(
                                values,
                                0.025,
                            )
                        )
                    ),
                    "CI_97.5_Percent": (
                        float(
                            np.nanquantile(
                                values,
                                0.975,
                            )
                        )
                    ),
                }
            )

    difference_rows = []

    for metric_name, values in (
        difference_values.items()
    ):
        finite = values[
            np.isfinite(values)
        ]

        if len(finite) == 0:
            probability = np.nan
        else:
            lower_tail = (
                np.sum(finite <= 0)
                + 1
            ) / (len(finite) + 1)
            upper_tail = (
                np.sum(finite >= 0)
                + 1
            ) / (len(finite) + 1)
            probability = min(
                1.0,
                2.0
                * min(
                    lower_tail,
                    upper_tail,
                ),
            )

        difference_rows.append(
            {
                "Comparison": (
                    "20% minus mean(10%,30%)"
                ),
                "Metric": metric_name,
                "Bootstrap_Mean_Difference": (
                    float(
                        np.nanmean(finite)
                    )
                    if len(finite)
                    else np.nan
                ),
                "CI_2.5_Percent": (
                    float(
                        np.nanquantile(
                            finite,
                            0.025,
                        )
                    )
                    if len(finite)
                    else np.nan
                ),
                "CI_97.5_Percent": (
                    float(
                        np.nanquantile(
                            finite,
                            0.975,
                        )
                    )
                    if len(finite)
                    else np.nan
                ),
                "Two_Sided_Bootstrap_P": (
                    probability
                ),
                "Bootstrap_N": (
                    len(finite)
                ),
            }
        )

    return (
        pd.DataFrame(metric_rows),
        pd.DataFrame(difference_rows),
    )


def summarize_groups(
    per_complex: pd.DataFrame,
    group_column: str,
    minimum_group_size: int,
) -> pd.DataFrame:
    rows = []

    for group_name, group in (
        per_complex.groupby(
            group_column,
            dropna=False,
        )
    ):
        if len(group) < minimum_group_size:
            continue

        rows.append(
            {
                group_column: group_name,
                "N": len(group),
                "MAE_10pct": float(
                    group[
                        "AbsError_10pct"
                    ].mean()
                ),
                "MAE_20pct": float(
                    group[
                        "AbsError_20pct"
                    ].mean()
                ),
                "MAE_30pct": float(
                    group[
                        "AbsError_30pct"
                    ].mean()
                ),
                "Mean_Error_Increase_20_vs_Neighbors": (
                    float(
                        group[
                            "ErrorIncrease_20_vs_Neighbors"
                        ].mean()
                    )
                ),
                "Median_Error_Increase_20_vs_Neighbors": (
                    float(
                        group[
                            "ErrorIncrease_20_vs_Neighbors"
                        ].median()
                    )
                ),
                "Positive_Increase_N": int(
                    (
                        group[
                            "ErrorIncrease_20_vs_Neighbors"
                        ]
                        > 0
                    ).sum()
                ),
                "Positive_Increase_Percent": (
                    100.0
                    * float(
                        (
                            group[
                                "ErrorIncrease_20_vs_Neighbors"
                            ]
                            > 0
                        ).mean()
                    )
                ),
            }
        )

    result = pd.DataFrame(rows)

    if not result.empty:
        result = result.sort_values(
            "Mean_Error_Increase_20_vs_Neighbors",
            ascending=False,
        )

    return result


def write_dataframe(
    dataframe: pd.DataFrame,
    path: Path,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    dataframe.to_csv(
        path,
        index=False,
        encoding="utf-8-sig",
    )


def main() -> None:
    args = parse_args()

    if args.batch_size < 1:
        raise ValueError(
            "--batch-size must be at least 1."
        )

    if args.bootstrap < 200:
        raise ValueError(
            "--bootstrap must be at least 200."
        )

    start_time = time.time()
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        test_list,
        graph_dir,
        test_ids,
    ) = choose_test_and_graph_paths()
    weight_dir = choose_weight_dir()

    dataset = GraphDataset(
        graph_dir,
        test_ids,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )
    use_amp = not args.no_amp

    print("=" * 78)
    print(
        "Similarity prediction-error analysis"
    )
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Test list: {test_list}")
    print(f"Graph directory: {graph_dir}")
    print(f"Weight directory: {weight_dir}")
    print(f"Valid test graphs: {len(dataset)}")
    print(f"Device: {device}")
    print(
        f"AMP enabled: "
        f"{use_amp and device.type == 'cuda'}"
    )
    print("=" * 78)

    fold_rows = []
    predictions_by_ratio = {}
    true_labels: Optional[
        np.ndarray
    ] = None

    for ratio in RATIOS:
        fold_predictions = []

        for fold in FOLDS:
            weight_path = (
                weight_dir
                / (
                    f"best_model_sim_{ratio}"
                    f"pct_fold_{fold}.pth"
                )
            )

            if not weight_path.exists():
                raise FileNotFoundError(
                    f"Missing weight: {weight_path}"
                )

            print(
                f"Evaluating {ratio}% "
                f"fold {fold}/5"
            )

            predictions, labels = (
                predict_one_model(
                    weight_path,
                    loader,
                    device,
                    use_amp,
                )
            )

            if true_labels is None:
                true_labels = labels
            elif not np.allclose(
                true_labels,
                labels,
                atol=1e-6,
                rtol=0,
            ):
                raise RuntimeError(
                    "Test labels changed between "
                    "model evaluations."
                )

            fold_predictions.append(
                predictions
            )
            metrics = calculate_metrics(
                labels,
                predictions,
            )

            fold_rows.append(
                {
                    "Ratio_Percent": ratio,
                    "Fold": fold,
                    "N": len(labels),
                    **metrics,
                    "Weight_File": str(
                        weight_path
                    ),
                }
            )

        predictions_by_ratio[
            ratio
        ] = np.vstack(
            fold_predictions
        )

    if true_labels is None:
        raise RuntimeError(
            "No predictions were generated."
        )

    ensemble_predictions = {
        ratio: values.mean(axis=0)
        for ratio, values
        in predictions_by_ratio.items()
    }

    ensemble_rows = []

    for ratio in RATIOS:
        metrics = calculate_metrics(
            true_labels,
            ensemble_predictions[
                ratio
            ],
        )
        ensemble_rows.append(
            {
                "Ratio_Percent": ratio,
                "N": len(true_labels),
                **metrics,
                "Ensemble_Folds": 5,
            }
        )

    fold_metrics = pd.DataFrame(
        fold_rows
    )
    ensemble_metrics = pd.DataFrame(
        ensemble_rows
    )

    valid_ids = dataset.ids

    if len(valid_ids) != len(
        true_labels
    ):
        raise RuntimeError(
            "The number of valid test IDs does not "
            "match the number of predicted labels. "
            "This usually means some test graph has "
            "an invalid primary label."
        )

    per_complex = pd.DataFrame(
        {
            "PDB_ID": valid_ids,
            "Experimental_pK": (
                true_labels
            ),
        }
    )

    for ratio in RATIOS:
        prediction = (
            ensemble_predictions[
                ratio
            ]
        )
        per_complex[
            f"Pred_{ratio}pct"
        ] = prediction
        per_complex[
            f"AbsError_{ratio}pct"
        ] = np.abs(
            prediction - true_labels
        )

    per_complex[
        "ErrorIncrease_20_vs_Neighbors"
    ] = (
        per_complex[
            "AbsError_20pct"
        ]
        - 0.5
        * (
            per_complex[
                "AbsError_10pct"
            ]
            + per_complex[
                "AbsError_30pct"
            ]
        )
    )

    annotation = load_annotations()
    per_complex = per_complex.merge(
        annotation,
        on="PDB_ID",
        how="left",
        validate="one_to_one",
    )

    class_summary = summarize_groups(
        per_complex,
        "Strict_Target_Class",
        args.minimum_group_size,
    )
    family_summary = summarize_groups(
        per_complex,
        "Specific_Family",
        args.minimum_group_size,
    )

    top_error = per_complex.sort_values(
        "ErrorIncrease_20_vs_Neighbors",
        ascending=False,
    ).head(50)

    (
        bootstrap_metrics,
        bootstrap_differences,
    ) = bootstrap_analysis(
        labels=true_labels,
        ensemble_predictions=(
            ensemble_predictions
        ),
        bootstrap_count=args.bootstrap,
        seed=args.seed,
    )

    neighbor_errors = 0.5 * (
        per_complex[
            "AbsError_10pct"
        ].to_numpy()
        + per_complex[
            "AbsError_30pct"
        ].to_numpy()
    )
    twenty_errors = per_complex[
        "AbsError_20pct"
    ].to_numpy()

    try:
        wilcoxon_result = wilcoxon(
            twenty_errors,
            neighbor_errors,
            alternative="two-sided",
            zero_method="wilcox",
        )
        wilcoxon_statistic = float(
            wilcoxon_result.statistic
        )
        wilcoxon_p = float(
            wilcoxon_result.pvalue
        )
    except ValueError:
        wilcoxon_statistic = np.nan
        wilcoxon_p = np.nan

    write_dataframe(
        fold_metrics,
        OUTPUT_DIR
        / "06_fold_metrics.csv",
    )
    write_dataframe(
        ensemble_metrics,
        OUTPUT_DIR
        / "06_ensemble_metrics.csv",
    )
    write_dataframe(
        bootstrap_metrics,
        OUTPUT_DIR
        / "06_bootstrap_metric_intervals.csv",
    )
    write_dataframe(
        bootstrap_differences,
        OUTPUT_DIR
        / "06_bootstrap_metric_differences.csv",
    )
    write_dataframe(
        per_complex,
        OUTPUT_DIR
        / "06_per_complex_predictions.csv",
    )
    write_dataframe(
        class_summary,
        OUTPUT_DIR
        / "06_test_target_class_error_differences.csv",
    )
    write_dataframe(
        family_summary,
        OUTPUT_DIR
        / "06_test_specific_family_error_differences.csv",
    )
    write_dataframe(
        top_error,
        OUTPUT_DIR
        / "06_top_20pct_error_increases.csv",
    )

    metric_lookup = (
        ensemble_metrics
        .set_index(
            "Ratio_Percent"
        )
        .to_dict(
            orient="index"
        )
    )

    elapsed = time.time() - start_time

    summary_lines = [
        "=" * 78,
        "Similarity prediction-error summary",
        "=" * 78,
        f"Project root: {PROJECT_ROOT}",
        f"Test list: {test_list}",
        f"Graph directory: {graph_dir}",
        f"Weight directory: {weight_dir}",
        f"Valid test complexes: {len(per_complex)}",
        "",
        "Five-model ensemble metrics:",
    ]

    for ratio in RATIOS:
        row = metric_lookup[ratio]
        summary_lines.append(
            "  "
            f"{ratio}%: "
            f"Rp={row['Rp']:.6f}, "
            f"RMSE={row['RMSE']:.6f}, "
            f"MAE={row['MAE']:.6f}"
        )

    summary_lines.extend(
        [
            "",
            (
                "Paired per-complex absolute-error test:"
            ),
            (
                "  Comparison: 20% absolute error "
                "vs mean of 10% and 30%"
            ),
            (
                "  Mean error increase: "
                f"{per_complex['ErrorIncrease_20_vs_Neighbors'].mean():.6f}"
            ),
            (
                "  Median error increase: "
                f"{per_complex['ErrorIncrease_20_vs_Neighbors'].median():.6f}"
            ),
            (
                "  Wilcoxon statistic: "
                f"{wilcoxon_statistic:.6g}"
            ),
            (
                "  Wilcoxon P: "
                f"{wilcoxon_p:.6g}"
            ),
            "",
            (
                "Bootstrap metric-difference results are in:"
            ),
            (
                "  06_bootstrap_metric_differences.csv"
            ),
            (
                "Target-class and specific-family drivers are in:"
            ),
            (
                "  06_test_target_class_error_differences.csv"
            ),
            (
                "  06_test_specific_family_error_differences.csv"
            ),
            (
                "Individual high-error complexes are in:"
            ),
            (
                "  06_top_20pct_error_increases.csv"
            ),
            "",
            (
                "Elapsed time: "
                f"{elapsed / 60.0:.2f} minutes"
            ),
            f"Output directory: {OUTPUT_DIR}",
            "=" * 78,
        ]
    )

    summary_text = "\n".join(
        summary_lines
    ) + "\n"

    SUMMARY_FILE.write_text(
        summary_text,
        encoding="utf-8",
    )

    print()
    print(summary_text)


if __name__ == "__main__":
    main()
