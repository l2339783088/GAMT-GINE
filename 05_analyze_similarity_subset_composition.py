#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
05_analyze_similarity_subset_composition.py

用于回应审稿人关于 Figure 6 中 20% 相似度点局部波动的意见。

本脚本不训练模型。它基于已经生成的六个训练列表，分析：
1. 六个训练子集是否均为2600条且无重复；
2. 不同比例列表之间是否嵌套，以及两两重叠程度；
3. 各子集的严格靶点类别、UniProt/蛋白家族、结构质量代理指标、
   TM-score、标签类型和pK分布；
4. 20%子集是否被某些靶点类别、蛋白家族或坐标质量代理指标主导；
5. 在保持“相似/不相似样本数量”完全相同的条件下，通过置换重抽样
   判断实际20%子集是否偏离随机抽样期望。

默认会自动寻找以下两套历史路径：
A. processed_data/splits/similarity_experiments/
B. processed_data/splits_similarity/

必须存在：
- train_sim_0pct.txt ... train_sim_50pct.txt
- tm_score_results.csv
- processed_data/target_class_analysis/04_combined_target_annotations_strict.csv
- dataset/index/v2020.R1/INDEX_general_PL.2020R1.lst

运行：
python .\05_analyze_similarity_subset_composition.py

更快测试：
python .\05_analyze_similarity_subset_composition.py --permutations 500

正式分析：
python .\05_analyze_similarity_subset_composition.py --permutations 5000
"""

from __future__ import annotations

import argparse
import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent

RATIOS = [0, 10, 20, 30, 40, 50]
EXPECTED_TOTAL = 2600

SPLIT_DIR_CANDIDATES = [
    PROJECT_ROOT
    / "processed_data"
    / "splits"
    / "similarity_experiments",
    PROJECT_ROOT
    / "processed_data"
    / "splits_similarity",
]

TM_FILE_CANDIDATES = [
    PROJECT_ROOT / "tm_score_results.csv",
    PROJECT_ROOT
    / "processed_data"
    / "splits"
    / "similarity_experiments"
    / "tm_score_results.csv",
    PROJECT_ROOT
    / "processed_data"
    / "splits_similarity"
    / "tm_score_results.csv",
]

ANNOTATION_FILE = (
    PROJECT_ROOT
    / "processed_data"
    / "target_class_analysis"
    / "04_combined_target_annotations_strict.csv"
)

INDEX_FILE = (
    PROJECT_ROOT
    / "dataset"
    / "index"
    / "v2020.R1"
    / "INDEX_general_PL.2020R1.lst"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "similarity_diagnostics"
)

SUMMARY_FILE = (
    OUTPUT_DIR
    / "05_similarity_subset_composition_summary.txt"
)

UNIT_TO_MOLAR = {
    "m": 1.0,
    "mm": 1e-3,
    "um": 1e-6,
    "μm": 1e-6,
    "µm": 1e-6,
    "nm": 1e-9,
    "pm": 1e-12,
    "fm": 1e-15,
}

AFFINITY_PATTERN = re.compile(
    r"\b(Kd|Ki|IC50)\s*"
    r"(<=|>=|=|<|>|~)\s*"
    r"([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)\s*"
    r"(fM|pM|nM|uM|μM|µM|mM|M)\b",
    flags=re.IGNORECASE,
)

CLASS_ORDER = [
    "GPCR",
    "Ion channel",
    "Other membrane protein",
    "Nuclear receptor",
    "Kinase",
    "Protease",
    "Other enzyme",
    "Other soluble protein",
    "Unclassified",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze the composition of the six "
            "TM-score-controlled training subsets."
        )
    )
    parser.add_argument(
        "--permutations",
        type=int,
        default=5000,
        help=(
            "Number of ratio-preserving random resamples "
            "used to evaluate the actual 20%% subset."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20260727,
    )
    parser.add_argument(
        "--top-families",
        type=int,
        default=25,
    )
    return parser.parse_args()


def normalize_text(value: object) -> str:
    if value is None:
        return ""

    if isinstance(value, float) and math.isnan(value):
        return ""

    return str(value).strip()


def find_split_dir() -> Path:
    valid = []

    for candidate in SPLIT_DIR_CANDIDATES:
        if all(
            (
                candidate
                / f"train_sim_{ratio}pct.txt"
            ).exists()
            for ratio in RATIOS
        ):
            valid.append(candidate)

    if not valid:
        searched = "\n".join(
            f"  {path}"
            for path in SPLIT_DIR_CANDIDATES
        )
        raise FileNotFoundError(
            "Could not locate all six similarity split files. "
            "Searched:\n"
            + searched
        )

    if len(valid) > 1:
        print(
            "Multiple valid split directories were found; "
            f"using the first one: {valid[0]}"
        )

    return valid[0]


def find_tm_file(split_dir: Path) -> Path:
    candidates = [
        split_dir / "tm_score_results.csv",
        *TM_FILE_CANDIDATES,
    ]

    seen = set()

    for candidate in candidates:
        resolved = candidate.resolve()

        if resolved in seen:
            continue

        seen.add(resolved)

        if candidate.exists():
            return candidate

    searched = "\n".join(
        f"  {path}"
        for path in candidates
    )
    raise FileNotFoundError(
        "tm_score_results.csv was not found. "
        "Searched:\n"
        + searched
    )


def read_id_list(path: Path) -> List[str]:
    ids = [
        line.strip().lower()
        for line in path.read_text(
            encoding="utf-8",
            errors="ignore",
        ).splitlines()
        if line.strip()
    ]

    return ids


def load_lists(
    split_dir: Path,
) -> Dict[int, List[str]]:
    lists = {}

    for ratio in RATIOS:
        path = (
            split_dir
            / f"train_sim_{ratio}pct.txt"
        )
        ids = read_id_list(path)
        lists[ratio] = ids

    return lists


def parse_index() -> pd.DataFrame:
    if not INDEX_FILE.exists():
        raise FileNotFoundError(
            f"Index file not found: {INDEX_FILE}"
        )

    rows = []

    with INDEX_FILE.open(
        "r",
        encoding="utf-8",
        errors="ignore",
    ) as handle:
        for line in handle:
            stripped = line.strip()

            if (
                not stripped
                or stripped.startswith("#")
            ):
                continue

            parts = stripped.split()

            if not parts:
                continue

            pdb_id = parts[0].lower()
            match = AFFINITY_PATTERN.search(
                stripped
            )

            affinity_type = ""
            relation = ""
            pk_value = np.nan
            affinity_raw = ""

            if match:
                affinity_type = (
                    match.group(1).upper()
                )
                relation = match.group(2)
                raw_value = float(
                    match.group(3)
                )
                unit = (
                    match.group(4).lower()
                )
                multiplier = UNIT_TO_MOLAR.get(
                    unit
                )

                if (
                    multiplier is not None
                    and raw_value > 0
                ):
                    molar = (
                        raw_value
                        * multiplier
                    )
                    pk_value = -math.log10(
                        molar
                    )

                affinity_raw = match.group(0)

            rows.append(
                {
                    "PDB_ID": pdb_id,
                    "Affinity_Type": (
                        affinity_type
                    ),
                    "Affinity_Relation": relation,
                    "pK": pk_value,
                    "Affinity_Raw": affinity_raw,
                }
            )

    dataframe = pd.DataFrame(rows)
    dataframe = dataframe.drop_duplicates(
        subset=["PDB_ID"],
        keep="first",
    )

    return dataframe


def clean_family_label(row: pd.Series) -> str:
    family_text = normalize_text(
        row.get("UniProt_Protein_Family")
    )

    candidates = []

    for token in family_text.split("|"):
        token = token.strip()

        if not token:
            continue

        lower = token.lower()

        if (
            "family" in lower
            or "superfamily" in lower
        ):
            if not (
                lower.startswith("eco:")
                or lower
                in {
                    "similarity",
                    "prosite-prorule",
                }
            ):
                candidates.append(token)

    if candidates:
        candidates.sort(
            key=lambda value: (
                0
                if "belongs to" in value.lower()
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


def load_master_table(
    tm_file: Path,
) -> pd.DataFrame:
    if not ANNOTATION_FILE.exists():
        raise FileNotFoundError(
            "Strict target annotation file not found: "
            f"{ANNOTATION_FILE}"
        )

    annotation = pd.read_csv(
        ANNOTATION_FILE,
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
    )

    required_annotation_columns = {
        "PDB_ID",
        "Structure_Filter_Group",
        "Resolution_Raw",
        "Selected_UniProt_ID",
        "Selected_Protein_Name",
        "UniProt_Protein_Family",
        "PDB_Construct_Length",
        "Strict_Target_Class",
    }

    missing = (
        required_annotation_columns
        - set(annotation.columns)
    )

    if missing:
        raise RuntimeError(
            "The strict annotation table is missing: "
            + ", ".join(sorted(missing))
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

    tm = pd.read_csv(
        tm_file,
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
    )

    required_tm_columns = {
        "PDB_ID",
        "Max_TM_Score",
        "Pool_Label",
    }

    missing_tm = (
        required_tm_columns
        - set(tm.columns)
    )

    if missing_tm:
        raise RuntimeError(
            "tm_score_results.csv is missing: "
            + ", ".join(sorted(missing_tm))
        )

    tm["PDB_ID"] = (
        tm["PDB_ID"]
        .str.strip()
        .str.lower()
    )
    tm["Max_TM_Score"] = pd.to_numeric(
        tm["Max_TM_Score"],
        errors="coerce",
    )
    tm["Pool_Label"] = (
        tm["Pool_Label"]
        .str.strip()
        .str.title()
    )

    index = parse_index()

    master = (
        tm.merge(
            annotation,
            on="PDB_ID",
            how="left",
            validate="one_to_one",
        )
        .merge(
            index,
            on="PDB_ID",
            how="left",
            validate="one_to_one",
        )
    )

    master["Resolution_Numeric"] = (
        pd.to_numeric(
            master["Resolution_Raw"],
            errors="coerce",
        )
    )
    master["PDB_Construct_Length_Numeric"] = (
        pd.to_numeric(
            master["PDB_Construct_Length"],
            errors="coerce",
        )
    )

    master["Is_NMR"] = (
        master["Structure_Filter_Group"]
        == "removed_nmr"
    )
    master["Is_Resolution_GT_3A"] = (
        master["Structure_Filter_Group"]
        == "removed_resolution_gt_3A"
    )
    master["Is_Low_Quality_Proxy"] = (
        master["Is_NMR"]
        | master["Is_Resolution_GT_3A"]
    )
    master["Is_TM_Boundary_050_055"] = (
        master["Max_TM_Score"]
        .between(
            0.50,
            0.55,
            inclusive="left",
        )
    )
    master["Is_Exact_Label"] = (
        master["Affinity_Relation"]
        == "="
    )

    return master


def validate_lists(
    lists: Dict[int, List[str]],
    master: pd.DataFrame,
) -> pd.DataFrame:
    master_ids = set(master["PDB_ID"])
    rows = []

    for ratio, ids in lists.items():
        unique_ids = set(ids)
        missing = sorted(
            unique_ids - master_ids
        )

        rows.append(
            {
                "Ratio_Percent": ratio,
                "Rows": len(ids),
                "Unique_IDs": len(unique_ids),
                "Duplicate_Rows": (
                    len(ids) - len(unique_ids)
                ),
                "Expected_Rows": (
                    EXPECTED_TOTAL
                ),
                "Matches_Expected_Rows": (
                    len(ids)
                    == EXPECTED_TOTAL
                ),
                "Missing_From_TM_Master": (
                    len(missing)
                ),
                "Missing_IDs": "|".join(
                    missing[:50]
                ),
            }
        )

    return pd.DataFrame(rows)


def subset_frame(
    master: pd.DataFrame,
    ids: Sequence[str],
) -> pd.DataFrame:
    order = {
        pdb_id: index
        for index, pdb_id in enumerate(ids)
    }

    subset = master[
        master["PDB_ID"].isin(order)
    ].copy()

    subset["_Order"] = (
        subset["PDB_ID"].map(order)
    )
    subset = subset.sort_values(
        "_Order"
    ).drop(columns=["_Order"])

    return subset


def quantile_or_nan(
    values: pd.Series,
    quantile: float,
) -> float:
    numeric = pd.to_numeric(
        values,
        errors="coerce",
    ).dropna()

    if numeric.empty:
        return float("nan")

    return float(
        numeric.quantile(quantile)
    )


def build_overview(
    lists: Dict[int, List[str]],
    master: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for ratio in RATIOS:
        subset = subset_frame(
            master,
            lists[ratio],
        )

        class_counts = Counter(
            subset["Strict_Target_Class"]
        )

        row = {
            "Ratio_Percent": ratio,
            "N": len(subset),
            "Similar_N": int(
                (
                    subset["Pool_Label"]
                    == "Similar"
                ).sum()
            ),
            "Dissimilar_N": int(
                (
                    subset["Pool_Label"]
                    == "Dissimilar"
                ).sum()
            ),
            "Mean_Max_TM_Score": float(
                subset[
                    "Max_TM_Score"
                ].mean()
            ),
            "Median_Max_TM_Score": float(
                subset[
                    "Max_TM_Score"
                ].median()
            ),
            "TM_050_055_N": int(
                subset[
                    "Is_TM_Boundary_050_055"
                ].sum()
            ),
            "NMR_N": int(
                subset["Is_NMR"].sum()
            ),
            "Resolution_GT_3A_N": int(
                subset[
                    "Is_Resolution_GT_3A"
                ].sum()
            ),
            "Low_Quality_Proxy_N": int(
                subset[
                    "Is_Low_Quality_Proxy"
                ].sum()
            ),
            "Low_Quality_Proxy_Percent": (
                100.0
                * float(
                    subset[
                        "Is_Low_Quality_Proxy"
                    ].mean()
                )
            ),
            "Resolution_Median": (
                quantile_or_nan(
                    subset[
                        "Resolution_Numeric"
                    ],
                    0.50,
                )
            ),
            "Resolution_Q1": (
                quantile_or_nan(
                    subset[
                        "Resolution_Numeric"
                    ],
                    0.25,
                )
            ),
            "Resolution_Q3": (
                quantile_or_nan(
                    subset[
                        "Resolution_Numeric"
                    ],
                    0.75,
                )
            ),
            "Exact_Label_N": int(
                subset[
                    "Is_Exact_Label"
                ].sum()
            ),
            "pK_Median": quantile_or_nan(
                subset["pK"],
                0.50,
            ),
            "pK_Q1": quantile_or_nan(
                subset["pK"],
                0.25,
            ),
            "pK_Q3": quantile_or_nan(
                subset["pK"],
                0.75,
            ),
            "Unique_UniProt_N": int(
                subset[
                    "Selected_UniProt_ID"
                ]
                .replace("", np.nan)
                .nunique()
            ),
            "PDB_Construct_Length_Median": (
                quantile_or_nan(
                    subset[
                        "PDB_Construct_Length_Numeric"
                    ],
                    0.50,
                )
            ),
        }

        for target_class in CLASS_ORDER:
            row[
                "Class_"
                + target_class.replace(
                    " ",
                    "_",
                )
                + "_N"
            ] = class_counts.get(
                target_class,
                0,
            )

        rows.append(row)

    return pd.DataFrame(rows)


def build_class_composition(
    lists: Dict[int, List[str]],
    master: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for ratio in RATIOS:
        subset = subset_frame(
            master,
            lists[ratio],
        )
        total = len(subset)

        for target_class in CLASS_ORDER:
            count = int(
                (
                    subset[
                        "Strict_Target_Class"
                    ]
                    == target_class
                ).sum()
            )

            rows.append(
                {
                    "Ratio_Percent": ratio,
                    "Target_Class": (
                        target_class
                    ),
                    "N": count,
                    "Percent": (
                        100.0 * count / total
                        if total > 0
                        else np.nan
                    ),
                }
            )

    return pd.DataFrame(rows)


def build_top_families(
    lists: Dict[int, List[str]],
    master: pd.DataFrame,
    top_n: int,
) -> pd.DataFrame:
    rows = []

    for ratio in RATIOS:
        subset = subset_frame(
            master,
            lists[ratio],
        )
        counts = (
            subset["Specific_Family"]
            .value_counts()
            .head(top_n)
        )

        for rank, (
            family,
            count,
        ) in enumerate(
            counts.items(),
            start=1,
        ):
            rows.append(
                {
                    "Ratio_Percent": ratio,
                    "Rank": rank,
                    "Specific_Family": family,
                    "N": int(count),
                    "Percent": (
                        100.0
                        * count
                        / len(subset)
                    ),
                }
            )

    return pd.DataFrame(rows)


def build_overlap_tables(
    lists: Dict[int, List[str]],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    count_rows = []
    jaccard_rows = []

    sets = {
        ratio: set(ids)
        for ratio, ids in lists.items()
    }

    for first in RATIOS:
        count_row = {
            "Ratio_Percent": first
        }
        jaccard_row = {
            "Ratio_Percent": first
        }

        for second in RATIOS:
            intersection = (
                sets[first]
                & sets[second]
            )
            union = (
                sets[first]
                | sets[second]
            )

            count_row[str(second)] = len(
                intersection
            )
            jaccard_row[str(second)] = (
                len(intersection)
                / len(union)
                if union
                else np.nan
            )

        count_rows.append(count_row)
        jaccard_rows.append(jaccard_row)

    return (
        pd.DataFrame(count_rows),
        pd.DataFrame(jaccard_rows),
    )


def build_membership_table(
    lists: Dict[int, List[str]],
    master: pd.DataFrame,
) -> pd.DataFrame:
    all_ids = sorted(
        set().union(
            *[
                set(values)
                for values in lists.values()
            ]
        )
    )

    membership = pd.DataFrame(
        {"PDB_ID": all_ids}
    )

    for ratio in RATIOS:
        id_set = set(lists[ratio])
        membership[
            f"In_{ratio}pct"
        ] = membership[
            "PDB_ID"
        ].isin(id_set)

    membership["In_20_Not_10_30"] = (
        membership["In_20pct"]
        & ~membership["In_10pct"]
        & ~membership["In_30pct"]
    )
    membership["In_10_Or_30_Not_20"] = (
        (
            membership["In_10pct"]
            | membership["In_30pct"]
        )
        & ~membership["In_20pct"]
    )

    selected_columns = [
        "PDB_ID",
        "Pool_Label",
        "Max_TM_Score",
        "Strict_Target_Class",
        "Specific_Family",
        "Selected_UniProt_ID",
        "Selected_Protein_Name",
        "Structure_Filter_Group",
        "Resolution_Raw",
        "Affinity_Type",
        "Affinity_Relation",
        "pK",
    ]

    membership = membership.merge(
        master[selected_columns],
        on="PDB_ID",
        how="left",
        validate="one_to_one",
    )

    return membership


def empirical_two_sided_p(
    actual: float,
    null_values: np.ndarray,
) -> float:
    finite = null_values[
        np.isfinite(null_values)
    ]

    if len(finite) == 0:
        return float("nan")

    center = float(
        np.mean(finite)
    )
    distance = abs(actual - center)

    return float(
        (
            1
            + np.sum(
                np.abs(
                    finite - center
                )
                >= distance
            )
        )
        / (len(finite) + 1)
    )


def bh_adjust(
    p_values: Sequence[float],
) -> List[float]:
    values = np.asarray(
        p_values,
        dtype=float,
    )
    finite_mask = np.isfinite(values)
    adjusted = np.full(
        len(values),
        np.nan,
        dtype=float,
    )

    if not finite_mask.any():
        return adjusted.tolist()

    finite_values = values[finite_mask]
    order = np.argsort(
        finite_values
    )
    count = len(finite_values)
    finite_adjusted = np.empty(
        count,
        dtype=float,
    )
    running = 1.0

    for reverse_index in range(
        count - 1,
        -1,
        -1,
    ):
        original_index = order[
            reverse_index
        ]
        rank = reverse_index + 1
        value = (
            finite_values[
                original_index
            ]
            * count
            / rank
        )
        running = min(
            running,
            value,
        )
        finite_adjusted[
            original_index
        ] = min(
            running,
            1.0,
        )

    adjusted[finite_mask] = (
        finite_adjusted
    )

    return adjusted.tolist()


def prepare_permutation_metrics(
    master: pd.DataFrame,
    actual_20_ids: Sequence[str],
    top_families: int,
) -> Tuple[
    pd.DataFrame,
    List[str],
    List[str],
]:
    pool = master.copy().reset_index(
        drop=True
    )

    pool = pool[
        pool["Pool_Label"].isin(
            ["Similar", "Dissimilar"]
        )
    ].copy().reset_index(
        drop=True
    )

    actual_mask = pool[
        "PDB_ID"
    ].isin(set(actual_20_ids))

    actual = pool[
        actual_mask
    ].copy()

    similar_n = int(
        (
            actual["Pool_Label"]
            == "Similar"
        ).sum()
    )
    dissimilar_n = int(
        (
            actual["Pool_Label"]
            == "Dissimilar"
        ).sum()
    )

    family_names = (
        actual["Specific_Family"]
        .value_counts()
        .head(top_families)
        .index
        .tolist()
    )

    class_names = [
        target_class
        for target_class in CLASS_ORDER
        if target_class
        in set(
            pool["Strict_Target_Class"]
        )
    ]

    metric_rows = []

    def add_metric(
        name: str,
        metric_type: str,
        actual_value: float,
    ) -> None:
        metric_rows.append(
            {
                "Metric": name,
                "Metric_Type": (
                    metric_type
                ),
                "Actual_20pct": (
                    actual_value
                ),
            }
        )

    add_metric(
        "Low-quality proxy fraction",
        "Coordinate-quality proxy",
        float(
            actual[
                "Is_Low_Quality_Proxy"
            ].mean()
        ),
    )
    add_metric(
        "NMR fraction",
        "Coordinate-quality proxy",
        float(
            actual["Is_NMR"].mean()
        ),
    )
    add_metric(
        "Resolution >3.0 A fraction",
        "Coordinate-quality proxy",
        float(
            actual[
                "Is_Resolution_GT_3A"
            ].mean()
        ),
    )
    add_metric(
        "Median numeric resolution",
        "Coordinate-quality proxy",
        float(
            actual[
                "Resolution_Numeric"
            ].median()
        ),
    )
    add_metric(
        "Mean maximum TM-score",
        "TM-score",
        float(
            actual[
                "Max_TM_Score"
            ].mean()
        ),
    )
    add_metric(
        "TM-score 0.50-0.55 fraction",
        "TM-score",
        float(
            actual[
                "Is_TM_Boundary_050_055"
            ].mean()
        ),
    )
    add_metric(
        "Median pK",
        "Affinity",
        float(
            actual["pK"].median()
        ),
    )
    add_metric(
        "Exact-label fraction",
        "Affinity",
        float(
            actual[
                "Is_Exact_Label"
            ].mean()
        ),
    )
    add_metric(
        "Median PDB construct length",
        "Structure scale",
        float(
            actual[
                "PDB_Construct_Length_Numeric"
            ].median()
        ),
    )

    for target_class in class_names:
        add_metric(
            f"Class fraction: {target_class}",
            "Target class",
            float(
                (
                    actual[
                        "Strict_Target_Class"
                    ]
                    == target_class
                ).mean()
            ),
        )

    for family in family_names:
        add_metric(
            f"Family fraction: {family}",
            "Specific family",
            float(
                (
                    actual[
                        "Specific_Family"
                    ]
                    == family
                ).mean()
            ),
        )

    metrics = pd.DataFrame(
        metric_rows
    )
    metrics.attrs["Similar_N"] = (
        similar_n
    )
    metrics.attrs["Dissimilar_N"] = (
        dissimilar_n
    )

    return (
        metrics,
        class_names,
        family_names,
    )


def run_permutation_analysis(
    master: pd.DataFrame,
    actual_20_ids: Sequence[str],
    permutations: int,
    seed: int,
    top_families: int,
) -> pd.DataFrame:
    (
        metric_frame,
        class_names,
        family_names,
    ) = prepare_permutation_metrics(
        master,
        actual_20_ids,
        top_families,
    )

    similar_n = int(
        metric_frame.attrs["Similar_N"]
    )
    dissimilar_n = int(
        metric_frame.attrs[
            "Dissimilar_N"
        ]
    )

    pool = master[
        master["Pool_Label"].isin(
            ["Similar", "Dissimilar"]
        )
    ].copy().reset_index(
        drop=True
    )

    similar_indices = np.flatnonzero(
        (
            pool["Pool_Label"]
            == "Similar"
        ).to_numpy()
    )
    dissimilar_indices = np.flatnonzero(
        (
            pool["Pool_Label"]
            == "Dissimilar"
        ).to_numpy()
    )

    if similar_n > len(similar_indices):
        raise RuntimeError(
            "The similar pool is smaller "
            "than the actual 20% subset requirement."
        )

    if dissimilar_n > len(
        dissimilar_indices
    ):
        raise RuntimeError(
            "The dissimilar pool is smaller "
            "than the actual 20% subset requirement."
        )

    rng = np.random.default_rng(seed)

    low_quality = pool[
        "Is_Low_Quality_Proxy"
    ].to_numpy(dtype=float)
    is_nmr = pool[
        "Is_NMR"
    ].to_numpy(dtype=float)
    is_gt3 = pool[
        "Is_Resolution_GT_3A"
    ].to_numpy(dtype=float)
    resolution = pool[
        "Resolution_Numeric"
    ].to_numpy(dtype=float)
    tm_score = pool[
        "Max_TM_Score"
    ].to_numpy(dtype=float)
    tm_boundary = pool[
        "Is_TM_Boundary_050_055"
    ].to_numpy(dtype=float)
    pk_value = pd.to_numeric(
        pool["pK"],
        errors="coerce",
    ).to_numpy(dtype=float)
    exact_label = pool[
        "Is_Exact_Label"
    ].to_numpy(dtype=float)
    construct_length = pool[
        "PDB_Construct_Length_Numeric"
    ].to_numpy(dtype=float)

    class_matrix = np.column_stack(
        [
            (
                pool[
                    "Strict_Target_Class"
                ]
                == target_class
            ).to_numpy(dtype=float)
            for target_class in class_names
        ]
    )

    family_matrix = np.column_stack(
        [
            (
                pool["Specific_Family"]
                == family
            ).to_numpy(dtype=float)
            for family in family_names
        ]
    )

    null_values = np.empty(
        (
            permutations,
            len(metric_frame),
        ),
        dtype=float,
    )

    base_metric_count = 9
    total_n = (
        similar_n + dissimilar_n
    )

    for permutation in range(
        permutations
    ):
        selected = np.concatenate(
            [
                rng.choice(
                    similar_indices,
                    size=similar_n,
                    replace=False,
                ),
                rng.choice(
                    dissimilar_indices,
                    size=dissimilar_n,
                    replace=False,
                ),
            ]
        )

        values = [
            float(
                np.mean(
                    low_quality[selected]
                )
            ),
            float(
                np.mean(
                    is_nmr[selected]
                )
            ),
            float(
                np.mean(
                    is_gt3[selected]
                )
            ),
            float(
                np.nanmedian(
                    resolution[selected]
                )
            ),
            float(
                np.mean(
                    tm_score[selected]
                )
            ),
            float(
                np.mean(
                    tm_boundary[selected]
                )
            ),
            float(
                np.nanmedian(
                    pk_value[selected]
                )
            ),
            float(
                np.mean(
                    exact_label[selected]
                )
            ),
            float(
                np.nanmedian(
                    construct_length[
                        selected
                    ]
                )
            ),
        ]

        if class_matrix.size:
            values.extend(
                (
                    class_matrix[
                        selected
                    ].sum(axis=0)
                    / total_n
                ).tolist()
            )

        if family_matrix.size:
            values.extend(
                (
                    family_matrix[
                        selected
                    ].sum(axis=0)
                    / total_n
                ).tolist()
            )

        null_values[
            permutation,
            :,
        ] = np.asarray(
            values,
            dtype=float,
        )

    null_mean = np.nanmean(
        null_values,
        axis=0,
    )
    null_sd = np.nanstd(
        null_values,
        axis=0,
        ddof=1,
    )

    actual_values = metric_frame[
        "Actual_20pct"
    ].to_numpy(dtype=float)

    z_scores = np.divide(
        actual_values - null_mean,
        null_sd,
        out=np.full_like(
            actual_values,
            np.nan,
        ),
        where=null_sd > 0,
    )

    empirical_p = [
        empirical_two_sided_p(
            actual,
            null_values[:, index],
        )
        for index, actual in enumerate(
            actual_values
        )
    ]

    result = metric_frame.copy()
    result["Null_Mean"] = null_mean
    result["Null_SD"] = null_sd
    result["Z_Score"] = z_scores
    result["Empirical_P"] = empirical_p
    result["BH_Adjusted_P"] = (
        bh_adjust(empirical_p)
    )
    result["Direction"] = np.where(
        result["Actual_20pct"]
        > result["Null_Mean"],
        "Higher than expected",
        np.where(
            result["Actual_20pct"]
            < result["Null_Mean"],
            "Lower than expected",
            "At expectation",
        ),
    )
    result["Permutations"] = (
        permutations
    )
    result["Actual_Similar_N"] = (
        similar_n
    )
    result["Actual_Dissimilar_N"] = (
        dissimilar_n
    )

    return result.sort_values(
        [
            "BH_Adjusted_P",
            "Empirical_P",
        ],
        na_position="last",
    )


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

    if args.permutations < 100:
        raise ValueError(
            "--permutations must be at least 100."
        )

    if args.top_families < 1:
        raise ValueError(
            "--top-families must be at least 1."
        )

    start_time = time.time()
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    split_dir = find_split_dir()
    tm_file = find_tm_file(
        split_dir
    )

    print("=" * 78)
    print(
        "Similarity-subset composition analysis"
    )
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Split directory: {split_dir}")
    print(f"TM-score file: {tm_file}")
    print(
        f"Strict annotation: {ANNOTATION_FILE}"
    )
    print(f"Permutation count: {args.permutations}")
    print("=" * 78)

    lists = load_lists(split_dir)
    master = load_master_table(
        tm_file
    )

    validation = validate_lists(
        lists,
        master,
    )
    overview = build_overview(
        lists,
        master,
    )
    class_composition = (
        build_class_composition(
            lists,
            master,
        )
    )
    top_families = build_top_families(
        lists,
        master,
        args.top_families,
    )
    (
        overlap_counts,
        overlap_jaccard,
    ) = build_overlap_tables(lists)

    membership = build_membership_table(
        lists,
        master,
    )

    actual_20 = subset_frame(
        master,
        lists[20],
    )

    permutation = (
        run_permutation_analysis(
            master=master,
            actual_20_ids=lists[20],
            permutations=args.permutations,
            seed=args.seed,
            top_families=args.top_families,
        )
    )

    write_dataframe(
        validation,
        OUTPUT_DIR
        / "05_split_validation.csv",
    )
    write_dataframe(
        overview,
        OUTPUT_DIR
        / "05_subset_overview.csv",
    )
    write_dataframe(
        class_composition,
        OUTPUT_DIR
        / "05_target_class_composition.csv",
    )
    write_dataframe(
        top_families,
        OUTPUT_DIR
        / "05_top_specific_families.csv",
    )
    write_dataframe(
        overlap_counts,
        OUTPUT_DIR
        / "05_overlap_counts.csv",
    )
    write_dataframe(
        overlap_jaccard,
        OUTPUT_DIR
        / "05_overlap_jaccard.csv",
    )
    write_dataframe(
        membership,
        OUTPUT_DIR
        / "05_all_list_membership_and_annotations.csv",
    )
    write_dataframe(
        actual_20,
        OUTPUT_DIR
        / "05_20pct_full_annotations.csv",
    )
    write_dataframe(
        permutation,
        OUTPUT_DIR
        / "05_20pct_ratio_preserving_permutation_tests.csv",
    )

    significant = permutation[
        permutation[
            "BH_Adjusted_P"
        ]
        < 0.05
    ].copy()

    twenty_unique = membership[
        membership["In_20_Not_10_30"]
    ]

    elapsed = time.time() - start_time

    summary_lines = [
        "=" * 78,
        "Similarity-subset composition summary",
        "=" * 78,
        f"Project root: {PROJECT_ROOT}",
        f"Split directory: {split_dir}",
        f"TM-score file: {tm_file}",
        (
            "Important design note: the six lists were "
            "independently sampled and are not nested."
        ),
        "",
        "Split validation:",
    ]

    for _, row in validation.iterrows():
        summary_lines.append(
            "  "
            f"{int(row['Ratio_Percent'])}%: "
            f"rows={int(row['Rows'])}, "
            f"unique={int(row['Unique_IDs'])}, "
            f"duplicates={int(row['Duplicate_Rows'])}, "
            f"missing_annotations={int(row['Missing_From_TM_Master'])}"
        )

    summary_lines.extend(
        [
            "",
            "Actual 20% subset:",
            (
                "  Similar samples: "
                f"{int((actual_20['Pool_Label'] == 'Similar').sum())}"
            ),
            (
                "  Dissimilar samples: "
                f"{int((actual_20['Pool_Label'] == 'Dissimilar').sum())}"
            ),
            (
                "  NMR structures: "
                f"{int(actual_20['Is_NMR'].sum())}"
            ),
            (
                "  Resolution >3.0 A structures: "
                f"{int(actual_20['Is_Resolution_GT_3A'].sum())}"
            ),
            (
                "  20%-only relative to 10% and 30% lists: "
                f"{len(twenty_unique)}"
            ),
            "",
            (
                "Ratio-preserving permutation diagnostics "
                f"({args.permutations} resamples):"
            ),
        ]
    )

    if significant.empty:
        summary_lines.append(
            "  No tested composition metric remained "
            "significant after BH correction."
        )
    else:
        for _, row in significant.iterrows():
            summary_lines.append(
                "  "
                f"{row['Metric']}: "
                f"actual={row['Actual_20pct']:.6g}, "
                f"null_mean={row['Null_Mean']:.6g}, "
                f"z={row['Z_Score']:.3f}, "
                f"BH-P={row['BH_Adjusted_P']:.6g}"
            )

    summary_lines.extend(
        [
            "",
            (
                "Interpret coordinate-quality results as "
                "proxies based on NMR status and global "
                "resolution, not as direct measurements of "
                "atomic coordinate noise."
            ),
            (
                "Elapsed time: "
                f"{elapsed / 60.0:.2f} minutes"
            ),
            "",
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
