


from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


EXPECTED_CASF2016_N = 285
DEFAULT_MIN_COMPLEXES = 4
DEFAULT_MIN_PK_RANGE = 1.5
DEFAULT_FOLLOWUP_BUDGET = 2
DEFAULT_BOOTSTRAP_ITERATIONS = 5000
DEFAULT_RANDOM_ITERATIONS = 10000
DEFAULT_SEED = 42

AUDITED_REPRESENTATIVE_UNIPROT = "Q9Y233"



def clean_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return re.sub(r"\s+", " ", str(value).replace("\x00", " ").strip())


def normalize_column(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", clean_text(value).lower()).strip("_")


def find_column(
    dataframe: pd.DataFrame,
    aliases: Sequence[str],
    *,
    required: bool = True,
    description: str = "column",
) -> Optional[str]:
    mapping = {normalize_column(column): column for column in dataframe.columns}
    for alias in aliases:
        key = normalize_column(alias)
        if key in mapping:
            return mapping[key]
    if required:
        raise RuntimeError(
            f"Could not find {description}.\nCurrent columns: {list(dataframe.columns)}"
        )
    return None


def first_nonempty(row: pd.Series, columns: Sequence[Optional[str]]) -> str:
    for column in columns:
        if column is None:
            continue
        value = clean_text(row.get(column, ""))
        if value:
            return value
    return ""


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return clean_text(value).lower() in {"1", "true", "t", "yes", "y"}


def normalize_uniprot(value: Any) -> str:
    text = clean_text(value).upper()
    if not text:
        return ""

    accessions: list[str] = []
    for token in re.split(r"[|;,/\s]+", text):
        token = re.sub(r"[^A-Z0-9-]", "", token)
        token = re.sub(r"-\d+$", "", token)
        if 5 <= len(token) <= 12:
            accessions.append(token)

    unique = sorted(set(accessions))
    if not unique:
        return ""
    if len(unique) == 1:
        return unique[0]
    return "MULTI:" + "|".join(unique)


def safe_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return number if math.isfinite(number) else float("nan")


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if np.isnan(value) else float(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, float) and math.isnan(value):
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def nanmean(values: Sequence[float]) -> float:
    array = np.asarray(values, dtype=float)
    if array.size == 0 or np.isnan(array).all():
        return float("nan")
    return float(np.nanmean(array))


def percentile_interval(values: Sequence[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return float("nan"), float("nan")
    lower, upper = np.percentile(array, [2.5, 97.5])
    return float(lower), float(upper)



def resolve_annotation_file(
    project_root: Path,
    explicit_path: Optional[Path],
) -> Path:
    if explicit_path is not None:
        path = explicit_path.resolve()
        if not path.exists():
            raise FileNotFoundError(f"The specified annotation file does not exist: {path}")
        return path

    analysis_dir = project_root / "processed_data" / "target_class_analysis"
    candidates = [
        analysis_dir / "04_combined_target_annotations_strict.csv",
        analysis_dir / "03_combined_target_annotations.csv",
        analysis_dir / "02_rcsb_target_annotations.csv",
    ]
    for path in candidates:
        if path.exists():
            return path.resolve()

    raise FileNotFoundError(
        "No target annotation file was found. Checked the following paths:\n"
        + "\n".join(str(path) for path in candidates)
    )


def resolve_affinity_index(
    project_root: Path,
    explicit_path: Optional[Path],
) -> Path:
    if explicit_path is not None:
        path = explicit_path.resolve()
        if not path.exists():
            raise FileNotFoundError(f"The specified PDBbind index file does not exist: {path}")
        return path

    candidates = [
        project_root / "dataset" / "index" / "v2020.R1" / "INDEX_general_PL.2020R1.lst",
        project_root / "dataset" / "index" / "INDEX_general_PL.2020R1.lst",
        project_root / "dataset" / "P-L_v2020.R1" / "index" / "INDEX_general_PL.2020R1.lst",
        project_root / "dataset" / "P-L_v2020.R1" / "INDEX_general_PL.2020R1.lst",
        project_root / "dataset" / "INDEX_general_PL.2020R1.lst",
    ]
    for path in candidates:
        if path.exists():
            return path.resolve()

    matches = sorted(
        project_root.glob("**/INDEX_general_PL.2020R1.lst"),
        key=lambda item: len(item.parts),
    )
    if matches:
        return matches[0].resolve()

    raise FileNotFoundError(
        "Could not find the PDBbind v2020.R1 INDEX_general_PL.2020R1.lst file.\n"
        "Please specify the file path using --affinity-index."
    )



def load_predictions(path: Path, expected_n: int) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {path}\n"
            "Please first generate the official five-model ensemble prediction file CASF2016_gen_predictions.csv."
        )

    raw = pd.read_csv(path)
    pdb_col = find_column(
        raw,
        ["PDB_ID", "pdb_id", "pdbid", "complex_id"],
        description="PDB ID column in the prediction file",
    )
    experimental_col = find_column(
        raw,
        [
            "Experimental_pK",
            "experimental_pk",
            "true_pk",
            "reference_pk",
            "label",
        ],
        description="experimental pK column",
    )
    predicted_col = find_column(
        raw,
        [
            "Predicted_pK",
            "predicted_pk",
            "ensemble_prediction",
            "ensemble_pred",
            "prediction",
        ],
        description="predicted pK column",
    )

    dataframe = pd.DataFrame(
        {
            "pdb_id": raw[pdb_col].astype(str).str.strip().str.lower(),
            "experimental_pK": pd.to_numeric(raw[experimental_col], errors="coerce"),
            "predicted_pK": pd.to_numeric(raw[predicted_col], errors="coerce"),
        }
    ).dropna(subset=["pdb_id", "experimental_pK", "predicted_pK"])

    duplicated = dataframe[dataframe["pdb_id"].duplicated(keep=False)]
    if not duplicated.empty:
        duplicate_ids = sorted(duplicated["pdb_id"].unique())
        raise RuntimeError(
            "Duplicate PDB IDs were found in the prediction file: " + ", ".join(duplicate_ids[:20])
        )

    if expected_n > 0 and len(dataframe) != expected_n:
        raise RuntimeError(
            f"Expected {expected_n} CASF-2016 predictions, but read {len(dataframe)} rows."
        )

    dataframe["signed_error"] = (
        dataframe["predicted_pK"] - dataframe["experimental_pK"]
    )
    dataframe["absolute_error"] = dataframe["signed_error"].abs()
    return dataframe.sort_values("pdb_id").reset_index(drop=True)


def load_target_annotations(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    pdb_col = find_column(
        raw,
        ["PDB_ID", "pdb_id", "pdbid"],
        description="PDB ID column in the annotation file",
    )

    selected_uniprot_col = find_column(
        raw,
        ["Selected_UniProt_ID", "selected_uniprot_id", "Primary_UniProt_ID"],
        required=False,
    )
    all_uniprot_col = find_column(
        raw,
        ["UniProt_IDs", "uniprot_ids", "UniProt_ID", "uniprot_id"],
        required=False,
    )
    protein_name_col = find_column(
        raw,
        [
            "UniProt_Protein_Name",
            "UniProt_Protein_Names",
            "Protein_Name",
            "Target_Name",
        ],
        required=False,
    )
    pdb_description_col = find_column(
        raw,
        ["PDB_Descriptions", "PDB_Description", "pdb_description"],
        required=False,
    )
    strict_class_col = find_column(
        raw,
        ["Strict_Target_Class", "strict_target_class"],
        required=False,
    )
    target_class_col = find_column(
        raw,
        ["Target_Class", "target_class"],
        required=False,
    )
    review_col = find_column(
        raw,
        ["Strict_Manual_Review", "Needs_Manual_Review"],
        required=False,
    )

    if selected_uniprot_col is None and all_uniprot_col is None:
        raise RuntimeError(
            "The annotation file does not contain a Selected_UniProt_ID or UniProt_IDs column."
        )

    records: list[dict[str, Any]] = []
    for _, row in raw.iterrows():
        accession = normalize_uniprot(
            first_nonempty(row, [selected_uniprot_col, all_uniprot_col])
        )
        target_name = first_nonempty(
            row, [protein_name_col, pdb_description_col]
        )
        target_class = first_nonempty(
            row, [strict_class_col, target_class_col]
        )
        records.append(
            {
                "pdb_id": clean_text(row.get(pdb_col, "")).lower(),
                "selected_uniprot": accession,
                "target_name": target_name,
                "target_class": target_class,
                "annotation_review_flag": (
                    parse_bool(row.get(review_col, False))
                    if review_col is not None
                    else False
                ),
            }
        )

    annotations = pd.DataFrame(records)
    annotations = annotations[annotations["pdb_id"].str.len() == 4].copy()
    if annotations["pdb_id"].duplicated().any():
        duplicate_ids = sorted(
            annotations.loc[
                annotations["pdb_id"].duplicated(keep=False), "pdb_id"
            ].unique()
        )
        raise RuntimeError(
            "Duplicate PDB IDs were found in the target annotation file: " + ", ".join(duplicate_ids[:20])
        )
    return annotations


def load_affinity_annotations(path: Path) -> pd.DataFrame:
    records: list[dict[str, str]] = []
    pattern = re.compile(
        r"(?i)\b(IC50|Kd|Ki)\s*([=~<>]+)\s*([^\s/;]+)"
    )

    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        first = stripped.split(maxsplit=1)[0].lower()
        if not re.fullmatch(r"[0-9a-z]{4}", first):
            continue

        matches = pattern.findall(stripped)
        if not matches:
            records.append(
                {
                    "pdb_id": first,
                    "affinity_type": "Unknown",
                    "affinity_relation": "",
                    "affinity_value_raw": "",
                    "affinity_measurement_raw": "",
                }
            )
            continue

        normalized_types = []
        measurements = []
        for type_text, relation, value in matches:
            upper = type_text.upper()
            normalized = "IC50" if upper == "IC50" else ("Kd" if upper == "KD" else "Ki")
            normalized_types.append(normalized)
            measurements.append(f"{normalized}{relation}{value}")

        unique_types = sorted(set(normalized_types))
        affinity_type = unique_types[0] if len(unique_types) == 1 else "MULTI"
        first_match = matches[0]
        records.append(
            {
                "pdb_id": first,
                "affinity_type": affinity_type,
                "affinity_relation": first_match[1],
                "affinity_value_raw": first_match[2],
                "affinity_measurement_raw": " | ".join(measurements),
            }
        )

    dataframe = pd.DataFrame(records)
    if dataframe.empty:
        raise RuntimeError(f"No records could be parsed from the index file: {path}")

    dataframe = dataframe.drop_duplicates(subset=["pdb_id"], keep="first")
    return dataframe



def find_case_folder(casf_dir: Path, pdb_id: str) -> Optional[Path]:
    for folder_name in [pdb_id.lower(), pdb_id.upper(), pdb_id]:
        folder = casf_dir / folder_name
        if folder.is_dir():
            return folder
    return None


def inspect_structure(
    casf_dir: Path,
    pdb_id: str,
    skip_structure_check: bool,
) -> dict[str, Any]:
    if skip_structure_check:
        return {
            "case_folder": "",
            "protein_path": "",
            "ligand_path": "",
            "structure_complete": True,
        }

    folder = find_case_folder(casf_dir, pdb_id)
    if folder is None:
        return {
            "case_folder": "",
            "protein_path": "",
            "ligand_path": "",
            "structure_complete": False,
        }

    protein_candidates = [
        folder / f"{pdb_id.lower()}_protein.pdb",
        folder / f"{pdb_id.upper()}_protein.pdb",
    ]
    ligand_candidates = [
        folder / f"{pdb_id.lower()}_ligand.sdf",
        folder / f"{pdb_id.upper()}_ligand.sdf",
    ]

    protein = next((path for path in protein_candidates if path.exists()), None)
    ligand = next((path for path in ligand_candidates if path.exists()), None)
    if protein is None:
        matches = sorted(folder.glob("*_protein.pdb"))
        protein = matches[0] if matches else None
    if ligand is None:
        matches = sorted(folder.glob("*_ligand.sdf"))
        ligand = matches[0] if matches else None

    return {
        "case_folder": str(folder.resolve()),
        "protein_path": str(protein.resolve()) if protein is not None else "",
        "ligand_path": str(ligand.resolve()) if ligand is not None else "",
        "structure_complete": bool(protein is not None and ligand is not None),
    }


def add_structure_status(
    dataframe: pd.DataFrame,
    casf_dir: Path,
    skip_structure_check: bool,
) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    total = len(dataframe)
    for index, row in dataframe.iterrows():
        records.append(
            {
                **row.to_dict(),
                **inspect_structure(casf_dir, row["pdb_id"], skip_structure_check),
            }
        )
        if (index + 1) % 25 == 0 or index + 1 == total:
            print(f"  Checked {index + 1}/{total}")
    return pd.DataFrame(records)



def add_group_fields(dataframe: pd.DataFrame) -> pd.DataFrame:
    result = dataframe.copy()
    group_keys: list[str] = []
    valid_flags: list[bool] = []

    for _, row in result.iterrows():
        accession = clean_text(row["selected_uniprot"])
        if accession and not accession.startswith("MULTI:"):
            group_keys.append("UNIPROT:" + accession)
            valid_flags.append(True)
        elif accession.startswith("MULTI:"):
            group_keys.append(accession)
            valid_flags.append(False)
        else:
            group_keys.append("UNRESOLVED:" + row["pdb_id"])
            valid_flags.append(False)

    result["group_key"] = group_keys
    result["unambiguous_uniprot_group"] = valid_flags
    return result


def summarize_target_group(group: pd.DataFrame) -> dict[str, Any]:
    experimental = group["experimental_pK"].to_numpy(dtype=float)
    target_names = sorted(
        {clean_text(value) for value in group["target_name"] if clean_text(value)}
    )
    target_classes = sorted(
        {clean_text(value) for value in group["target_class"] if clean_text(value)}
    )
    accessions = sorted(
        {
            clean_text(value)
            for value in group["selected_uniprot"]
            if clean_text(value)
        }
    )
    affinity_types = sorted(
        {
            clean_text(value)
            for value in group["affinity_type"]
            if clean_text(value)
        }
    )

    n_complexes = len(group)
    complete_count = int(group["structure_complete"].sum())
    homogeneous_type = (
        len(affinity_types) == 1 and affinity_types[0] in {"Kd", "Ki"}
    )

    return {
        "group_key": group["group_key"].iloc[0],
        "selected_uniprot": "|".join(accessions),
        "target_name": " | ".join(target_names),
        "target_class": " | ".join(target_classes),
        "n_complexes": int(n_complexes),
        "structure_complete_count": complete_count,
        "all_structures_complete": complete_count == n_complexes,
        "unambiguous_uniprot_group": bool(
            group["unambiguous_uniprot_group"].all()
        ),
        "annotation_review_count": int(group["annotation_review_flag"].sum()),
        "affinity_types": "|".join(affinity_types),
        "homogeneous_kd_or_ki": homogeneous_type,
        "experimental_pK_min": float(experimental.min()),
        "experimental_pK_max": float(experimental.max()),
        "experimental_pK_range": float(experimental.max() - experimental.min()),
        "pdb_ids": "|".join(sorted(group["pdb_id"])),
    }


def build_target_group_summary(
    dataframe: pd.DataFrame,
    min_complexes: int,
    min_pk_range: float,
    followup_budget: int,
) -> pd.DataFrame:
    summary = pd.DataFrame(
        [
            summarize_target_group(group)
            for _, group in dataframe.groupby("group_key", sort=True)
        ]
    )

    summary["basic_eligible"] = (
        (summary["n_complexes"] >= max(min_complexes, followup_budget + 1))
        & summary["all_structures_complete"]
        & (summary["experimental_pK_range"] >= min_pk_range)
        & summary["unambiguous_uniprot_group"]
    )
    summary["main_analysis_eligible"] = (
        summary["basic_eligible"] & summary["homogeneous_kd_or_ki"]
    )

    summary = summary.sort_values(
        [
            "main_analysis_eligible",
            "experimental_pK_range",
            "n_complexes",
            "group_key",
        ],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)

    eligible_mask = summary["main_analysis_eligible"]
    ranks = pd.Series(pd.NA, index=summary.index, dtype="Int64")
    ranks.loc[eligible_mask] = np.arange(1, int(eligible_mask.sum()) + 1)
    summary["deterministic_selection_rank"] = ranks
    return summary



def deterministic_rank(
    dataframe: pd.DataFrame,
    value_column: str,
    rank_column: str,
) -> pd.DataFrame:
    ordered = dataframe.sort_values(
        [value_column, "pdb_id"],
        ascending=[False, True],
    ).copy()
    ordered[rank_column] = np.arange(1, len(ordered) + 1)
    return ordered


def calculate_pairwise_ranking(
    candidates: pd.DataFrame,
    group_key: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    ordered = candidates.sort_values("pdb_id").reset_index(drop=True)

    for index_a, index_b in itertools.combinations(range(len(ordered)), 2):
        row_a = ordered.iloc[index_a]
        row_b = ordered.iloc[index_b]
        experimental_difference = float(row_a["experimental_pK"]) - float(
            row_b["experimental_pK"]
        )
        predicted_difference = float(row_a["predicted_pK"]) - float(
            row_b["predicted_pK"]
        )

        if experimental_difference > 0:
            experimental_winner = row_a["pdb_id"].upper()
        elif experimental_difference < 0:
            experimental_winner = row_b["pdb_id"].upper()
        else:
            experimental_winner = "Tie"

        if predicted_difference > 0:
            predicted_winner = row_a["pdb_id"].upper()
        elif predicted_difference < 0:
            predicted_winner = row_b["pdb_id"].upper()
        else:
            predicted_winner = "Tie"

        evaluable = experimental_winner != "Tie"
        correct = bool(evaluable and experimental_winner == predicted_winner)
        rows.append(
            {
                "group_key": group_key,
                "PDB A": row_a["pdb_id"].upper(),
                "PDB B": row_b["pdb_id"].upper(),
                "Experimental winner": experimental_winner,
                "Predicted winner": predicted_winner,
                "Evaluable pair": evaluable,
                "Correct pairwise ordering": correct,
            }
        )

    return pd.DataFrame(rows)


def evaluate_target_group(
    group: pd.DataFrame,
    budget: int,
    selection_rank: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    group_key = clean_text(group["group_key"].iloc[0])
    n_candidates = len(group)
    if not 1 <= budget < n_candidates:
        raise ValueError(
            f"{group_key}: follow-up budget must be between 1 and {n_candidates - 1}."
        )

    ranked = deterministic_rank(group, "experimental_pK", "experimental_rank")
    ranked = deterministic_rank(ranked, "predicted_pK", "predicted_rank")
    ranked["absolute_rank_difference"] = (
        ranked["predicted_rank"] - ranked["experimental_rank"]
    ).abs()
    ranked["Selected by model for follow-up"] = ranked["predicted_rank"] <= budget
    ranked["Experimental Top-k"] = ranked["experimental_rank"] <= budget

    experimental_top = set(
        ranked.loc[ranked["experimental_rank"] <= budget, "pdb_id"]
    )
    predicted_top = set(
        ranked.loc[ranked["predicted_rank"] <= budget, "pdb_id"]
    )
    recovered = experimental_top & predicted_top

    outcomes: list[str] = []
    for _, row in ranked.iterrows():
        model_selected = bool(row["Selected by model for follow-up"])
        true_top = bool(row["Experimental Top-k"])
        if model_selected and true_top:
            outcome = "Recovered experimental Top-k"
        elif model_selected and not true_top:
            outcome = "Selected outside experimental Top-k"
        elif not model_selected and true_top:
            outcome = "Missed experimental Top-k"
        else:
            outcome = "Not shortlisted"
        outcomes.append(outcome)
    ranked["Application outcome"] = outcomes

    pairwise = calculate_pairwise_ranking(ranked, group_key)
    evaluable_pairs = pairwise[pairwise["Evaluable pair"]]
    pairwise_correct = int(evaluable_pairs["Correct pairwise ordering"].sum())
    pairwise_total = int(len(evaluable_pairs))

    experimental = ranked["experimental_pK"].to_numpy(dtype=float)
    predicted = ranked["predicted_pK"].to_numpy(dtype=float)
    errors = predicted - experimental

    pearson_value = float("nan")
    pearson_p = float("nan")
    spearman_value = float("nan")
    spearman_p = float("nan")
    if len(ranked) >= 3 and np.std(experimental) > 0 and np.std(predicted) > 0:
        pearson_result = pearsonr(experimental, predicted)
        spearman_result = spearmanr(experimental, predicted)
        pearson_value = float(pearson_result.statistic)
        pearson_p = float(pearson_result.pvalue)
        spearman_value = float(spearman_result.statistic)
        spearman_p = float(spearman_result.pvalue)

    experimental_top_order = ranked.sort_values("experimental_rank")["pdb_id"].tolist()
    predicted_top_order = ranked.sort_values("predicted_rank")["pdb_id"].tolist()

    metadata = ranked.iloc[0]
    metrics = {
        "group_key": group_key,
        "selected_uniprot": clean_text(metadata["selected_uniprot"]),
        "target_name": clean_text(metadata["target_name"]),
        "target_class": clean_text(metadata["target_class"]),
        "affinity_type": clean_text(metadata["affinity_type"]),
        "deterministic_selection_rank": int(selection_rank),
        "n_candidates": int(n_candidates),
        "followup_budget": int(budget),
        "experimental_top_k": "|".join(
            pdb_id.upper() for pdb_id in experimental_top_order[:budget]
        ),
        "predicted_top_k": "|".join(
            pdb_id.upper() for pdb_id in predicted_top_order[:budget]
        ),
        "top_k_recovered_count": int(len(recovered)),
        "top_k_recovery": float(len(recovered) / budget),
        "exact_top_k_set": bool(experimental_top == predicted_top),
        "top_1_correct": bool(experimental_top_order[0] == predicted_top_order[0]),
        "shortlist_reduction_fraction": float(1.0 - budget / n_candidates),
        "pairwise_correct": pairwise_correct,
        "pairwise_total": pairwise_total,
        "pairwise_ranking_accuracy": (
            float(pairwise_correct / pairwise_total)
            if pairwise_total > 0
            else float("nan")
        ),
        "exact_rank_matches": int(
            (ranked["experimental_rank"] == ranked["predicted_rank"]).sum()
        ),
        "mean_absolute_rank_difference": float(
            ranked["absolute_rank_difference"].mean()
        ),
        "experimental_pK_min": float(experimental.min()),
        "experimental_pK_max": float(experimental.max()),
        "experimental_pK_range": float(experimental.max() - experimental.min()),
        "predicted_pK_min": float(predicted.min()),
        "predicted_pK_max": float(predicted.max()),
        "predicted_pK_range": float(predicted.max() - predicted.min()),
        "MAE": float(np.mean(np.abs(errors))),
        "RMSE": float(np.sqrt(np.mean(errors ** 2))),
        "Pearson_Rp": pearson_value,
        "Pearson_p": pearson_p,
        "Spearman_rho": spearman_value,
        "Spearman_p": spearman_p,
    }

    return ranked.sort_values("predicted_rank"), pairwise, metrics


def evaluate_all_targets(
    all_complexes: pd.DataFrame,
    eligible_summary: pd.DataFrame,
    budget: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    candidate_frames: list[pd.DataFrame] = []
    pairwise_frames: list[pd.DataFrame] = []
    metric_rows: list[dict[str, Any]] = []

    rank_lookup = eligible_summary.set_index("group_key")[
        "deterministic_selection_rank"
    ].to_dict()

    total = len(eligible_summary)
    for index, group_key in enumerate(eligible_summary["group_key"], start=1):
        group = all_complexes[all_complexes["group_key"] == group_key].copy()
        ranked, pairwise, metrics = evaluate_target_group(
            group,
            budget,
            int(rank_lookup[group_key]),
        )
        candidate_frames.append(ranked)
        pairwise_frames.append(pairwise)
        metric_rows.append(metrics)
        if index % 10 == 0 or index == total:
            print(f"  Analyzed targets {index}/{total}")

    candidates = pd.concat(candidate_frames, ignore_index=True)
    pairwise = pd.concat(pairwise_frames, ignore_index=True)
    target_metrics = pd.DataFrame(metric_rows).sort_values(
        "deterministic_selection_rank"
    ).reset_index(drop=True)
    return candidates, pairwise, target_metrics



AGGREGATE_METRICS = [
    "top_k_recovery",
    "exact_top_k_set",
    "top_1_correct",
    "pairwise_ranking_accuracy",
    "Spearman_rho",
]

DISPLAY_NAMES = {
    "top_k_recovery": "Macro Top-2 recovery",
    "exact_top_k_set": "Exact Top-2 rate",
    "top_1_correct": "Top-1 accuracy",
    "pairwise_ranking_accuracy": "Macro pairwise accuracy",
    "Spearman_rho": "Macro Spearman rho",
}


def aggregate_observed_metrics(
    target_metrics: pd.DataFrame,
    candidates: pd.DataFrame,
) -> dict[str, Any]:
    experimental = candidates["experimental_pK"].to_numpy(dtype=float)
    predicted = candidates["predicted_pK"].to_numpy(dtype=float)
    errors = predicted - experimental

    pooled_pearson = float("nan")
    pooled_spearman = float("nan")
    if np.std(experimental) > 0 and np.std(predicted) > 0:
        pooled_pearson = float(pearsonr(experimental, predicted).statistic)
        pooled_spearman = float(spearmanr(experimental, predicted).statistic)

    return {
        "n_targets": int(len(target_metrics)),
        "n_complexes": int(len(candidates)),
        "followup_budget": int(target_metrics["followup_budget"].iloc[0]),
        "macro_top_k_recovery": float(target_metrics["top_k_recovery"].mean()),
        "exact_top_k_rate": float(target_metrics["exact_top_k_set"].mean()),
        "top_1_accuracy": float(target_metrics["top_1_correct"].mean()),
        "macro_pairwise_accuracy": float(
            target_metrics["pairwise_ranking_accuracy"].mean()
        ),
        "pooled_pairwise_accuracy": float(
            target_metrics["pairwise_correct"].sum()
            / target_metrics["pairwise_total"].sum()
        ),
        "macro_spearman_rho": nanmean(target_metrics["Spearman_rho"]),
        "macro_shortlist_reduction": float(
            target_metrics["shortlist_reduction_fraction"].mean()
        ),
        "exact_top_k_targets": int(target_metrics["exact_top_k_set"].sum()),
        "top_1_correct_targets": int(target_metrics["top_1_correct"].sum()),
        "pooled_MAE": float(np.mean(np.abs(errors))),
        "pooled_RMSE": float(np.sqrt(np.mean(errors ** 2))),
        "pooled_Pearson_Rp": pooled_pearson,
        "pooled_Spearman_rho": pooled_spearman,
    }


def bootstrap_target_metrics(
    target_metrics: pd.DataFrame,
    iterations: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    n_targets = len(target_metrics)
    rows: list[dict[str, Any]] = []

    numeric = target_metrics.copy()
    numeric["exact_top_k_set"] = numeric["exact_top_k_set"].astype(float)
    numeric["top_1_correct"] = numeric["top_1_correct"].astype(float)

    for iteration in range(iterations):
        indices = rng.integers(0, n_targets, size=n_targets)
        sample = numeric.iloc[indices]
        rows.append(
            {
                "iteration": iteration + 1,
                "top_k_recovery": float(sample["top_k_recovery"].mean()),
                "exact_top_k_set": float(sample["exact_top_k_set"].mean()),
                "top_1_correct": float(sample["top_1_correct"].mean()),
                "pairwise_ranking_accuracy": float(
                    sample["pairwise_ranking_accuracy"].mean()
                ),
                "Spearman_rho": nanmean(sample["Spearman_rho"]),
            }
        )

    raw = pd.DataFrame(rows)
    summary_rows: list[dict[str, Any]] = []
    observed_map = {
        "top_k_recovery": float(numeric["top_k_recovery"].mean()),
        "exact_top_k_set": float(numeric["exact_top_k_set"].mean()),
        "top_1_correct": float(numeric["top_1_correct"].mean()),
        "pairwise_ranking_accuracy": float(
            numeric["pairwise_ranking_accuracy"].mean()
        ),
        "Spearman_rho": nanmean(numeric["Spearman_rho"]),
    }
    for metric in AGGREGATE_METRICS:
        lower, upper = percentile_interval(raw[metric])
        summary_rows.append(
            {
                "metric": metric,
                "display_name": DISPLAY_NAMES[metric],
                "observed": observed_map[metric],
                "bootstrap_95CI_lower": lower,
                "bootstrap_95CI_upper": upper,
            }
        )
    return raw, pd.DataFrame(summary_rows)


def random_pairwise_accuracy(experimental_order: list[str], predicted_order: list[str]) -> float:
    exp_position = {item: index for index, item in enumerate(experimental_order)}
    pred_position = {item: index for index, item in enumerate(predicted_order)}
    correct = 0
    total = 0
    for item_a, item_b in itertools.combinations(experimental_order, 2):
        exp_direction = exp_position[item_a] < exp_position[item_b]
        pred_direction = pred_position[item_a] < pred_position[item_b]
        correct += int(exp_direction == pred_direction)
        total += 1
    return float(correct / total) if total else float("nan")


def simulate_random_baseline(
    candidates: pd.DataFrame,
    observed_summary: pd.DataFrame,
    budget: int,
    iterations: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    target_orders: list[tuple[list[str], int]] = []

    for _, group in candidates.groupby("group_key", sort=True):
        experimental_order = (
            group.sort_values("experimental_rank")["pdb_id"].tolist()
        )
        target_orders.append((experimental_order, len(experimental_order)))

    rows: list[dict[str, Any]] = []
    for iteration in range(iterations):
        topk_values: list[float] = []
        exact_values: list[float] = []
        top1_values: list[float] = []
        pairwise_values: list[float] = []
        spearman_values: list[float] = []

        for experimental_order, n_candidates in target_orders:
            predicted_order = list(rng.permutation(experimental_order))
            experimental_top = set(experimental_order[:budget])
            predicted_top = set(predicted_order[:budget])
            topk_values.append(len(experimental_top & predicted_top) / budget)
            exact_values.append(float(experimental_top == predicted_top))
            top1_values.append(float(experimental_order[0] == predicted_order[0]))
            pairwise_values.append(
                random_pairwise_accuracy(experimental_order, predicted_order)
            )

            exp_ranks = np.arange(1, n_candidates + 1, dtype=float)
            pred_position = {item: rank + 1 for rank, item in enumerate(predicted_order)}
            pred_ranks = np.array(
                [pred_position[item] for item in experimental_order], dtype=float
            )
            spearman_values.append(float(spearmanr(exp_ranks, pred_ranks).statistic))

        rows.append(
            {
                "iteration": iteration + 1,
                "top_k_recovery": float(np.mean(topk_values)),
                "exact_top_k_set": float(np.mean(exact_values)),
                "top_1_correct": float(np.mean(top1_values)),
                "pairwise_ranking_accuracy": float(np.mean(pairwise_values)),
                "Spearman_rho": float(np.mean(spearman_values)),
            }
        )

    raw = pd.DataFrame(rows)
    observed_lookup = observed_summary.set_index("metric")["observed"].to_dict()
    summary_rows: list[dict[str, Any]] = []
    for metric in AGGREGATE_METRICS:
        lower, upper = percentile_interval(raw[metric])
        observed = float(observed_lookup[metric])
        empirical_p = float(
            (1 + np.sum(raw[metric].to_numpy(dtype=float) >= observed))
            / (iterations + 1)
        )
        summary_rows.append(
            {
                "metric": metric,
                "display_name": DISPLAY_NAMES[metric],
                "random_mean": float(raw[metric].mean()),
                "random_95CI_lower": lower,
                "random_95CI_upper": upper,
                "empirical_one_sided_p": empirical_p,
            }
        )
    return raw, pd.DataFrame(summary_rows)



def save_candidate_level_table(candidates: pd.DataFrame, path: Path) -> None:
    columns = [
        "group_key",
        "selected_uniprot",
        "target_name",
        "target_class",
        "affinity_type",
        "affinity_measurement_raw",
        "pdb_id",
        "experimental_pK",
        "predicted_pK",
        "experimental_rank",
        "predicted_rank",
        "absolute_rank_difference",
        "Selected by model for follow-up",
        "Experimental Top-k",
        "Application outcome",
        "protein_path",
        "ligand_path",
    ]
    available = [column for column in columns if column in candidates.columns]
    table = candidates[available].copy()
    table["pdb_id"] = table["pdb_id"].str.upper()
    table.to_csv(path, index=False, encoding="utf-8-sig")


def save_aggregate_table(
    aggregate: dict[str, Any],
    bootstrap_summary: pd.DataFrame,
    random_summary: pd.DataFrame,
    path: Path,
) -> pd.DataFrame:
    merged = bootstrap_summary.merge(
        random_summary,
        on=["metric", "display_name"],
        how="left",
    )
    merged.insert(0, "n_targets", aggregate["n_targets"])
    merged.insert(1, "n_complexes", aggregate["n_complexes"])
    merged.to_csv(path, index=False, encoding="utf-8-sig")
    return merged



def save_overall_comparison_figure(
    summary: pd.DataFrame,
    png_path: Path,
    svg_path: Path,
) -> None:
    plot_metrics = [
        "top_k_recovery",
        "exact_top_k_set",
        "top_1_correct",
        "pairwise_ranking_accuracy",
    ]
    plot_data = summary.set_index("metric").loc[plot_metrics].reset_index()
    labels = [
        "Top-2\nrecovery",
        "Exact\nTop-2",
        "Top-1\naccuracy",
        "Pairwise\naccuracy",
    ]
    x = np.arange(len(plot_metrics), dtype=float)
    offset = 0.13

    observed = plot_data["observed"].to_numpy(dtype=float)
    observed_lower = plot_data["bootstrap_95CI_lower"].to_numpy(dtype=float)
    observed_upper = plot_data["bootstrap_95CI_upper"].to_numpy(dtype=float)
    random_mean = plot_data["random_mean"].to_numpy(dtype=float)
    random_lower = plot_data["random_95CI_lower"].to_numpy(dtype=float)
    random_upper = plot_data["random_95CI_upper"].to_numpy(dtype=float)

    figure, axis = plt.subplots(figsize=(8.2, 5.5))
    axis.errorbar(
        x - offset,
        observed,
        yerr=np.vstack([observed - observed_lower, observed_upper - observed]),
        fmt="o",
        capsize=4,
        markersize=7,
        linewidth=1.5,
        label="GAMT-GINE",
    )
    axis.errorbar(
        x + offset,
        random_mean,
        yerr=np.vstack([random_mean - random_lower, random_upper - random_mean]),
        fmt="s",
        capsize=4,
        markersize=6,
        linewidth=1.5,
        label="Random ranking",
    )
    axis.set_xticks(x, labels)
    axis.set_ylim(0.0, 1.05)
    axis.set_ylabel("Performance")
    axis.grid(axis="y", linestyle="--", alpha=0.3)
    axis.legend(frameon=True)
    figure.tight_layout()
    figure.savefig(png_path, dpi=600, bbox_inches="tight")
    figure.savefig(svg_path, bbox_inches="tight")
    plt.close(figure)


def save_recovery_distribution_figure(
    target_metrics: pd.DataFrame,
    budget: int,
    png_path: Path,
    svg_path: Path,
) -> None:
    possible = [value / budget for value in range(budget + 1)]
    counts = Counter(target_metrics["top_k_recovery"].round(8).tolist())
    heights = [counts.get(round(value, 8), 0) for value in possible]
    labels = [f"{int(value * budget)}/{budget}" for value in possible]

    figure, axis = plt.subplots(figsize=(6.8, 5.2))
    bars = axis.bar(np.arange(len(possible)), heights, width=0.65)
    axis.set_xticks(np.arange(len(possible)), labels)
    axis.set_xlabel(f"Recovered experimental Top-{budget} candidates")
    axis.set_ylabel("Number of targets")
    axis.grid(axis="y", linestyle="--", alpha=0.3)
    for bar, height in zip(bars, heights):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            height + max(0.2, max(heights) * 0.015),
            str(height),
            ha="center",
            va="bottom",
            fontsize=10,
        )
    axis.set_ylim(0, max(heights) * 1.12 + 1)
    figure.tight_layout()
    figure.savefig(png_path, dpi=600, bbox_inches="tight")
    figure.savefig(svg_path, bbox_inches="tight")
    plt.close(figure)


def save_representative_rank_figure(
    candidates: pd.DataFrame,
    metrics: dict[str, Any],
    png_path: Path,
    svg_path: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(8.0, 6.2))
    x_positions = [0, 1]

    for _, row in candidates.sort_values("experimental_rank").iterrows():
        axis.plot(
            x_positions,
            [int(row["experimental_rank"]), int(row["predicted_rank"])],
            marker="o",
            linewidth=1.7,
        )
        pdb_id = row["pdb_id"].upper()
        axis.text(
            -0.04,
            int(row["experimental_rank"]),
            pdb_id,
            ha="right",
            va="center",
            fontsize=10,
        )
        axis.text(
            1.04,
            int(row["predicted_rank"]),
            pdb_id,
            ha="left",
            va="center",
            fontsize=10,
        )

    budget = int(metrics["followup_budget"])
    axis.axhline(budget + 0.5, linestyle="--", linewidth=1.3)
    axis.text(
        0.5,
        budget + 0.62,
        f"Follow-up cutoff: Top {budget}",
        ha="center",
        va="bottom",
        fontsize=10,
    )
    axis.set_xlim(-0.25, 1.25)
    axis.set_ylim(len(candidates) + 0.5, 0.5)
    axis.set_xticks([0, 1], ["Experimental rank", "Model-predicted priority"])
    axis.set_yticks(range(1, len(candidates) + 1))
    axis.set_ylabel("Affinity rank (1 = highest)")
    axis.grid(axis="y", linestyle="--", alpha=0.3)
    summary_text = (
        f"Top-{budget} recovery = {metrics['top_k_recovered_count']}/{budget}\n"
        f"Pairwise accuracy = {metrics['pairwise_correct']}/{metrics['pairwise_total']}\n"
        f"Shortlist reduction = {metrics['shortlist_reduction_fraction']:.0%}"
    )
    axis.text(
        0.5,
        0.97,
        summary_text,
        transform=axis.transAxes,
        ha="center",
        va="top",
        fontsize=10,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.88},
    )
    figure.tight_layout()
    figure.savefig(png_path, dpi=600, bbox_inches="tight")
    figure.savefig(svg_path, bbox_inches="tight")
    plt.close(figure)


def save_representative_scatter_figure(
    candidates: pd.DataFrame,
    metrics: dict[str, Any],
    png_path: Path,
    svg_path: Path,
) -> None:
    experimental = candidates["experimental_pK"].to_numpy(dtype=float)
    predicted = candidates["predicted_pK"].to_numpy(dtype=float)
    lower = float(min(experimental.min(), predicted.min()) - 0.5)
    upper = float(max(experimental.max(), predicted.max()) + 0.5)

    figure, axis = plt.subplots(figsize=(7.2, 6.2))
    axis.scatter(experimental, predicted, s=90, zorder=3)
    axis.plot(
        [lower, upper],
        [lower, upper],
        linestyle="--",
        linewidth=1.5,
        label="Perfect agreement",
        zorder=2,
    )
    for _, row in candidates.iterrows():
        axis.annotate(
            row["pdb_id"].upper(),
            (float(row["experimental_pK"]), float(row["predicted_pK"])),
            xytext=(7, 7),
            textcoords="offset points",
            fontsize=10,
        )
    axis.set_xlim(lower, upper)
    axis.set_ylim(lower, upper)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("Experimental pK")
    axis.set_ylabel("GAMT-GINE-predicted pK")
    axis.grid(linestyle="--", alpha=0.3)
    statistics_text = (
        f"N = {metrics['n_candidates']}\n"
        f"$R_p$ = {metrics['Pearson_Rp']:.3f}\n"
        f"Spearman $\\rho$ = {metrics['Spearman_rho']:.3f}\n"
        f"MAE = {metrics['MAE']:.3f}\n"
        f"RMSE = {metrics['RMSE']:.3f}"
    )
    axis.text(
        0.04,
        0.96,
        statistics_text,
        transform=axis.transAxes,
        va="top",
        ha="left",
        fontsize=10,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.88},
    )
    axis.legend(loc="lower right", frameon=True)
    figure.tight_layout()
    figure.savefig(png_path, dpi=600, bbox_inches="tight")
    figure.savefig(svg_path, bbox_inches="tight")
    plt.close(figure)



def metric_row(summary: pd.DataFrame, metric: str) -> pd.Series:
    match = summary[summary["metric"] == metric]
    if match.empty:
        raise KeyError(metric)
    return match.iloc[0]


def save_manuscript_files(
    args: argparse.Namespace,
    aggregate: dict[str, Any],
    comparison_summary: pd.DataFrame,
    representative_metrics: dict[str, Any],
    representative_audit_match: bool,
    output_dir: Path,
) -> None:
    topk = metric_row(comparison_summary, "top_k_recovery")
    exact = metric_row(comparison_summary, "exact_top_k_set")
    top1 = metric_row(comparison_summary, "top_1_correct")
    pairwise = metric_row(comparison_summary, "pairwise_ranking_accuracy")

    target_name = representative_metrics["target_name"] or representative_metrics["selected_uniprot"]
    target_short = (
        "PDE10A"
        if representative_metrics["selected_uniprot"] == AUDITED_REPRESENTATIVE_UNIPROT
        else target_name
    )
    audit_sentence = (
        "A post-selection audit confirmed that this group was PDE10A (UniProt Q9Y233)."
        if representative_audit_match
        else (
            "The selected representative did not match the previously audited PDE10A group; "
            "the analysis therefore reports the automatically selected target without relabeling it."
        )
    )

    results_text = (

        f"2.10. Multi-Target Retrospective Candidate Prioritization and a Representative Target Case Study\n"

        f"\n"

        f"To evaluate target-specific candidate prioritization across a broader set of biological targets, we analyzed {aggregate['n_targets']} eligible target groups comprising {aggregate['n_complexes']} protein–ligand complexes from the held-out CASF-2016 test set. Each group contained at least {args.min_complexes} structurally complete complexes, had a single unambiguous UniProt assignment, covered at least {args.min_pk_range} pK units, and contained a homogeneous Kd or Ki measurement type. Existing five-model ensemble predictions were used without retraining, fine-tuning, or target-specific parameter optimization.\n"

        f"\n"

        f"Under a simulated follow-up budget of {aggregate['followup_budget']} compounds per target, the macro-average Top-{aggregate['followup_budget']} recovery was {topk['observed']:.3f} (target-bootstrap 95% CI, {topk['bootstrap_95CI_lower']:.3f}–{topk['bootstrap_95CI_upper']:.3f}), compared with a random-ranking mean of {topk['random_mean']:.3f}. The predicted Top-{aggregate['followup_budget']} set exactly matched the experimentally strongest set for {aggregate['exact_top_k_targets']}/{aggregate['n_targets']} targets ({exact['observed']:.1%}; 95% CI, {exact['bootstrap_95CI_lower']:.1%}–{exact['bootstrap_95CI_upper']:.1%}), whereas the Top-1 compound was correctly identified for {aggregate['top_1_correct_targets']}/{aggregate['n_targets']} targets ({top1['observed']:.1%}; 95% CI, {top1['bootstrap_95CI_lower']:.1%}–{top1['bootstrap_95CI_upper']:.1%}). The macro-average pairwise ranking accuracy was {pairwise['observed']:.3f} (95% CI, {pairwise['bootstrap_95CI_lower']:.3f}–{pairwise['bootstrap_95CI_upper']:.3f}), compared with {pairwise['random_mean']:.3f} under random ranking. The mean immediate shortlist reduction was {aggregate['macro_shortlist_reduction']:.1%}.\n"

        f"\n"

        f"To provide a concrete target-specific illustration, the first eligible group in the predefined deterministic ranking was examined in detail. The representative group was {target_short} (UniProt {representative_metrics['selected_uniprot']}) and contained {representative_metrics['n_candidates']} complexes. {audit_sentence} GAMT-GINE recovered {representative_metrics['top_k_recovered_count']}/{representative_metrics['followup_budget']} experimentally strongest candidates within the predicted Top-{representative_metrics['followup_budget']} shortlist and correctly reproduced {representative_metrics['pairwise_correct']}/{representative_metrics['pairwise_total']} pairwise affinity relationships. Top-1 correctness was {representative_metrics['top_1_correct']}. The predicted pK range ({representative_metrics['predicted_pK_range']:.3f}) was narrower than the experimental range ({representative_metrics['experimental_pK_range']:.3f}), indicating reduced sensitivity to affinity extremes.\n"

        f"\n"

        f"These results support the potential use of GAMT-GINE as a preliminary candidate-prioritization tool for focusing downstream biochemical evaluation across multiple targets. However, the analysis remains retrospective and is based on existing CASF-2016 benchmark complexes; it does not constitute prospective screening, temporally external validation, or new wet-laboratory validation.\n"

    )
    methods_text = (
        f"3.9. Multi-Target Retrospective Candidate-Prioritization Analysis\n"
        f"\n"
        f"The existing five-model ensemble predictions for all {args.expected_n} CASF-2016 complexes were analyzed without model retraining, fine-tuning, or additional parameter optimization. Target identities were obtained from chain-resolved RCSB Protein Data Bank and UniProt annotations, and complexes were grouped by the UniProt accession of the ligand-contacting protein chain. Affinity measurement types were retrieved from the PDBbind v2020.R1 general index. The main analysis included only target groups containing at least {args.min_complexes} structurally complete complexes, a single unambiguous UniProt assignment, an experimental pK range of at least {args.min_pk_range} units, and a homogeneous Kd or Ki measurement type. Groups containing IC50 values, mixed affinity types, unresolved target assignments, or incomplete structures were excluded from the main analysis.\n"
        f"\n"
        f"Within each eligible target group, compounds were ranked in descending order of GAMT-GINE-predicted pK. A follow-up budget of {aggregate['followup_budget']} compounds per target was used to simulate limited biochemical-testing capacity. Top-{aggregate['followup_budget']} recovery was defined as the proportion of the experimentally strongest {aggregate['followup_budget']} compounds retained in the predicted Top-{aggregate['followup_budget']} shortlist. Exact Top-{aggregate['followup_budget']} recovery indicated complete agreement between the predicted and experimental Top-{aggregate['followup_budget']} sets. Top-1 accuracy represented correct identification of the experimentally strongest compound. Pairwise ranking accuracy was defined as the proportion of evaluable compound pairs for which predicted and experimental affinity orderings agreed; pairs with identical experimental pK values were excluded from this denominator.\n"
        f"\n"
        f"Target-level metrics were macro-averaged so that each target contributed equally. Uncertainty was estimated by {args.bootstrap_iterations} bootstrap resamples at the target-group level. A random-ranking baseline was generated by independently permuting the candidate order within each target group for {args.random_iterations} iterations while preserving the group sizes and follow-up budget. The random baseline was summarized by its simulation mean and central 95% interval. Target-specific Pearson and Spearman correlations, MAE, and RMSE were calculated as secondary descriptive measures because each target group contained relatively few complexes.\n"
    )
    reviewer_response = (
        f"Response: We thank the reviewer for recommending a biologically interpretable application analysis. In response, we expanded the original single-target illustration into a multi-target retrospective candidate-prioritization analysis using the held-out CASF-2016 test set.\n"
        f"\n"
        f"The expanded analysis included {aggregate['n_targets']} target groups and {aggregate['n_complexes']} protein–ligand complexes. Eligible groups were defined using criteria independent of model performance: at least {args.min_complexes} structurally complete complexes, a single unambiguous UniProt assignment, an experimental affinity range of at least {args.min_pk_range} pK units, and a homogeneous Kd or Ki measurement type. Existing five-model ensemble predictions were used without retraining, fine-tuning, or target-specific parameter optimization.\n"
        f"\n"
        f"Under a simulated follow-up budget of {aggregate['followup_budget']} compounds per target, the macro-average Top-{aggregate['followup_budget']} recovery was {topk['observed']:.3f} (target-bootstrap 95% CI, {topk['bootstrap_95CI_lower']:.3f}–{topk['bootstrap_95CI_upper']:.3f}), compared with {topk['random_mean']:.3f} under random ranking. Exact recovery of the experimental Top-{aggregate['followup_budget']} set was obtained for {aggregate['exact_top_k_targets']}/{aggregate['n_targets']} targets, and the experimentally strongest compound was ranked first for {aggregate['top_1_correct_targets']}/{aggregate['n_targets']} targets. The macro-average pairwise ranking accuracy was {pairwise['observed']:.3f}, compared with {pairwise['random_mean']:.3f} for the random baseline. Target-level bootstrap confidence intervals and a within-target random-permutation baseline were added to quantify uncertainty and provide an interpretable reference.\n"
        f"\n"
        f"The automatically top-ranked eligible target was also retained as a detailed representative case. This group corresponded to {target_short} (UniProt {representative_metrics['selected_uniprot']}) and contained {representative_metrics['n_candidates']} complexes. GAMT-GINE retained {representative_metrics['top_k_recovered_count']}/{representative_metrics['followup_budget']} experimentally strongest candidates and reproduced {representative_metrics['pairwise_correct']}/{representative_metrics['pairwise_total']} pairwise affinity relationships, while the narrower predicted affinity range was reported as a limitation.\n"
        f"\n"
        f"We have explicitly described this analysis as retrospective. It illustrates a potential use of GAMT-GINE for preliminary candidate prioritization but does not constitute prospective screening, temporally external validation, or independent wet-laboratory confirmation. The corresponding methods, aggregate results, representative case study, figures, tables, and supplementary target-level results have been added to Sections 2.10 and 3.9 of the revised manuscript (Page XX, Lines XX–XX; Figure X; Table X; Table Sx).\n"
    )
    figure_captions = (
        f"Figure X. Multi-target retrospective candidate-prioritization performance of GAMT-GINE. (A) Macro-average Top-{aggregate['followup_budget']} recovery, exact Top-{aggregate['followup_budget']} rate, Top-1 accuracy, and pairwise ranking accuracy compared with a within-target random-ranking baseline. Error bars for GAMT-GINE indicate target-level bootstrap 95% confidence intervals; error bars for the random baseline indicate central 95% simulation intervals. (B) Distribution of the number of experimentally strongest Top-{aggregate['followup_budget']} candidates recovered across eligible target groups.\n"
        f"\n"
        f"Figure Y. Detailed retrospective prioritization for the automatically selected representative target, {target_short} (UniProt {representative_metrics['selected_uniprot']}). (A) Experimental affinity ranks and model-predicted priorities. The horizontal dashed line indicates the simulated Top-{representative_metrics['followup_budget']} follow-up cutoff. (B) Experimental and GAMT-GINE-predicted pK values; the diagonal dashed line indicates perfect numerical agreement.\n"
    )
    table_captions = (
        f"Table X. Aggregate multi-target retrospective candidate-prioritization performance of GAMT-GINE across {aggregate['n_targets']} eligible target groups ({aggregate['n_complexes']} complexes), including target-bootstrap 95% confidence intervals and within-target random-ranking baselines.\n"
        f"\n"
        f"Table Sx. Target-level retrospective candidate-prioritization results, including target identity, affinity type, candidate count, predicted and experimental Top-{aggregate['followup_budget']} sets, Top-{aggregate['followup_budget']} recovery, Top-1 correctness, pairwise ranking accuracy, rank correlation, and prediction-error metrics.\n"
    )
    output_files = {
        "11_manuscript_results.txt": results_text,
        "12_manuscript_methods.txt": methods_text,
        "13_reviewer_response.txt": reviewer_response,
        "14_figure_captions.txt": figure_captions,
        "15_table_captions.txt": table_captions,
    }
    for filename, text in output_files.items():
        (output_dir / filename).write_text(text, encoding="utf-8")


def save_audit(
    args: argparse.Namespace,
    annotation_path: Path,
    affinity_index_path: Path,
    target_summary: pd.DataFrame,
    eligible_summary: pd.DataFrame,
    aggregate: dict[str, Any],
    representative_metrics: dict[str, Any],
    representative_audit_match: bool,
) -> None:
    excluded_mixed = int(
        (target_summary["basic_eligible"] & ~target_summary["homogeneous_kd_or_ki"]).sum()
    )
    lines = [
        "GAMT-GINE multi-target candidate-prioritization audit",
        "=" * 76,
        f"Prediction file: {args.predictions}",
        f"Target annotation file: {annotation_path}",
        f"Affinity index file: {affinity_index_path}",
        f"CASF-2016 directory: {args.casf_dir}",
        f"Expected CASF-2016 rows: {args.expected_n}",
        "",
        "Eligibility criteria",
        "-" * 44,
        f"Minimum complexes: {args.min_complexes}",
        f"Minimum experimental pK range: {args.min_pk_range}",
        "Complete protein and ligand structures: required",
        "Single unambiguous UniProt accession: required",
        "Homogeneous affinity type: Kd or Ki only",
        "IC50, mixed, and unknown affinity types: excluded",
        "Model performance used for eligibility: no",
        "",
        "Dataset accounting",
        "-" * 44,
        f"All target groups: {len(target_summary)}",
        f"Basic eligible before affinity-type filtering: {int(target_summary['basic_eligible'].sum())}",
        f"Excluded for mixed/non-Kd/Ki affinity type: {excluded_mixed}",
        f"Main-analysis target groups: {len(eligible_summary)}",
        f"Main-analysis complexes: {aggregate['n_complexes']}",
        "",
        "Statistical design",
        "-" * 44,
        f"Follow-up budget per target: Top {args.followup_budget}",
        f"Target bootstrap iterations: {args.bootstrap_iterations}",
        f"Random-ranking iterations: {args.random_iterations}",
        f"Random seed: {args.seed}",
        "Resampling unit: target group",
        "",
        "Aggregate observed results",
        "-" * 44,
        f"Macro Top-2 recovery: {aggregate['macro_top_k_recovery']:.6f}",
        f"Exact Top-2 rate: {aggregate['exact_top_k_rate']:.6f}",
        f"Top-1 accuracy: {aggregate['top_1_accuracy']:.6f}",
        f"Macro pairwise accuracy: {aggregate['macro_pairwise_accuracy']:.6f}",
        f"Macro Spearman rho: {aggregate['macro_spearman_rho']:.6f}",
        f"Mean shortlist reduction: {aggregate['macro_shortlist_reduction']:.6f}",
        "",
        "Representative target",
        "-" * 44,
        f"Selection mode: automatic first eligible group by pK range, group size, and identifier",
        f"Target: {representative_metrics['target_name']}",
        f"UniProt: {representative_metrics['selected_uniprot']}",
        f"Audited expected UniProt: {AUDITED_REPRESENTATIVE_UNIPROT}",
        f"Audit match: {representative_audit_match}",
        f"Candidates: {representative_metrics['n_candidates']}",
        f"Top-2 recovery: {representative_metrics['top_k_recovery']:.6f}",
        f"Top-1 correct: {representative_metrics['top_1_correct']}",
        f"Pairwise accuracy: {representative_metrics['pairwise_ranking_accuracy']:.6f}",
        "",
        "Interpretation boundary",
        "-" * 44,
        "This is a retrospective multi-target application analysis using CASF-2016.",
        "It is not prospective screening, temporally external validation,",
        "or independent wet-laboratory confirmation.",
    ]
    (args.output_dir / "16_analysis_audit.txt").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )



def parse_args() -> argparse.Namespace:
    default_project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Multi-target retrospective candidate prioritization using GAMT-GINE"
    )
    parser.add_argument("--project-root", type=Path, default=default_project_root)
    parser.add_argument("--predictions", type=Path, default=None)
    parser.add_argument("--annotations", type=Path, default=None)
    parser.add_argument("--affinity-index", type=Path, default=None)
    parser.add_argument("--casf-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--expected-n", type=int, default=EXPECTED_CASF2016_N)
    parser.add_argument("--min-complexes", type=int, default=DEFAULT_MIN_COMPLEXES)
    parser.add_argument("--min-pk-range", type=float, default=DEFAULT_MIN_PK_RANGE)
    parser.add_argument("--followup-budget", type=int, default=DEFAULT_FOLLOWUP_BUDGET)
    parser.add_argument(
        "--bootstrap-iterations",
        type=int,
        default=DEFAULT_BOOTSTRAP_ITERATIONS,
    )
    parser.add_argument(
        "--random-iterations",
        type=int,
        default=DEFAULT_RANDOM_ITERATIONS,
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--skip-structure-check",
        action="store_true",
        help="For debugging only; do not use this option for the final manuscript analysis.",
    )

    args = parser.parse_args()
    args.project_root = args.project_root.resolve()
    args.predictions = (
        args.predictions.resolve()
        if args.predictions is not None
        else args.project_root / "results" / "CASF2016_gen_predictions.csv"
    )
    args.casf_dir = (
        args.casf_dir.resolve()
        if args.casf_dir is not None
        else args.project_root / "dataset" / "coreset_CASF-2016"
    )
    args.output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else args.project_root / "results" / "multitarget_candidate_prioritization"
    )
    args.annotations = args.annotations.resolve() if args.annotations else None
    args.affinity_index = args.affinity_index.resolve() if args.affinity_index else None
    return args



def main() -> int:
    args = parse_args()
    if args.min_complexes < 2:
        raise ValueError("--min-complexes must be at least 2.")
    if args.min_pk_range < 0:
        raise ValueError("--min-pk-range must be non-negative.")
    if args.followup_budget < 1:
        raise ValueError("--followup-budget must be at least 1.")
    if args.bootstrap_iterations < 100:
        raise ValueError("--bootstrap-iterations should be at least 100.")
    if args.random_iterations < 100:
        raise ValueError("--random-iterations should be at least 100.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    annotation_path = resolve_annotation_file(args.project_root, args.annotations)
    affinity_index_path = resolve_affinity_index(args.project_root, args.affinity_index)

    print("=" * 76)
    print("GAMT-GINE: multi-target retrospective candidate prioritization")
    print("=" * 76)
    print(f"Project root   : {args.project_root}")
    print(f"Predictions    : {args.predictions}")
    print(f"Annotations    : {annotation_path}")
    print(f"Affinity index : {affinity_index_path}")
    print(f"CASF-2016      : {args.casf_dir}")
    print(f"Output         : {args.output_dir}")
    print(f"Follow-up      : Top {args.followup_budget} per target")
    print(f"Bootstrap      : {args.bootstrap_iterations}")
    print(f"Random baseline: {args.random_iterations}")
    print("")

    predictions = load_predictions(args.predictions, args.expected_n)
    annotations = load_target_annotations(annotation_path)
    affinity_annotations = load_affinity_annotations(affinity_index_path)

    all_complexes = predictions.merge(
        annotations,
        on="pdb_id",
        how="left",
        validate="one_to_one",
    ).merge(
        affinity_annotations,
        on="pdb_id",
        how="left",
        validate="one_to_one",
    )

    defaults = {
        "selected_uniprot": "",
        "target_name": "",
        "target_class": "",
        "annotation_review_flag": False,
        "affinity_type": "Unknown",
        "affinity_relation": "",
        "affinity_value_raw": "",
        "affinity_measurement_raw": "",
    }
    for column, default in defaults.items():
        all_complexes[column] = all_complexes[column].fillna(default)

    matched_targets = int(
        ((all_complexes["selected_uniprot"] != "") | (all_complexes["target_name"] != "")).sum()
    )
    matched_affinity = int((all_complexes["affinity_type"] != "Unknown").sum())
    print(f"Merged target annotations : {matched_targets}/{len(all_complexes)}")
    print(f"Matched affinity types    : {matched_affinity}/{len(all_complexes)}")
    print("Checking CASF-2016 structure files...")

    all_complexes = add_structure_status(
        all_complexes,
        args.casf_dir,
        args.skip_structure_check,
    )
    all_complexes = add_group_fields(all_complexes)

    target_summary = build_target_group_summary(
        all_complexes,
        args.min_complexes,
        args.min_pk_range,
        args.followup_budget,
    )
    eligible_summary = target_summary[
        target_summary["main_analysis_eligible"]
    ].copy()

    if eligible_summary.empty:
        raise RuntimeError(
            "No target group simultaneously satisfies the requirements for structural completeness, sample size, pK range, a single UniProt assignment, and homogeneous Kd/Ki measurements."
        )

    target_summary.to_csv(
        args.output_dir / "01_all_target_groups.csv",
        index=False,
        encoding="utf-8-sig",
    )
    eligible_summary.to_csv(
        args.output_dir / "02_eligible_homogeneous_target_groups.csv",
        index=False,
        encoding="utf-8-sig",
    )
    all_complexes.to_csv(
        args.output_dir / "03_all_complexes_with_annotations.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(f"All target groups          : {len(target_summary)}")
    print(f"Basic eligible groups      : {int(target_summary['basic_eligible'].sum())}")
    print(f"Main-analysis target groups: {len(eligible_summary)}")
    print("Running multi-target candidate-prioritization analysis...")

    candidates, pairwise_audit, target_metrics = evaluate_all_targets(
        all_complexes,
        eligible_summary,
        args.followup_budget,
    )
    aggregate = aggregate_observed_metrics(target_metrics, candidates)

    print("Running target-level bootstrap...")
    bootstrap_raw, bootstrap_summary = bootstrap_target_metrics(
        target_metrics,
        args.bootstrap_iterations,
        args.seed,
    )
    print("Simulating the random-ranking baseline...")
    random_raw, random_summary = simulate_random_baseline(
        candidates,
        bootstrap_summary,
        args.followup_budget,
        args.random_iterations,
        args.seed + 1,
    )
    comparison_summary = bootstrap_summary.merge(
        random_summary,
        on=["metric", "display_name"],
        how="left",
    )

    target_metrics.to_csv(
        args.output_dir / "04_per_target_prioritization_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    save_candidate_level_table(
        candidates,
        args.output_dir / "05_candidate_level_prioritization.csv",
    )
    pairwise_audit.to_csv(
        args.output_dir / "06_pairwise_ranking_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )
    comparison_table = save_aggregate_table(
        aggregate,
        bootstrap_summary,
        random_summary,
        args.output_dir / "07_aggregate_performance_vs_random.csv",
    )
    bootstrap_raw.to_csv(
        args.output_dir / "08_target_bootstrap_iterations.csv",
        index=False,
        encoding="utf-8-sig",
    )
    random_raw.to_csv(
        args.output_dir / "09_random_baseline_iterations.csv",
        index=False,
        encoding="utf-8-sig",
    )
    (args.output_dir / "10_aggregate_metrics.json").write_text(
        json.dumps(json_safe(aggregate), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    save_overall_comparison_figure(
        comparison_table,
        args.output_dir / "11_multitarget_performance_vs_random.png",
        args.output_dir / "11_multitarget_performance_vs_random.svg",
    )
    save_recovery_distribution_figure(
        target_metrics,
        args.followup_budget,
        args.output_dir / "12_topk_recovery_distribution.png",
        args.output_dir / "12_topk_recovery_distribution.svg",
    )

    representative_summary = eligible_summary.sort_values(
        "deterministic_selection_rank"
    ).iloc[0]
    representative_group_key = representative_summary["group_key"]
    representative_candidates = candidates[
        candidates["group_key"] == representative_group_key
    ].copy()
    representative_metrics = target_metrics[
        target_metrics["group_key"] == representative_group_key
    ].iloc[0].to_dict()
    representative_audit_match = (
        clean_text(representative_metrics["selected_uniprot"]).upper()
        == AUDITED_REPRESENTATIVE_UNIPROT
    )

    representative_candidates.to_csv(
        args.output_dir / "13_representative_target_candidates.csv",
        index=False,
        encoding="utf-8-sig",
    )
    save_representative_rank_figure(
        representative_candidates,
        representative_metrics,
        args.output_dir / "14_representative_rank_comparison.png",
        args.output_dir / "14_representative_rank_comparison.svg",
    )
    save_representative_scatter_figure(
        representative_candidates,
        representative_metrics,
        args.output_dir / "15_representative_affinity_scatter.png",
        args.output_dir / "15_representative_affinity_scatter.svg",
    )

    save_manuscript_files(
        args,
        aggregate,
        comparison_table,
        representative_metrics,
        representative_audit_match,
        args.output_dir,
    )
    save_audit(
        args,
        annotation_path,
        affinity_index_path,
        target_summary,
        eligible_summary,
        aggregate,
        representative_metrics,
        representative_audit_match,
    )

    topk_row = metric_row(comparison_table, "top_k_recovery")
    exact_row = metric_row(comparison_table, "exact_top_k_set")
    top1_row = metric_row(comparison_table, "top_1_correct")
    pairwise_row = metric_row(comparison_table, "pairwise_ranking_accuracy")

    print("")
    print("Analysis completed.")
    print("-" * 76)
    print(f"Eligible targets   : {aggregate['n_targets']}")
    print(f"Eligible complexes : {aggregate['n_complexes']}")
    print(
        f"Macro Top-{args.followup_budget} recovery: "
        f"{topk_row['observed']:.3f} "
        f"(95% CI {topk_row['bootstrap_95CI_lower']:.3f}–"
        f"{topk_row['bootstrap_95CI_upper']:.3f}; "
        f"random {topk_row['random_mean']:.3f})"
    )
    print(
        f"Exact Top-{args.followup_budget} rate   : "
        f"{exact_row['observed']:.3f} "
        f"({aggregate['exact_top_k_targets']}/{aggregate['n_targets']})"
    )
    print(
        f"Top-1 accuracy     : {top1_row['observed']:.3f} "
        f"({aggregate['top_1_correct_targets']}/{aggregate['n_targets']})"
    )
    print(
        f"Macro pairwise acc.: {pairwise_row['observed']:.3f} "
        f"(random {pairwise_row['random_mean']:.3f})"
    )
    print(
        f"Representative     : {representative_metrics['target_name']} "
        f"({representative_metrics['selected_uniprot']})"
    )
    print(f"PDE10A audit match : {representative_audit_match}")
    print(f"Output folder      : {args.output_dir}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        print("")
        print("=" * 76, file=sys.stderr)
        print(f"ERROR: {error}", file=sys.stderr)
        print("=" * 76, file=sys.stderr)
        sys.exit(1)
