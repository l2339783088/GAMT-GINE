#!/usr/bin/env python
from __future__ import annotations

import ast
import csv
import hashlib
import sys
from pathlib import Path
from typing import Dict, Iterable, List

ROOT = Path(__file__).resolve().parent


REQUIRED_FILES = [
    "README.md",
    "LICENSE",
    "requirements.txt",
    "requirements-full.txt",
    "python-version.txt",
    "environment-summary.txt",
    "configs/experiment_manifest.yaml",
    "docs/DATA_LAYOUT.md",
    "docs/ENVIRONMENT.md",
    "docs/REPRODUCIBILITY.md",
    "docs/EXPERIMENT_MATRIX.md",
    "docs/MULTITARGET_CASE_STUDY.md",
    "analysis/multitarget_candidate_prioritization.py",
    "reproduce.py",
    "results/CASF2013_predictions.csv",
    "results/CASF2016_gen_predictions.csv",
    "results/multitarget_candidate_prioritization/07_aggregate_performance_vs_random.csv",
    "results/multitarget_candidate_prioritization/10_aggregate_metrics.json",
]


def read_ids(path: Path) -> List[str]:
    return [
        line.strip().lower()
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines()
        if line.strip()
    ]


def check_list(path: Path, expected: int) -> List[str]:
    ids = read_ids(path)
    assert len(ids) == expected, f"{path}: expected {expected}, found {len(ids)}"
    assert len(set(ids)) == len(ids), f"{path}: duplicate IDs detected"
    print(f"[OK] {path.relative_to(ROOT)}: {len(ids)} unique IDs")
    return ids


def check_required_files() -> None:
    missing = [name for name in REQUIRED_FILES if not (ROOT / name).is_file()]
    assert not missing, "Missing required release files: " + ", ".join(missing)
    print(f"[OK] Required release files: {len(REQUIRED_FILES)} present")


def check_prediction_csv(path: Path, expected: int) -> None:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == expected, f"{path}: expected {expected} rows, found {len(rows)}"
    ids = [row.get("PDB_ID", "").strip().lower() for row in rows]
    assert all(ids), f"{path}: missing PDB_ID values"
    assert len(set(ids)) == len(ids), f"{path}: duplicate PDB_ID values"
    for field in ("Experimental_pK", "Predicted_pK"):
        assert all(row.get(field, "").strip() for row in rows), f"{path}: missing {field} values"
    print(f"[OK] {path.relative_to(ROOT)}: {len(rows)} prediction rows")


def check_python39_syntax(paths: Iterable[Path]) -> None:
    path_list = list(paths)
    for path in path_list:
        source = path.read_text(encoding="utf-8", errors="strict")
        ast.parse(source, filename=str(path), feature_version=(3, 9))
    print(f"[OK] Python 3.9 syntax: {len(path_list)} scripts")


def check_no_private_absolute_paths() -> None:
    markers = ("c:\\users\\", "c:/users/", "d:\\users\\", "d:/users/")
    scanned = 0
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {".md", ".txt", ".csv", ".json", ".yaml", ".yml"}:
            continue
        if path.name == "CHECKSUMS.sha256":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").lower()
        scanned += 1
        assert not any(marker in text for marker in markers), (
            f"Potential private absolute Windows path found in {path.relative_to(ROOT)}"
        )
    print(f"[OK] No private absolute Windows user paths in {scanned} text/data files")


def check_checksum_manifest() -> None:
    manifest = ROOT / "CHECKSUMS.sha256"
    if not manifest.exists():
        print("[SKIP] CHECKSUMS.sha256 not found")
        return
    entries: Dict[str, str] = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split("  ", 1)
        entries[rel] = digest
    for rel, expected in entries.items():
        path = ROOT / rel
        assert path.is_file(), f"Checksum target missing: {rel}"
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        assert actual == expected, f"Checksum mismatch: {rel}"
    print(f"[OK] SHA-256 manifest: {len(entries)} files")


def main() -> None:
    check_required_files()

    split_dir = ROOT / "processed_data" / "splits"
    train_2013 = check_list(split_dir / "train_baseline_2016.txt", 12795)
    test_2013 = check_list(split_dir / "test_baseline_2013.txt", 195)
    train_2016 = check_list(split_dir / "train_generalization_2020.txt", 18752)
    test_2016 = check_list(split_dir / "test_generalization_2016.txt", 285)

    assert not (set(train_2013) & set(test_2013)), "CASF-2013 train/test overlap"
    assert not (set(train_2016) & set(test_2016)), "CASF-2016 train/test overlap"
    print("[OK] Main train/test overlap checks")

    similarity_dir = split_dir / "similarity_experiments"
    for ratio in (0, 10, 20, 30, 40, 50):
        ids = check_list(similarity_dir / f"train_sim_{ratio}pct.txt", 2600)
        assert set(ids) <= set(train_2016), f"{ratio}% list contains non-training IDs"
        assert not (set(ids) & set(test_2016)), f"{ratio}% list overlaps CASF-2016"
    print("[OK] Similarity subset membership and leakage checks")

    assert len(list((ROOT / "weights").glob("best_model_fold_*.pth"))) == 5
    assert len(list((ROOT / "weights_gen").glob("best_model_fold_*.pth"))) == 5
    assert len(list((ROOT / "saved_models" / "similarity_5fold").glob("*.pth"))) == 30
    print("[OK] Expected checkpoint counts: 5 + 5 + 30")

    check_prediction_csv(ROOT / "results" / "CASF2013_predictions.csv", 195)
    check_prediction_csv(ROOT / "results" / "CASF2016_gen_predictions.csv", 285)

    python_files = sorted(ROOT.rglob("*.py"))
    check_python39_syntax(python_files)
    check_no_private_absolute_paths()

    try:
        import torch
        from model import GeometryAwareGNN

        model = GeometryAwareGNN()
        expected = model.state_dict()
        for directory in (ROOT / "weights", ROOT / "weights_gen"):
            for path in sorted(directory.glob("best_model_fold_*.pth")):
                state = torch.load(path, map_location="cpu", weights_only=True)
                assert set(state) == set(expected), f"Checkpoint key mismatch: {path}"
                for key, tensor in expected.items():
                    assert tuple(state[key].shape) == tuple(tensor.shape), (
                        f"Shape mismatch in {path.name}: {key}"
                    )
        print("[OK] Main checkpoints are compatible with model.py")
    except ImportError as error:
        print(f"[SKIP] Checkpoint loading unavailable: {error}")

    check_checksum_manifest()
    print("\nRelease verification completed successfully.")


if __name__ == "__main__":
    main()
