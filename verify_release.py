#!/usr/bin/env python
from __future__ import annotations

import ast
import hashlib
import sys
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parent


def read_ids(path: Path) -> list[str]:
    return [
        line.strip().lower()
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines()
        if line.strip()
    ]


def check_list(path: Path, expected: int) -> list[str]:
    ids = read_ids(path)
    assert len(ids) == expected, f"{path}: expected {expected}, found {len(ids)}"
    assert len(set(ids)) == len(ids), f"{path}: duplicate IDs detected"
    print(f"[OK] {path.relative_to(ROOT)}: {len(ids)} unique IDs")
    return ids


def check_python39_syntax(paths: Iterable[Path]) -> None:
    for path in paths:
        source = path.read_text(encoding="utf-8", errors="strict")
        ast.parse(source, filename=str(path), feature_version=(3, 9))
    print(f"[OK] Python 3.9 syntax: {len(list(paths))} scripts")


def main() -> None:
    split_dir = ROOT / "processed_data" / "splits"
    train_2013 = check_list(split_dir / "train_baseline_2016.txt", 12795)
    test_2013 = check_list(split_dir / "test_baseline_2013.txt", 195)
    train_2016 = check_list(split_dir / "train_generalization_2020.txt", 18752)
    test_2016 = check_list(split_dir / "test_generalization_2016.txt", 285)

    assert not (set(train_2013) & set(test_2013)), "CASF-2013 train/test overlap"
    assert not (set(train_2016) & set(test_2016)), "CASF-2016 train/test overlap"
    print("[OK] Baseline train/test overlap checks")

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

    python_files = sorted(ROOT.glob("*.py"))
    for path in python_files:
        source = path.read_text(encoding="utf-8", errors="strict")
        ast.parse(source, filename=str(path), feature_version=(3, 9))
    print(f"[OK] Python 3.9 syntax: {len(python_files)} scripts")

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

    print("\nRelease verification completed successfully.")


if __name__ == "__main__":
    main()
