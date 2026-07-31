#!/usr/bin/env python
"""Extract protein PDB files required for the US-align similarity analysis.

Raw PDBbind structures are not included in this repository. By default, the
script reads the published split lists and a local PDBbind v2020.R1 directory.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parent


def read_ids(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}")
    return [
        line.strip().lower()
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines()
        if line.strip()
    ]


def copy_proteins(ids: Iterable[str], raw_data_dir: Path, target_dir: Path) -> tuple[int, list[str]]:
    target_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    missing: list[str] = []
    for pdb_id in ids:
        source = raw_data_dir / pdb_id / f"{pdb_id}_protein.pdb"
        destination = target_dir / f"{pdb_id}_protein.pdb"
        if source.exists():
            shutil.copy2(source, destination)
            copied += 1
        else:
            missing.append(pdb_id)
    return copied, missing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=ROOT / "processed_data" / "splits",
    )
    parser.add_argument(
        "--raw-data-dir",
        type=Path,
        default=ROOT / "dataset" / "P-L_v2020.R1",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "TM_align_data",
    )
    args = parser.parse_args()

    jobs = [
        ("test_generalization_2016.txt", "casf_2016_proteins"),
        ("train_generalization_2020.txt", "v2020_train_proteins"),
    ]
    total_missing: list[str] = []
    for split_name, output_name in jobs:
        ids = read_ids(args.splits_dir / split_name)
        copied, missing = copy_proteins(
            ids,
            args.raw_data_dir,
            args.output_dir / output_name,
        )
        print(f"{split_name}: copied {copied}/{len(ids)} protein files")
        total_missing.extend(missing)

    if total_missing:
        preview = ", ".join(total_missing[:20])
        raise FileNotFoundError(
            f"{len(total_missing)} source protein files were missing. Examples: {preview}"
        )
    print("Extraction completed successfully.")


if __name__ == "__main__":
    main()
