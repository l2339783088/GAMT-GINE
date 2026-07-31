#!/usr/bin/env python
"""Calculate each training protein's maximum TM-score against CASF-2016.

Download or compile US-align separately, then provide the executable using
``--usalign``. Existing rows in the output CSV are retained, allowing the
calculation to resume after interruption.
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
TM_SCORE_PATTERN = re.compile(r"^TM-score=\s*([0-9]*\.?[0-9]+)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--usalign", type=Path, required=True)
    parser.add_argument(
        "--train-dir",
        type=Path,
        default=ROOT / "TM_align_data" / "v2020_train_proteins",
    )
    parser.add_argument(
        "--test-dir",
        type=Path,
        default=ROOT / "TM_align_data" / "casf_2016_proteins",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=ROOT / "tm_score_results.csv",
    )
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


def startup_info():
    if os.name != "nt":
        return None
    info = subprocess.STARTUPINFO()
    info.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    return info


def max_tm_score(task: Tuple[str, str, List[str], float]) -> Tuple[str, float, str]:
    usalign, train_path, test_paths, threshold = task
    maximum = 0.0
    for test_path in test_paths:
        result = subprocess.run(
            [usalign, train_path, test_path],
            capture_output=True,
            text=True,
            startupinfo=startup_info(),
            check=False,
        )
        for line in result.stdout.splitlines():
            match = TM_SCORE_PATTERN.match(line.strip())
            if match:
                maximum = max(maximum, float(match.group(1)))
    pdb_id = Path(train_path).name[:4].lower()
    label = "Similar" if maximum > threshold else "Dissimilar"
    return pdb_id, maximum, label


def load_existing(path: Path) -> Dict[str, Tuple[str, float, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return {}
    rows: Dict[str, Tuple[str, float, str]] = {}
    with path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                pdb_id = row["PDB_ID"].strip().lower()
                rows[pdb_id] = (
                    pdb_id,
                    float(row["Max_TM_Score"]),
                    row["Pool_Label"].strip(),
                )
            except (KeyError, TypeError, ValueError):
                continue
    return rows


def write_rows(path: Path, rows: Iterable[Tuple[str, float, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["PDB_ID", "Max_TM_Score", "Pool_Label"])
        writer.writerows(sorted(rows, key=lambda item: item[0]))


def main() -> None:
    args = parse_args()
    for path, description in [
        (args.usalign, "US-align executable"),
        (args.train_dir, "training-protein directory"),
        (args.test_dir, "test-protein directory"),
    ]:
        if not path.exists():
            raise FileNotFoundError(f"{description} not found: {path}")

    train_paths = sorted(args.train_dir.glob("*.pdb"))
    test_paths = [str(path) for path in sorted(args.test_dir.glob("*.pdb"))]
    if not train_paths or not test_paths:
        raise RuntimeError("The training or test protein directory is empty.")

    completed = load_existing(args.output_csv)
    pending = [path for path in train_paths if path.name[:4].lower() not in completed]
    print(
        f"Training proteins: {len(train_paths)} | completed: {len(completed)} | "
        f"pending: {len(pending)}"
    )

    tasks = [
        (str(args.usalign), str(train_path), test_paths, args.threshold)
        for train_path in pending
    ]
    if tasks:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(max_tm_score, task) for task in tasks]
            for future in tqdm(as_completed(futures), total=len(futures), desc="US-align"):
                row = future.result()
                completed[row[0]] = row
                # Persist after every completed protein to support safe resume.
                write_rows(args.output_csv, completed.values())

    write_rows(args.output_csv, completed.values())
    print(f"Results saved to: {args.output_csv}")


if __name__ == "__main__":
    main()
