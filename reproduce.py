#!/usr/bin/env python
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable


def run_script(script: str, extra: Optional[List[str]] = None) -> None:
    command = [PYTHON, str(ROOT / script)]
    if extra:
        command.extend(extra)
    print("\n$ " + " ".join(command))
    subprocess.run(command, cwd=ROOT, check=True)


def require_graphs() -> None:
    graph_dir = ROOT / "processed_data" / "graphs"
    if not graph_dir.exists() or not any(graph_dir.glob("*.pt")):
        raise SystemExit(
            "Generated graph files were not found in processed_data/graphs/.\n"
            "Obtain the raw PDBbind/CASF data, follow docs/DATA_LAYOUT.md, and run:\n"
            "  python split.py\n"
            "  python generate_graphs.py"
        )


def command_verify(_: argparse.Namespace) -> None:
    run_script("verify_release.py")


def command_prepare(_: argparse.Namespace) -> None:
    run_script("split.py")
    run_script("generate_graphs.py")


def command_evaluate(args: argparse.Namespace) -> None:
    require_graphs()
    if args.benchmark in {"casf2013", "all"}:
        run_script("test.py")
    if args.benchmark in {"casf2016", "all"}:
        run_script("test_gen.py")


def command_train(args: argparse.Namespace) -> None:
    require_graphs()
    if args.benchmark in {"casf2013", "all"}:
        run_script("train.py")
    if args.benchmark in {"casf2016", "all"}:
        run_script("train_gen.py")


def command_multitarget(args: argparse.Namespace) -> None:
    extra: List[str] = []
    for name in ("predictions", "annotations", "affinity_index", "casf_dir", "output_dir"):
        value = getattr(args, name)
        if value:
            extra.extend(["--" + name.replace("_", "-"), str(value)])
    if args.skip_structure_check:
        extra.append("--skip-structure-check")
    run_script("analysis/multitarget_candidate_prioritization.py", extra)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convenience wrapper for the principal GAMT-GINE reproducibility workflows."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_verify = subparsers.add_parser("verify", help="Run release integrity checks.")
    p_verify.set_defaults(func=command_verify)

    p_prepare = subparsers.add_parser(
        "prepare", help="Regenerate split lists and atom-level graph objects from local raw data."
    )
    p_prepare.set_defaults(func=command_prepare)

    p_eval = subparsers.add_parser(
        "evaluate", help="Evaluate the released five-fold checkpoints."
    )
    p_eval.add_argument(
        "--benchmark", choices=["casf2013", "casf2016", "all"], default="all"
    )
    p_eval.set_defaults(func=command_evaluate)

    p_train = subparsers.add_parser(
        "train", help="Retrain the principal five-fold workflows."
    )
    p_train.add_argument(
        "--benchmark", choices=["casf2013", "casf2016", "all"], default="all"
    )
    p_train.set_defaults(func=command_train)

    p_multi = subparsers.add_parser(
        "multitarget", help="Run the retrospective multi-target candidate-prioritization analysis."
    )
    p_multi.add_argument("--predictions", type=Path)
    p_multi.add_argument("--annotations", type=Path)
    p_multi.add_argument("--affinity-index", type=Path)
    p_multi.add_argument("--casf-dir", type=Path)
    p_multi.add_argument("--output-dir", type=Path)
    p_multi.add_argument("--skip-structure-check", action="store_true")
    p_multi.set_defaults(func=command_multitarget)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
