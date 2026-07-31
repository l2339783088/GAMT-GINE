from __future__ import annotations
import argparse
import csv
import json
import os
import platform
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import psutil
import torch
import torch_geometric
from torch_geometric.loader import DataLoader

from model import GeometryAwareGNN


ROOT = Path(__file__).resolve().parent
GRAPH_DIR = ROOT / "processed_data" / "graphs"
TEST_LIST = ROOT / "processed_data" / "splits" / "test_generalization_2016.txt"
WEIGHTS_DIR = ROOT / "weights_gen"
OUT_DIR = ROOT / "results" / "runtime_benchmark"


class PDBbindDataset(torch.utils.data.Dataset):
    def __init__(self, graph_dir: Path, ids: Sequence[str]):
        self.graph_dir = graph_dir
        self.ids = [
            x.strip().lower()
            for x in ids
            if (graph_dir / f"{x.strip().lower()}.pt").exists()
        ]

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int):
        return torch.load(
            self.graph_dir / f"{self.ids[idx]}.pt",
            weights_only=False,
        )


class ProcessTreeMemoryMonitor:

    def __init__(self, interval: float = 0.01):
        self.interval = interval
        self.peak = 0
        self.stop_event = threading.Event()
        self.thread: Optional[threading.Thread] = None

    def sample(self) -> int:
        parent = psutil.Process(os.getpid())
        procs = [parent]
        try:
            procs.extend(parent.children(recursive=True))
        except psutil.Error:
            pass
        total = 0
        for proc in procs:
            try:
                total += int(proc.memory_info().rss)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return total

    def _run(self) -> None:
        while not self.stop_event.is_set():
            self.peak = max(self.peak, self.sample())
            time.sleep(self.interval)
        self.peak = max(self.peak, self.sample())

    def start(self) -> None:
        self.peak = self.sample()
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join()


def desc(values: Sequence[float], name: str) -> Dict[str, float]:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return {}
    return {
        f"{name}_n": int(arr.size),
        f"{name}_mean": float(arr.mean()),
        f"{name}_sd": float(arr.std(ddof=1 if arr.size > 1 else 0)),
        f"{name}_median": float(np.median(arr)),
        f"{name}_p25": float(np.percentile(arr, 25)),
        f"{name}_p75": float(np.percentile(arr, 75)),
        f"{name}_p95": float(np.percentile(arr, 95)),
        f"{name}_min": float(arr.min()),
        f"{name}_max": float(arr.max()),
    }


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def amp_context(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def load_state(path: Path, device: torch.device) -> Dict[str, torch.Tensor]:
    try:
        obj = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        obj = torch.load(path, map_location=device)
    if isinstance(obj, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in obj and isinstance(obj[key], dict):
                obj = obj[key]
                break
    if not isinstance(obj, dict):
        raise TypeError(f"Unsupported checkpoint format: {path}")
    return {
        (k[7:] if k.startswith("module.") else k): v
        for k, v in obj.items()
    }


def weight_paths(folds: int) -> List[Path]:
    paths = [WEIGHTS_DIR / f"best_model_fold_{i}.pth" for i in range(1, folds + 1)]
    if all(p.exists() for p in paths):
        return paths
    alt = [WEIGHTS_DIR / f"best_model_gen_fold_{i}.pth" for i in range(1, folds + 1)]
    if all(p.exists() for p in alt):
        return alt
    raise FileNotFoundError(
        f"Expected five fold checkpoints in {WEIGHTS_DIR}. Existing: "
        f"{[p.name for p in WEIGHTS_DIR.glob('*.pth')]}"
    )


def load_models(paths: Sequence[Path], device: torch.device):
    start = time.perf_counter()
    models = []
    for path in paths:
        model = GeometryAwareGNN().to(device)
        model.load_state_dict(load_state(path, device))
        model.eval()
        models.append(model)
    sync(device)
    return models, time.perf_counter() - start


@torch.inference_mode()
def ensemble_forward(models, batch, device: torch.device, amp: bool):
    with amp_context(device, amp):
        preds = [model(batch)[0].view(-1) for model in models]
        return torch.stack(preds, dim=0).mean(dim=0)


def system_info(device: torch.device, amp: bool) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "platform": platform.platform(),
        "python": sys.version.replace("\n", " "),
        "torch": torch.__version__,
        "torch_geometric": torch_geometric.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cpu": platform.processor(),
        "physical_cpu_cores": psutil.cpu_count(logical=False),
        "logical_cpu_cores": psutil.cpu_count(logical=True),
        "system_ram_gb": psutil.virtual_memory().total / (1024 ** 3),
        "device": str(device),
        "amp": bool(amp),
    }
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(device)
        info["gpu_capability"] = list(torch.cuda.get_device_capability(device))
        try:
            cmd = [
                "nvidia-smi",
                "--query-gpu=driver_version,memory.total",
                "--format=csv,noheader,nounits",
            ]
            line = subprocess.run(
                cmd, capture_output=True, text=True, check=True, timeout=10
            ).stdout.strip().splitlines()[0]
            driver, memory = [x.strip() for x in line.split(",")]
            info["nvidia_driver"] = driver
            info["gpu_total_memory_mb"] = float(memory)
        except Exception as exc:
            info["nvidia_smi_error"] = repr(exc)
    return info


def write_flat_csv(path: Path, result: Dict[str, Any]) -> None:
    rows = []
    for section, value in result.items():
        if isinstance(value, dict):
            for key, item in value.items():
                if not isinstance(item, (list, dict)):
                    rows.append({"section": section, "metric": key, "value": item})
        elif not isinstance(value, list):
            rows.append({"section": "root", "metric": section, "value": value})
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["section", "metric", "value"])
        writer.writeheader()
        writer.writerows(rows)


def run_inference(args: argparse.Namespace) -> None:
    for p in (GRAPH_DIR, TEST_LIST, WEIGHTS_DIR):
        if not p.exists():
            raise FileNotFoundError(p)

    ids = [x.strip().lower() for x in TEST_LIST.read_text(encoding="utf-8").splitlines() if x.strip()]
    dataset = PDBbindDataset(GRAPH_DIR, ids)
    if len(dataset) == 0:
        raise RuntimeError("No valid CASF-2016 .pt graphs were found.")

    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable.")
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.amp and device.type != "cuda":
        raise ValueError("--amp requires CUDA.")

    paths = weight_paths(args.folds)
    models, load_seconds = load_models(paths, device)

    single_params = sum(p.numel() for p in models[0].parameters() if p.requires_grad)
    single_param_bytes = sum(p.numel() * p.element_size() for p in models[0].parameters())
    checkpoint_bytes = [p.stat().st_size for p in paths]

    warm_loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    iterator = iter(warm_loader)
    for _ in range(args.warmup):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(warm_loader)
            batch = next(iterator)
        batch = batch.to(device)
        _ = ensemble_forward(models, batch, device, args.amp)
    sync(device)

    bs1_ms: List[float] = []
    for _ in range(args.latency_repeats):
        loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
        for batch in loader:
            batch = batch.to(device)
            sync(device)
            start = time.perf_counter()
            _ = ensemble_forward(models, batch, device, args.amp)
            sync(device)
            bs1_ms.append((time.perf_counter() - start) * 1000.0)

    model_only_seconds: List[float] = []
    for _ in range(args.throughput_repeats):
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
        elapsed = 0.0
        seen = 0
        for batch in loader:
            seen += int(batch.num_graphs)
            batch = batch.to(device)
            sync(device)
            start = time.perf_counter()
            _ = ensemble_forward(models, batch, device, args.amp)
            sync(device)
            elapsed += time.perf_counter() - start
        if seen != len(dataset):
            raise RuntimeError(f"Measured {seen}, expected {len(dataset)}")
        model_only_seconds.append(elapsed)

    pipeline_seconds: List[float] = []
    peak_cpu_mb: List[float] = []
    peak_gpu_alloc_mb: List[float] = []
    peak_gpu_reserved_mb: List[float] = []

    for _ in range(args.pipeline_repeats):
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(args.workers > 0),
        )
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            sync(device)
        monitor = ProcessTreeMemoryMonitor()
        monitor.start()
        start = time.perf_counter()
        seen = 0
        for batch in loader:
            seen += int(batch.num_graphs)
            batch = batch.to(device, non_blocking=(device.type == "cuda"))
            _ = ensemble_forward(models, batch, device, args.amp)
        sync(device)
        elapsed = time.perf_counter() - start
        monitor.stop()
        if seen != len(dataset):
            raise RuntimeError(f"Measured {seen}, expected {len(dataset)}")
        pipeline_seconds.append(elapsed)
        peak_cpu_mb.append(monitor.peak / (1024 ** 2))
        if device.type == "cuda":
            peak_gpu_alloc_mb.append(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
            peak_gpu_reserved_mb.append(torch.cuda.max_memory_reserved(device) / (1024 ** 2))
        del loader

    timing: Dict[str, Any] = {}
    timing.update(desc(bs1_ms, "bs1_model_only_latency_ms"))
    timing.update(desc(model_only_seconds, "batch_model_only_fullset_seconds"))
    timing.update(desc([len(dataset) / x for x in model_only_seconds], "batch_model_only_throughput_complexes_per_s"))
    timing.update(desc(pipeline_seconds, "graph_to_prediction_fullset_seconds"))
    timing.update(desc([len(dataset) / x for x in pipeline_seconds], "graph_to_prediction_throughput_complexes_per_s"))

    memory: Dict[str, Any] = {}
    memory.update(desc(peak_cpu_mb, "pipeline_peak_cpu_rss_mb"))
    if peak_gpu_alloc_mb:
        memory.update(desc(peak_gpu_alloc_mb, "pipeline_peak_gpu_allocated_mb"))
        memory.update(desc(peak_gpu_reserved_mb, "pipeline_peak_gpu_reserved_mb"))

    result = {
        "system": system_info(device, args.amp),
        "settings": {
            "ensemble_models": len(models),
            "batch_size": args.batch_size,
            "workers": args.workers,
            "warmup": args.warmup,
            "latency_repeats": args.latency_repeats,
            "throughput_repeats": args.throughput_repeats,
            "pipeline_repeats": args.pipeline_repeats,
        },
        "dataset": {
            "listed_complexes": len(ids),
            "valid_complexes": len(dataset),
            "test_list": str(TEST_LIST),
            "graph_dir": str(GRAPH_DIR),
        },
        "model_and_files": {
            "single_model_trainable_parameters": single_params,
            "five_model_ensemble_parameters": single_params * len(models),
            "single_model_parameter_tensor_mb": single_param_bytes / (1024 ** 2),
            "checkpoint_files": [str(p) for p in paths],
            "checkpoint_file_sizes_mb": [x / (1024 ** 2) for x in checkpoint_bytes],
            "mean_checkpoint_file_mb": statistics.mean(checkpoint_bytes) / (1024 ** 2),
            "total_five_checkpoint_files_mb": sum(checkpoint_bytes) / (1024 ** 2),
            "five_model_loading_seconds": load_seconds,
        },
        "timing": timing,
        "memory": memory,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "inference_benchmark.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    write_flat_csv(OUT_DIR / "inference_benchmark.csv", result)

    lines = [
        "GAMT-GINE inference benchmark",
        "=" * 72,
        f"Valid CASF-2016 complexes: {len(dataset)}",
        f"Single-model trainable parameters: {single_params:,}",
        f"Five-model ensemble parameters: {single_params * len(models):,}",
        f"Mean checkpoint size: {statistics.mean(checkpoint_bytes)/(1024**2):.4f} MB",
        f"Five checkpoints total: {sum(checkpoint_bytes)/(1024**2):.4f} MB",
        f"Five-model loading time: {load_seconds:.6f} s",
        f"BS=1 model-only latency: {timing['bs1_model_only_latency_ms_mean']:.6f} ± {timing['bs1_model_only_latency_ms_sd']:.6f} ms/complex",
        f"BS={args.batch_size} model-only throughput: {timing['batch_model_only_throughput_complexes_per_s_mean']:.6f} complexes/s",
        f"285-complex model-only time: {timing['batch_model_only_fullset_seconds_mean']:.6f} ± {timing['batch_model_only_fullset_seconds_sd']:.6f} s",
        f"Graph-to-prediction time: {timing['graph_to_prediction_fullset_seconds_mean']:.6f} ± {timing['graph_to_prediction_fullset_seconds_sd']:.6f} s",
        f"Peak process-tree CPU RSS: {memory['pipeline_peak_cpu_rss_mb_mean']:.2f} MB",
    ]
    if peak_gpu_alloc_mb:
        lines += [
            f"Peak PyTorch GPU allocated memory: {memory['pipeline_peak_gpu_allocated_mb_mean']:.2f} MB",
            f"Peak PyTorch GPU reserved memory: {memory['pipeline_peak_gpu_reserved_mb_mean']:.2f} MB",
        ]
    lines += [
        "",
        "Definitions:",
        "- model-only excludes disk loading, collation, and CPU-to-GPU transfer.",
        "- graph-to-prediction includes loading existing .pt graphs, collation, transfer, and the five-model ensemble.",
        "- raw PDB/SDF-to-graph time is measured with the preprocess subcommand.",
    ]
    text = "\n".join(lines)
    (OUT_DIR / "inference_benchmark_summary.txt").write_text(text, encoding="utf-8")
    print(text)


def timed_build(pdb_id: str, label_pair):
    import generate_graphs as gp
    start = time.perf_counter()
    try:
        graph = gp.build_single_graph(pdb_id, label_pair)
        elapsed = time.perf_counter() - start
        return pdb_id, graph, elapsed, None if graph is not None else "returned None"
    except Exception as exc:
        return pdb_id, None, time.perf_counter() - start, repr(exc)


def run_preprocess(args: argparse.Namespace) -> None:
    import generate_graphs as gp

    if not TEST_LIST.exists():
        raise FileNotFoundError(TEST_LIST)
    if not hasattr(gp, "load_labels") or not hasattr(gp, "build_single_graph"):
        raise AttributeError("generate_graphs.py must define load_labels() and build_single_graph().")

    ids = [x.strip().lower() for x in TEST_LIST.read_text(encoding="utf-8").splitlines() if x.strip()]
    labels = gp.load_labels()
    tasks = [(pdb_id, labels[pdb_id]) for pdb_id in ids if pdb_id in labels]
    missing_labels = sorted(set(ids) - set(labels))
    if not tasks:
        raise RuntimeError("No CASF-2016 IDs matched the label dictionary.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_runs = []

    for repeat in range(1, args.repeats + 1):
        run_dir = OUT_DIR / "preprocessing_runs" / f"run_{time.strftime('%Y%m%d_%H%M%S')}_repeat{repeat}"
        run_dir.mkdir(parents=True, exist_ok=False)
        monitor = ProcessTreeMemoryMonitor()
        monitor.start()
        start_total = time.perf_counter()
        success, failures, task_seconds = [], [], []
        output_bytes = 0

        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(timed_build, pdb_id, label): pdb_id
                for pdb_id, label in tasks
            }
            for future in as_completed(futures):
                pdb_id = futures[future]
                try:
                    result_id, graph, elapsed, error = future.result()
                except Exception as exc:
                    failures.append({"pdb_id": pdb_id, "error": repr(exc)})
                    continue
                task_seconds.append(float(elapsed))
                if graph is None:
                    failures.append({"pdb_id": result_id, "error": error or "unknown"})
                    continue
                success.append(result_id)
                if not args.no_save:
                    path = run_dir / f"{result_id}.pt"
                    torch.save(graph, path)
                    output_bytes += path.stat().st_size

        total = time.perf_counter() - start_total
        monitor.stop()
        run = {
            "repeat": repeat,
            "run_dir": str(run_dir),
            "workers": args.workers,
            "requested": len(tasks),
            "successful": len(success),
            "failed": len(failures),
            "total_wall_seconds": total,
            "mean_wall_seconds_per_successful_complex": total / len(success) if success else None,
            "throughput_complexes_per_s": len(success) / total if total > 0 else None,
            "peak_process_tree_cpu_rss_mb": monitor.peak / (1024 ** 2),
            "generated_graph_total_mb": output_bytes / (1024 ** 2),
            "successful_ids": sorted(success),
            "failures": failures,
        }
        run.update(desc(task_seconds, "worker_build_seconds"))
        (run_dir / "repeat_result.json").write_text(json.dumps(run, indent=2, ensure_ascii=False), encoding="utf-8")
        all_runs.append(run)
        print(f"Repeat {repeat}: {len(success)} succeeded, {len(failures)} failed, {total:.3f} s")

    totals = [r["total_wall_seconds"] for r in all_runs]
    throughputs = [r["throughput_complexes_per_s"] for r in all_runs]
    peaks = [r["peak_process_tree_cpu_rss_mb"] for r in all_runs]
    sizes = [r["generated_graph_total_mb"] for r in all_runs]
    aggregate: Dict[str, Any] = {}
    aggregate.update(desc(totals, "total_wall_seconds"))
    aggregate.update(desc(throughputs, "throughput_complexes_per_s"))
    aggregate.update(desc(peaks, "peak_process_tree_cpu_rss_mb"))
    aggregate.update(desc(sizes, "generated_graph_total_mb"))

    result = {
        "system": system_info(torch.device("cpu"), False),
        "settings": {
            "workers": args.workers,
            "repeats": args.repeats,
            "save_graphs": not args.no_save,
            "cutoff_angstrom": getattr(gp, "CUTOFF", None),
        },
        "dataset": {
            "listed_complexes": len(ids),
            "complexes_with_labels": len(tasks),
            "missing_label_ids": missing_labels,
        },
        "runs": all_runs,
        "aggregate": aggregate,
    }
    (OUT_DIR / "preprocessing_benchmark.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    with (OUT_DIR / "preprocessing_benchmark.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fieldnames = [
            "repeat", "workers", "requested", "successful", "failed",
            "total_wall_seconds", "mean_wall_seconds_per_successful_complex",
            "throughput_complexes_per_s", "peak_process_tree_cpu_rss_mb",
            "generated_graph_total_mb",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for run in all_runs:
            writer.writerow({k: run.get(k) for k in fieldnames})

    text = "\n".join([
        "GAMT-GINE preprocessing benchmark",
        "=" * 72,
        f"Listed CASF-2016 complexes: {len(ids)}",
        f"Complexes with labels: {len(tasks)}",
        f"Workers: {args.workers}",
        f"Complete repeats: {args.repeats}",
        f"Raw PDB/SDF -> PyG graph -> .pt total time: {aggregate['total_wall_seconds_mean']:.6f} ± {aggregate['total_wall_seconds_sd']:.6f} s",
        f"Mean throughput: {aggregate['throughput_complexes_per_s_mean']:.6f} complexes/s",
        f"Mean peak process-tree CPU RSS: {aggregate['peak_process_tree_cpu_rss_mb_mean']:.2f} MB",
        f"Mean generated graph total size: {aggregate['generated_graph_total_mb_mean']:.4f} MB",
    ])
    (OUT_DIR / "preprocessing_benchmark_summary.txt").write_text(text, encoding="utf-8")
    print(text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="GAMT-GINE resource benchmark")
    sub = parser.add_subparsers(dest="command", required=True)

    p_inf = sub.add_parser("inference", help="Benchmark five-model ensemble inference")
    p_inf.add_argument("--folds", type=int, default=5)
    p_inf.add_argument("--batch-size", type=int, default=32)
    p_inf.add_argument("--workers", type=int, default=0, help="DataLoader workers; 0 is stable on Windows")
    p_inf.add_argument("--warmup", type=int, default=20)
    p_inf.add_argument("--latency-repeats", type=int, default=3)
    p_inf.add_argument("--throughput-repeats", type=int, default=10)
    p_inf.add_argument("--pipeline-repeats", type=int, default=5)
    p_inf.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p_inf.add_argument("--amp", action="store_true", help="Default off to match the original test_gen.py")

    p_pre = sub.add_parser("preprocess", help="Benchmark raw-structure graph generation")
    p_pre.add_argument("--workers", type=int, default=8)
    p_pre.add_argument("--repeats", type=int, default=3)
    p_pre.add_argument("--no-save", action="store_true", help="Exclude torch.save; not for formal end-to-end reporting")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.command == "inference":
        run_inference(args)
    elif args.command == "preprocess":
        run_preprocess(args)


if __name__ == "__main__":
    main()
