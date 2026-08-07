# Execution environment

This document records the software stack and the hardware information available
for the GAMT-GINE reproducibility release. It complements `requirements.txt`,
`requirements-full.txt`, and `environment-summary.txt`.

## Tested software stack

The released code and checkpoints were verified with the following environment:

| Component | Version |
| --- | --- |
| Python | 3.9.25 |
| PyTorch | 2.7.1+cu118 |
| CUDA runtime reported by PyTorch | 11.8 |
| PyTorch Geometric | 2.6.1 |
| RDKit | 2025.09.2 |
| NumPy | 2.0.2 |
| SciPy | 1.13.1 |
| pandas | 2.3.3 |
| scikit-learn | 1.6.1 |
| Biopython | 1.85 |
| matplotlib | 3.9.4 |
| seaborn | 0.13.2 |
| tqdm | 4.67.3 |

The complete package snapshot is stored in `requirements-full.txt`. The smaller
`requirements.txt` contains the direct packages required by the repository.

## GPU and operating-system information

`environment-summary.txt` records a 64-bit Windows Python build and an NVIDIA
GeForce RTX 4090. The runtime benchmark reported in the manuscript was performed
under Microsoft Windows Server 2022 Datacenter using an AMD EPYC 7542 CPU
environment (8 available CPU cores / 16 logical processors), 32 GB system
memory, and an NVIDIA GeForce RTX 4090 24 GB GPU.

The exact NVIDIA driver version was not preserved in the release metadata and is
therefore not asserted here. A driver compatible with the selected PyTorch/CUDA
build is required.

## Installation guidance

CUDA-specific PyTorch and PyTorch Geometric binary wheels are platform
dependent. For that reason, the recommended installation order is:

1. Create a Python 3.9 environment.
2. Install PyTorch 2.7.1 with a CUDA build compatible with the local NVIDIA
   driver. The original environment used the cu118 build.
3. Install PyTorch Geometric 2.6.1 and any optional compiled PyG extensions using
   wheels compatible with the selected PyTorch/CUDA combination.
4. Install the remaining direct dependencies:

```bash
python -m pip install -r requirements.txt
```

5. Confirm the environment:

```bash
python -c "import torch, torch_geometric, rdkit, numpy, scipy, pandas, sklearn; print(torch.__version__, torch.version.cuda, torch_geometric.__version__, rdkit.__version__, numpy.__version__, scipy.__version__, pandas.__version__, sklearn.__version__)"
```

6. Run the repository integrity check:

```bash
python verify_release.py
```

## Dependency records

- `requirements.txt`: direct dependencies used by the code.
- `requirements-full.txt`: complete package snapshot from the tested environment.
- `python-version.txt`: Python version record.
- `environment-summary.txt`: compact runtime environment summary.
- `configs/experiment_manifest.yaml`: machine-readable model and training settings.
