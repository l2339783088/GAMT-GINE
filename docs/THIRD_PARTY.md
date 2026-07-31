# Third-party components

## PDBbind and CASF data

Raw structure and affinity files are not included. Users must obtain them from
the official provider and comply with the applicable terms.

## US-align

`batch_tm_align.py` invokes the external US-align program. The executable and
source code are not bundled in this repository. Obtain an appropriate build from
the official US-align project, then provide its path using `--usalign`.

## PyTorch and PyTorch Geometric

CUDA-specific binary packages are platform dependent. The exact original
versions are recorded in `requirements-full.txt`; install builds compatible with
your operating system, GPU driver, and CUDA environment.
