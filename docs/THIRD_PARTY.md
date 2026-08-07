# Third-party data and software

## PDBbind and CASF data

Raw protein–ligand structures and affinity records are not included in this
repository. Users must obtain them from the official data provider and comply
with the applicable access and use terms. The repository distributes only
identifiers, derived split lists, derived prediction tables, and analysis
outputs.

## RCSB PDB and UniProt annotations

The target-annotation pipeline can query public RCSB PDB and UniProt services to
construct derived target annotations used by the similarity diagnostics and the
multi-target retrospective analysis. Network access is therefore required when
regenerating those annotation files from scratch. API response caches are not
committed.

## US-align

`batch_tm_align.py` invokes the external US-align program. The executable and
source code are not bundled in this repository. Obtain an appropriate build from
the official US-align project and provide its path using `--usalign`.

## PyTorch and PyTorch Geometric

CUDA-specific binary packages are platform dependent. The exact original
versions are recorded in `requirements-full.txt`; install builds compatible with
your operating system, GPU driver, and CUDA environment. See
`docs/ENVIRONMENT.md` for the tested software stack.
