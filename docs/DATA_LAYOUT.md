# Expected local data layout

The released scripts resolve paths relative to the repository root unless an
explicit command-line path is provided. Place locally obtained PDBbind/CASF files
using the following layout:

```text
dataset/
├── index/
│   ├── v2016/
│   │   └── INDEX_general_PL_data.2016
│   └── v2020.R1/
│       └── INDEX_general_PL.2020R1.lst
├── P-L_v2020.R1/
│   └── <pdb_id>/
│       ├── <pdb_id>_protein.pdb
│       └── <pdb_id>_ligand.sdf
├── coreset_CASF-2013/
│   └── <pdb_id>/
│       ├── <pdb_id>_protein.pdb
│       └── <pdb_id>_ligand.sdf
└── coreset_CASF-2016/
    └── <pdb_id>/
        ├── <pdb_id>_protein.pdb
        └── <pdb_id>_ligand.sdf
```

Some official distributions may use slightly different internal folder names.
Adapt the local directory names or the path constants/options in the preparation
scripts without changing the released split identifiers.

## Generated graph files

The main graph builder writes:

```text
processed_data/graphs/<pdb_id>.pt
```

Filtering workflows write analogous graph directories under their respective
`processed_data/*_pipeline/` folders. Graph objects are intentionally excluded
from version control because they can be regenerated from the licensed source
structures.

## Target annotation files

The target annotation / similarity diagnostic pipeline uses:

```text
01_extract_target_chains.py
02_fetch_rcsb_annotations.py
03_fetch_uniprot_classify_and_analyze.py
04_reclassify_target_annotations_strict.py
```

These scripts create derived annotation files under
`processed_data/target_class_analysis/`. Their network/API caches are not
versioned. The multi-target candidate-prioritization analysis searches that
folder for the strict combined annotation table and also accepts an explicit
annotation path through `--annotations`.

## Generated directories intentionally excluded from version control

- `processed_data/graphs/`
- `processed_data/*_pipeline/graphs/`
- `TM_align_data/`
- API response caches under `processed_data/target_class_analysis/cache/`
- training-resume checkpoints named `latest_checkpoint*.pth`

## Data licensing

The release contains identifiers, derived splits, and derived analysis outputs,
but not the original PDBbind/CASF structure and affinity files. Users are
responsible for obtaining those files from the official provider and complying
with the applicable access and use terms.
