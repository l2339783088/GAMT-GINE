# Expected local data layout

The scripts resolve paths relative to the repository root. Place locally obtained
PDBbind/CASF files using the following layout:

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
Adapt the local directory names or the path constants in the preparation scripts
without changing the published split identifiers.

The following generated directories are intentionally excluded from version
control because they can be recreated:

- `processed_data/graphs/`
- `processed_data/*_pipeline/graphs/`
- `TM_align_data/`
- API response caches under `processed_data/target_class_analysis/cache/`
