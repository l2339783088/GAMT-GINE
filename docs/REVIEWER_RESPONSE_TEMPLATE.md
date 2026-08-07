# Reviewer response template

**Response:** We thank the reviewer for emphasizing that code availability alone
does not guarantee reproducibility and that clear documentation of the execution
environment, parameter settings, data organization, and experiment workflow is
essential. We have therefore further expanded the public GAMT-GINE repository
(https://github.com/l2339783088/GAMT-GINE). The updated release now provides a
step-by-step reproducibility guide, the tested Python and library versions, a
complete package snapshot, hardware/environment information, a machine-readable
experiment-setting manifest, an explicit script/input/output map, and executable
examples for data preparation, training, five-fold ensemble evaluation, ablation
and filtering analyses, the similarity-controlled experiment, runtime
benchmarking, and the retrospective multi-target candidate-prioritization case
study. We also added a convenience workflow wrapper and strengthened the
`verify_release.py` integrity checks so that users can verify split sizes,
train/test overlap, checkpoint counts, prediction-file dimensions, syntax, and
release checksums. The exact released split identifiers and pretrained models
remain publicly available, while the original PDBbind/CASF source files are not
redistributed because they are subject to the data provider's access and use
conditions. These additions are intended to make the complete workflow easier
to audit and reproduce, including for readers who are not familiar with the
original project structure.
