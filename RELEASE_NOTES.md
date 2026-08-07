# Release notes

## Reviewer-revision reproducibility release — 2026-08-07

This release expands the reproducibility package in response to reviewer
comments regarding documentation, execution environment, usage examples, key
experimental settings, and end-to-end workflow clarity.

Added or expanded:

- detailed environment documentation (`docs/ENVIRONMENT.md`);
- end-to-end reproducibility instructions (`docs/REPRODUCIBILITY.md`);
- experiment/script/input/output mapping (`docs/EXPERIMENT_MATRIX.md`);
- machine-readable experiment settings (`configs/experiment_manifest.yaml`);
- cross-platform workflow wrapper (`reproduce.py`);
- retrospective multi-target candidate-prioritization script and curated outputs;
- GitHub Actions release-integrity smoke test;
- updated release verification, inventory, checksums, README, and availability text.

The scientific model implementation and the existing main training/evaluation
logic are retained; the new wrapper and documentation organize the released
workflows without changing the underlying model definition.
