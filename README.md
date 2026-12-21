# EAGT Blockchain

Research software accompanying the manuscript:

**Beyond Temporal Splits: An Empirical Audit of Feature Leakage, Structural Learning and Generalization in Blockchain Forensics**

This repository studies how feature availability, chronological evaluation horizons, class prevalence and structural baselines affect blockchain-forensics classification. The historical project name is EAGT Blockchain; external evidence retrieval is not evaluated here. The contribution is empirical and methodological, not a new graph operator.

## Start here

| Goal | What to do | Needs |
| --- | --- | --- |
| Inspect the protocol and code | Read this page and the [reproduction guide](REPRODUCIBILITY.md). | Code only |
| Verify the released source | Follow Route A in the guide; run static checks, unit tests and three synthetic equivalence probes. | Compatible CPU environment; no datasets or checkpoints |
| Recalculate archived results | Follow Route B; obtain the frozen predictions, index, novel-wallet masks and provenance manifests first. | Separate authorized artifacts; no GPU, training or model inference |
| Reconstruct or rerun experiments | Follow Route C in a separate workspace. | Original datasets, frozen historical artifacts, substantial storage and compute |

The accompanying code snapshot alone is **not** a self-contained reproduction of all paper results. The reference training campaigns are expensive and do not need to be repeated to audit archived predictions. The guide identifies the inputs needed for each route, the outputs corresponding to the manuscript, and the remaining historical limitations.

## Scientific protocol

| Dataset | Unit and task | Temporal partition |
| --- | --- | --- |
| Elliptic++ Actors | Address–timestep; binary illicit/licit prediction | Train 1–30, validation 31–34, near 35–41, far 42–49 |
| Ethereum-S (DIAM) | Labeled node; binary | Last incident time, quantiles 0.60/0.70/0.85; normalized ordinal time |
| Ethereum-P (DIAM) | Labeled node; binary | Same quantile policy; Unix seconds |
| Bitcoin-M (DIAM) | Labeled node; binary | Same quantile policy; Unix seconds |
| Bitcoin Temporal Graph (BTG) | Labeled entity alias; seven entity types | Frozen manifest and retrospective last transaction time |

These are five **within-dataset** evaluations, not cross-chain transfer. Elliptic++ uses reconstructed as-of-time structural features, eight main model families (logistic regression, random forest, histogram gradient boosting, MLP, GraphSAGE, HGT, Temporal Transformer, graph-temporal fusion) and a separate transductive diagnostic that must not be treated as strict-causal. The DIAM datasets are used with exact causal GraphSAGE and degree-based comparators, not the original DIAM architecture. BTG uses exact two-layer aggregation with a reveal-time incidence index and seven-class outputs. The frozen campaign seeds are 42, 123, 2026, 2027 and 2028.

Prediction inputs are censored at the observation cutoff; training and selection follow the model-specific policies documented in the manuscript and configuration files. Binary thresholds are selected on validation and frozen for test. Unknown labels are excluded from supervised loss; earlier unlabeled addresses also count for the novel-wallet exclusion. Retrospective last-event times and BTG aliases are not proven prospectively available. This is not a claim of causal inference, real-time deployment readiness or uniform GNN superiority.

## Evidence and limitations

- Elliptic++: chronological splitting alone does not eliminate future information in the released actor attributes. Comparing original55 with strict9 also changes feature richness; it does not isolate the causal effect of leakage.
- Horizon analysis: report AP, ROC-AUC, prevalence and prevalence-calibrated AP; interpret exploratory intervals with their temporal-cluster or observation-resampling assumptions.
- BTG: the audited five-seed mean fixed-seven-class macro-F1 values are 0.21946863 (validation), 0.15526791 (near) and 0.13298194 (far). This is a negative multiclass result, not evidence of universal architectural improvement. The archived NPZ prediction files, rather than a duplicated aggregate CSV, are the reference for these values.
- The consolidated code was validated separately from historical training. The final host log reports 127 tests and 1,240 synthetic equivalence comparisons (400 PyG, 800 mathematical, 40 causal BTG streaming); these do not establish campaign-wide equivalence on real data. Exact hardware and package assignments for all historical campaigns are not available.

## Data, artifacts and citation

Original dataset sources (obtain from the providers, not this repository):

- Elliptic++: [official repository and dataset download](https://github.com/git-disl/EllipticPlusPlus); Elmougy & Liu (KDD 2023), [paper](https://doi.org/10.1145/3580305.3599803).
- DIAM: [official project and original distribution](https://github.com/TommyDzh/DIAM); [author-provided NPZ mirror](https://huggingface.co/datasets/Tommy-DING/crypto-illicit-account-detection-multigraphs); Ding et al. (CIKM 2024), [paper](https://doi.org/10.1145/3627673.3679707). The expected PT and NPZ formats are not interchangeable.
- BTG: [Figshare data, version 3](https://doi.org/10.6084/m9.figshare.26305093.v3); Schnoering & Vazirgiannis (Scientific Data 2025), [data descriptor](https://doi.org/10.1038/s41597-025-04684-8). The EAGT frozen index is a separate derived artifact.

Use the exact software release and its version-specific Zenodo DOI when one has been issued. The manuscript is a draft for editorial review; do not cite it as an accepted publication. Dataset terms continue to apply to row-level labels, predictions and derived artifacts. No redistribution permission is implied by a software license. Obtain any missing historical artifacts through the authors under the applicable terms.

## Repository layout

- `src/`: audited data preparation, structural and temporal models, training and utilities.
- `configs/`: frozen dataset and experiment contracts.
- `scripts/review/`: archived-prediction analyses and optional classical structural/feature-set comparisons.
- `tests/`: synthetic unit tests, equivalence checks and a separately identified real-data benchmark.
- `pyg_patch_evidence/`: exact third-party compatibility-patch evidence; see the guide for applicability and licensing.
- `validation/`: retained historical host logs.
- `SHA256SUMS.txt`: file-level release integrity manifest; it excludes itself.

The inspected code-only ZIP did not include `configs/audited_artifacts.json`, `data/`, `splits/`, `__review__/` or `results/`. The original legacy fingerprint registry was subsequently recovered byte-for-byte from two retained packages and cross-checked against all 691 recorded artifact digests. Its restoration and the companion [recovered historical input hashes](review_evidence/SHA256SUMS_review_inputs.txt) are documented in [PROVENANCE_RECOVERY.md](review_evidence/PROVENANCE_RECOVERY.md). The original review manifest and historical mask byte hashes remain unavailable. On 2026-12-21 the maintainer reported that all three current masks matched the authenticated modeling index and 120 archived strict-causal novel-wallet prediction files. Present-day mask digests are recorded separately in `review_evidence/SHA256SUMS_verified_masks.txt`. Raw data, predictions, model weights and large derived files still require separate authorized access.

## File-by-file inventory

The inventory below describes the 126 files in the inspected canonical source snapshot, including its own manifest. External data and prospective publication metadata are not counted as distributed files. The newly prepared release also includes [environment-lock.txt](environment-lock.txt), a normalized reference host package inventory (109 pinned entries); it was not part of the original 126-file snapshot. The recovered registry and two review-evidence files are also subsequent release additions, not part of that baseline. Package initializers establish namespaces. Unit tests and equivalence probes use synthetic fixtures; the standalone BTG performance benchmark is explicitly data-dependent.

### Root and release files

- `README.md` — Scientific scope, reviewer entry points, data sources and complete file inventory.
- `REPRODUCIBILITY.md` — Environment, release integrity, reviewer routes, artifact and output mapping, historical reproduction limitations.
- `SHA256SUMS.txt` — SHA-256 release manifest for every listed file except the manifest itself.
- `apply_pyg_patch.py` — Verify or install exact hash-checked local PyG dependency patch inside a dedicated Python 3.15.3 venv; verifies the project shim.
- `pyproject.toml` — Build and dependency metadata; pinned packages, optional extras, Ruff, mypy and pytest settings.
- `validate_final.sh` — Non-formatting POSIX acceptance gate: patch verification, static checks, compilation, imports, tests, all three probes, dependency and suppression checks.

### Dataset and experiment configurations

- `configs/datasets/elliptic_pp_actors.yaml` — Official actor file schemas, SHA-256 hashes, expected counts and dataset-audit outputs.
- `configs/datasets/elliptic_pp_strict_causal.yaml` — Input actor and transaction files and output paths for strict actor snapshots, timestamped address edges and builder manifest.
- `configs/experiments/causal_graph_reconstruction_audit.yaml` — Configuration for timestamp reconstruction and comparison with static address-edge multiplicities.
- `configs/experiments/classical_baselines.yaml` — Reference split/modeling index, predictor exclusion, seeds, preprocessing and classical training settings.
- `configs/experiments/feature_temporal_audit.yaml` — Temporal feature-availability audit input, settings and report output.
- `configs/experiments/modeling_index.yaml` — Frozen canonical address–timestep deduplication contract, expected row counts and index outputs.
- `configs/experiments/strict_causal_audit.yaml` — Integrity and availability gates for reconstructed strict-causal actor snapshots and edges.
- `configs/experiments/strict_causal_classical_baselines.yaml` — Frozen strict nine-predictor logistic regression, random forest and histogram gradient boosting protocol.
- `configs/experiments/strict_causal_graph_temporal.yaml` — T18 graph-temporal fusion graph/sequence policy, model settings, learning-rate selection and output paths.
- `configs/experiments/strict_causal_graphsage.yaml` — T14 strict-causal GraphSAGE configuration, cutoff, architecture and training/selection settings.
- `configs/experiments/strict_causal_hgt.yaml` — T16 heterogeneous address/transaction graph settings, architecture and training/selection protocol.
- `configs/experiments/strict_causal_mlp.yaml` — T13 strict-causal MLP settings, frozen inputs, architecture and training outputs.
- `configs/experiments/strict_causal_temporal_transformer.yaml` — T17 causal actor history sequence and Temporal Transformer training/selection settings.
- `configs/experiments/temporal_split.yaml` — Train/validation/near/far timestep partitions, label policies and split manifest outputs.

### Research implementation

- `src/__init__.py` — EAGT Blockchain research package.
- `src/audit/__init__.py` — Audit and leakage-control modules.
- `src/audit/causal_graph_reconstruction_audit.py` — Audit causal recoverability of Elliptic++ Actors graph structure.
- `src/audit/config_common.py` — Shared configuration validation for independent audit entry points.
- `src/audit/dataset_audit.py` — Read-only integrity, schema, graph, and temporal audit for Elliptic++ Actors.
- `src/audit/exceptions.py` — Project-specific leakage validation exceptions.
- `src/audit/feature_temporal_audit.py` — Audit Elliptic++ Actors features for possible future-feature leakage.
- `src/audit/leakage_validator.py` — Leakage validation for temporal graph-learning experiments.
- `src/audit/split_validator.py` — Validate and characterize the canonical Elliptic++ temporal split.
- `src/audit/strict_causal_audit.py` — Audit the strict causal Elliptic++ representation before scientific freeze.
- `src/data/__init__.py` — Dataset preparation and split-generation utilities.
- `src/data/build_strict_causal_actors.py` — Build strict as-of-time Elliptic++ actor graph features.
- `src/data/modeling_index.py` — Create and freeze the canonical deduplicated modeling index.
- `src/data/temporal_split.py` — Generate deterministic chronological splits for Elliptic++ Actors.
- `src/evaluation/__init__.py` — Project evaluation package.
- `src/models/__init__.py` — Project models package.
- `src/models/_pyg_compat.py` — Imports from the verified, locally patched PyG eager backend.
- `src/models/graph_temporal_fusion.py` — Fusion head for the T18 strict-causal graph-temporal baseline.
- `src/models/graphsage.py` — GraphSAGE model used by strict-causal graph experiments.
- `src/models/hgt.py` — HGT model for the T16 strict-causal heterogeneous structural baseline.
- `src/models/temporal_transformer.py` — Lightweight causal Temporal Transformer for strict-causal actor states.
- `src/training/__init__.py` — Project training package.
- `src/training/classical_baselines.py` — Train leakage-controlled classical baselines on Elliptic++ Actors.
- `src/training/classical_common.py` — Shared classical-model utilities for leakage-controlled experiments.
- `src/training/diam.py` — Exact two-layer GraphSAGE training, preparation, causal incidence indexing/streaming and checkpoint/cache integrity for DIAM and BTG.
- `src/training/graph_neural_common.py` — Reusable full-batch neural utilities for graph node classifiers.
- `src/training/joint_graph_temporal_training_common.py` — Shared differentiable training primitives for T18 graph-temporal fusion.
- `src/training/neural_common.py` — Reusable neural-network utilities for leakage-controlled baselines.
- `src/training/strict_causal_classical_baselines.py` — Train classical baselines on frozen strict-causal Elliptic++ features.
- `src/training/strict_causal_common.py` — Shared strict-causal data and runner infrastructure.
- `src/training/strict_causal_graph_common.py` — Causal graph-state utilities shared by strict graph baselines.
- `src/training/strict_causal_graph_temporal_experiment.py` — T18 strict-causal GraphSAGE + Temporal Transformer experiment.
- `src/training/strict_causal_graph_temporal_training.py` — Epoch-level strict-causal joint training for T18 graph-temporal fusion.
- `src/training/strict_causal_graphsage.py` — Train the T14 strict-causal GraphSAGE baseline.
- `src/training/strict_causal_hetero_graph_common.py` — Strict-causal heterogeneous address-transaction graph utilities.
- `src/training/strict_causal_hgt.py` — Train the T16 strict-causal heterogeneous HGT structural baseline.
- `src/training/strict_causal_joint_graph_temporal.py` — Differentiable joint graph-temporal interface for the T18 baseline.
- `src/training/strict_causal_mlp.py` — Train the T13 strict-causal MLP baseline on Elliptic++ Actors.
- `src/training/strict_causal_temporal_common.py` — Shared causal temporal-sequence infrastructure for strict-causal models.
- `src/training/strict_causal_temporal_transformer.py` — Train the T17 strict-causal Temporal Transformer baseline.
- `src/utils/__init__.py` — Utility modules for project infrastructure.
- `src/utils/logging_config.py` — Central logging configuration.
- `src/utils/paths.py` — Canonical project path utilities.
- `src/utils/reproducibility.py` — Reproducibility helpers.

### Review-stage analyses

- `scripts/__init__.py` — Package initializer for `scripts`.
- `scripts/review/__init__.py` — Package initializer for `scripts/review`.
- `scripts/review/_review_common.py` — Shared helpers for the review-stage analyses (no model training here).
- `scripts/review/analyze_archived_predictions.py` — Review analyses computed only from archived predictions (no training, no inference).
- `scripts/review/censored_degree_features.py` — Censored degree features for degree-only baselines (pure NumPy, no torch).
- `scripts/review/degree_baselines.py` — Degree-only and one-hop-aggregate baselines for the DIAM datasets and BTG.
- `scripts/review/diam_bootstrap_ci.py` — Exploratory observation bootstrap of archived DIAM GraphSAGE scores.
- `scripts/review/diam_horizon_contrasts.py` — Far-minus-near and far-minus-validation contrasts for GraphSAGE on DIAM.
- `scripts/review/elliptic_calibrated_ap.py` — Retrospective per-timestep AP at reference prevalence 0.10 (no fitting).
- `scripts/review/elliptic_price_of_strictness.py` — Fit classical feature-set comparisons and calendar ablation under the frozen Elliptic++ split (not part of the no-fitting review route).
- `scripts/review/review_manifest.py` — Freeze a new manifest of selected review inputs and caches, or verify an already frozen manifest; freezing cannot establish historical provenance.
- `scripts/review/tests/__init__.py` — Package initializer for `scripts/review/tests`.
- `scripts/review/tests/test_censored_degree_features.py` — Brute-force check of the censored degree features (no data files, no writes).
- `scripts/review/tests/test_diam_bootstrap_ci.py` — Synthetic metric and input checks; no model training.

### Validation and benchmark code

- `tests/__init__.py` — Test package.
- `tests/benchmark_btg_streaming.py` — Dataset-dependent performance benchmark for exact BTG streaming; not a unit test.
- `tests/btg_pyg_equivalence_probe.py` — CPU-only, read-only GraphSAGE/PyG equivalence gate; no BTG dataset or checkpoint access.
- `tests/btg_streaming_equivalence_probe.py` — Cheap, standalone mathematical probe; never reads or edits BTG project files.
- `tests/test_build_strict_causal_actors.py` — Tests for strict Elliptic++ causal actor reconstruction.
- `tests/test_causal_graph_reconstruction_audit.py` — Tests for causal graph reconstruction audit.
- `tests/test_classical_baselines.py` — Tests for classical-baseline helpers.
- `tests/test_classical_common.py` — Tests for shared classical-model utilities.
- `tests/test_dataset_audit.py` — Unit tests for dataset-audit helpers.
- `tests/test_diam_provenance.py` — Regression tests for BTG evaluation provenance and persistence.
- `tests/test_feature_temporal_audit.py` — Tests for Elliptic++ temporal feature leakage audit.
- `tests/test_graph_neural_common.py` — Tests for reusable full-batch graph neural utilities.
- `tests/test_graph_temporal_fusion.py` — Tests for the T18 graph-temporal fusion head.
- `tests/test_graphsage_model.py` — Tests for the T14 GraphSAGE architecture.
- `tests/test_hgt_model.py` — Tests for the T16 HGT model.
- `tests/test_joint_graph_temporal_training_common.py` — Tests for shared T18 differentiable timestep training primitives.
- `tests/test_leakage_validator.py` — Tests for the canonical leakage validator.
- `tests/test_modeling_index.py` — Tests for canonical modeling-index construction.
- `tests/test_neural_common.py` — Tests for reusable neural baseline utilities.
- `tests/test_split_validator.py` — Tests for split-validation helper behavior.
- `tests/test_strict_causal_audit.py` — Tests for strict causal representation audit.
- `tests/test_strict_causal_classical_baselines.py` — Tests for T12b strict-causal classical baselines.
- `tests/test_strict_causal_graph_common.py` — Tests for strict causal graph-state reconstruction.
- `tests/test_strict_causal_graph_temporal_experiment.py` — Tests for the frozen T18 experiment contract.
- `tests/test_strict_causal_graph_temporal_training.py` — Tests for T18 epoch-level graph-temporal training infrastructure.
- `tests/test_strict_causal_graphsage.py` — Static protocol tests for the T14 strict-causal GraphSAGE runner.
- `tests/test_strict_causal_hetero_graph_common.py` — Tests for strict-causal heterogeneous graph snapshots.
- `tests/test_strict_causal_hgt.py` — Protocol tests for the T16 strict-causal HGT runner.
- `tests/test_strict_causal_joint_graph_temporal.py` — Tests for the differentiable T18 joint graph-temporal interface.
- `tests/test_strict_causal_mlp.py` — Tests for the T13 strict-causal MLP runner.
- `tests/test_strict_causal_shared_helpers.py` — Regression tests for shared strict-causal runner helpers.
- `tests/test_strict_causal_temporal_common.py` — Tests for strict-causal temporal sequence construction.
- `tests/test_strict_causal_temporal_transformer.py` — Tests for the T17 strict-causal Temporal Transformer runner.
- `tests/test_temporal_split.py` — Unit tests for deterministic temporal split generation.
- `tests/test_temporal_split_duplicate_semantics.py` — Regression tests for temporal split row identity semantics.
- `tests/test_temporal_transformer.py` — Tests for the lightweight T17 causal Temporal Transformer.
- `tests/verify_btg_streaming.py` — Synthetic verification of BTG causal streaming against the reference path.

### Compatibility patch and audit evidence

- `pyg_patch_evidence/manifest.json` — Exact archived original/patched hashes, dependency versions and compatibility-patch identifier.
- `pyg_patch_evidence/original/project/src/models/_pyg_compat.py.txt` — Original evidence bytes for the historical EAGT compatibility shim; not an executable project module.
- `pyg_patch_evidence/original/torch_geometric/inspector.py.txt` — Original evidence bytes for the PyG type-inspection implementation; not an executable project module.
- `pyg_patch_evidence/original/torch_geometric/nn/pool/connect/base.py.txt` — Original evidence bytes for the PyG pooling output class implementation; not an executable project module.
- `pyg_patch_evidence/original/torch_geometric/nn/pool/select/base.py.txt` — Original evidence bytes for the PyG pooling output class implementation; not an executable project module.
- `pyg_patch_evidence/patched/project/src/models/_pyg_compat.py.txt` — Patched evidence bytes for the historical EAGT compatibility shim; not an executable project module.
- `pyg_patch_evidence/patched/torch_geometric/inspector.py.txt` — Patched evidence bytes for the PyG type-inspection implementation; not an executable project module.
- `pyg_patch_evidence/patched/torch_geometric/nn/pool/connect/base.py.txt` — Patched evidence bytes for the PyG pooling output class implementation; not an executable project module.
- `pyg_patch_evidence/patched/torch_geometric/nn/pool/select/base.py.txt` — Patched evidence bytes for the PyG pooling output class implementation; not an executable project module.
- `validation/EAGT_Canonical_Validation.txt` — Earlier canonical host static/unit/synthetic validation log; distinguish from the later packaging validation record.
- `validation/EAGT_PyG_Patch_Audit.txt` — Historical compatibility-patch audit and original/patched dependency digests.


### Subsequent release additions

- `environment-lock.txt` — Maintainer-exported package inventory with a relative editable installation path.
- `configs/audited_artifacts.json` — Exact recovered registry for 676 historical Ethereum-S batches and 15 BTG evaluation NPZs.
- `review_evidence/SHA256SUMS_review_inputs.txt` — Consolidated historical SHA-256 values for 195 prediction files and the frozen modeling index.
- `review_evidence/PROVENANCE_RECOVERY.md` — Sources, source-member digests, cross-checks and limitations of the recovery.

### Publication and validation additions

- `LICENSE` — proposed MIT license text, consistent with historical metadata; copyright holders require confirmation.
- `THIRD_PARTY_NOTICES.md` — third-party PyG notice and dataset rights boundary.
- `CITATION.cff` and `.zenodo.json` — consistent draft software citation and archive metadata.
- `.gitignore` and `.gitattributes` — exclude local artifacts and preserve tracked file bytes.
- `review_evidence/SHA256SUMS_canonical_baseline.txt` — original 125-file digest manifest, for source-snapshot comparison.
- `review_evidence/SHA256SUMS_verified_masks.txt` — three mask digests reported after membership validation.
- `review_evidence/SHA256SUMS_verified_novel_predictions.txt` — current SHA-256 values of 120 strict-causal novel-wallet prediction files reported by the maintainer.
- `validation/EAGT_Novel_Wallet_Membership_20261221.txt` — maintainer-reported mask and prediction-membership check.
- `validation/EAGT_Release_Validation.txt` — archived later host acceptance log.
- `validation/PUBLIC_LOG_REDACTION.md` — records public redaction of two local path prefixes.

The candidate changes the packaging version from 0.0.0 to 1.0.0; all 96 Python sources remain byte-identical to the canonical baseline. The release manifest enumerates candidate files other than itself; the original baseline manifest is a distinct historical record. This candidate has not yet been published or run in the reference environment after packaging.

## Integrity and release policy

Use a clean checkout and project-relative paths. Never fit preprocessing or select models on test outcomes. Keep source data immutable, avoid concurrent writers, and retain historical hashes and reference results. Do not satisfy a failed integrity check by regenerating historical manifests or replacing original data. New provenance bindings do not prove the origin of legacy artifacts.

This release candidate includes MIT license text (consistent with the original project metadata), draft citation metadata, and the accessible upstream PyG notice. Confirm copyright holders, software creators, the exact PyG 2.8.1 notice, dataset permissions and editorial anonymity before making it public. The license applies to software, not third-party datasets or row-level artifacts. See the publication checklist in the reproduction guide. No repository URL, release tag or DOI is asserted until actually assigned.
