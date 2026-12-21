# Reproducibility guide — EAGT Blockchain

Companion to **Beyond Temporal Splits: An Empirical Audit of Feature Leakage, Structural Learning and Generalization in Blockchain Forensics**.

## 1. Choose a route

| Route | Objective | Data | GPU | Model fitting |
| --- | --- | --- | --- | --- |
| A | Verify code integrity and run the source acceptance gate | None | No | No historical training |
| B | Recalculate results from frozen predictions and inspect archived statistical evidence | Authorized prediction files, index, masks and manifests | No | No |
| C | Independently reconstruct inputs and repeat historical experiments | Original datasets plus required historical artifacts | Depends on experiment | Yes; potentially very expensive |

Start with A, then B if the authorized artifacts are available. B does not need a change to neural models or their checkpoints. It reproduces analyses of archived outputs, not the generation of those outputs. C is optional for this review, is not a prerequisite for checking archived metrics, and is not a complete from-scratch pipeline without the historical gate and index files described below. Use a separate writable workspace for C. None of the commands in A or B rebuild BTG indices or retrain a historical neural campaign.

## 2. Obtain and verify the release

Obtain the versioned source archive or clone the public repository and check out the exact release tag/commit cited in the manuscript. The release record and DOI must be assigned before citation; do not substitute a moving branch. Extract the source to an ordinary writable directory. Run commands from the directory containing `pyproject.toml` and these two Markdown files.

The earlier inspected baseline, `EAGT_Blockchain_FINAL.zip`, contains 126 files (125 hashes plus the manifest itself), with ZIP SHA-256:

```text
7ae1ff481c60e7c6b2b71ad19cd70270a08e3b07926f73ba4e86e4f6eba16ece
```

This identifies the **earlier packaging baseline**, not a new GitHub archive or a ZIP containing revised documentation. Replacing documentation or adding metadata requires a new release manifest and archive digest. GitHub and Zenodo ZIP containers may have different bytes even when their internal source files match. Preserve exact source file bytes and line endings, especially for the patch evidence. Do not indiscriminately regenerate hashes after checkout.

On Linux, with GNU coreutils:

```sh
sha256sum -c SHA256SUMS.txt
```

On Linux, macOS or Windows with Python installed, the equivalent portable check is:

```sh
python -c "import hashlib,pathlib; rows=[line.split('  ',1) for line in pathlib.Path('SHA256SUMS.txt').read_text(encoding='utf-8').splitlines() if line.strip()]; bad=[p for h,p in rows if not pathlib.Path(p).is_file() or hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()!=h]; print('Checked:',len(rows),'Failures:',bad); raise SystemExit(bool(bad))"
```

This checks listed files, not the absence of extra files. Before publication the maintainer must additionally compare the complete release inventory to the manifest and exclude local data, environments, temporary files and secrets. Use the new release manifest for a new release, not the digest above. If an integrity check fails, obtain the exact archive or investigate the mismatch before proceeding.

## 3. Reference environment and platform support

The validation environment is distinct from the historical training environments. Retained records establish the following consolidated reference environment:

| Component | Recorded version |
| --- | --- |
| Operating system | Debian 13 |
| Python | 3.15.3 |
| PyTorch | 2.15.0 (recorded CUDA build: 2.15.0+cu132) |
| PyTorch Geometric | 2.8.1, with the local hash-checked adaptation below |
| NumPy / SciPy | 2.5.4 / 1.18.1 |
| pandas / matplotlib | 3.1.0 / 3.11.2 (maintainer-supplied current snapshot) |
| scikit-learn | 1.9.1 |
| pytest / Ruff / mypy | 9.2.0 / 0.17.3 / 2.4.1 |

The metadata pins most dependencies but neither pandas nor matplotlib. The maintainer-supplied [reference host package snapshot](environment-lock.txt) contains 109 pinned package entries, including pandas 3.1.0 and matplotlib 3.11.2; all runtime, learning, CUDA and development entries in `pyproject.toml` agree with that snapshot. The only package-list normalization is replacing the absolute editable project path with `-e .`. The frozen package list records `torch==2.15.0` but does not identify the wheel's build suffix or prove that the PyG patch is installed. It is a record of the maintainer's exported environment, not an authenticated historical training lock or a hash-locked, universally portable installation recipe. The NVIDIA/CUDA and platform-specific packages and unused optional tools must not be installed indiscriminately on other platforms. Use the installation route below, verify the patch separately, and capture the actual new environment. Preserve the original unmodified export privately. Exact package versions and hardware assignments for all historical campaigns could not be established. Some independent archived statistical checks used Python 3.13.5, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0 and matplotlib 3.10.8; this does not establish support for running the complete canonical source gate on Python 3.13.

### 3.1 Platform selection

Linux is the reference. Native Windows and macOS have not been validated for this release; wheels, interpreter availability and dependency hashes may differ. Windows users may prefer Debian via WSL2 if a native installation is incompatible. macOS has no native CUDA support. Use CPU wheels for Route A/B where available. If your platform cannot install the required versions and verified patch, use the reference Linux environment; do not lower pins, disable warnings or bypass the integrity gate to claim success.

Install Python 3.15.3 from a trusted distribution or the [Python downloads page](https://www.python.org/downloads/). The patch installer requires exactly Python 3.15.3 inside a virtual environment, although the project metadata permits later 3.15 patch versions. Use a 64-bit interpreter and filesystem. Ensure the active shell resolves `python` to the intended venv.

Linux/macOS (POSIX shell):

```sh
python3.15 -m venv .venv
source .venv/bin/activate
python --version
python -m pip install --upgrade pip
```

Windows PowerShell:

```powershell
py -3.15 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
python -m pip install --upgrade pip
```

If activation is restricted, use `.venv\Scripts\python.exe` instead of `python` in every command, or run the POSIX instructions in WSL2 with a compatible interpreter. Stop if the version is not 3.15.3.

### 3.2 Install dependencies

Consult [official PyTorch installation instructions](https://pytorch.org/get-started/locally/) to select a compatible wheel. For the reference CUDA build on a supported platform:

```sh
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
```

For a supported CPU-wheel platform:

```sh
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
```

On macOS, use the platform-specific official PyTorch wheel if the exact version is available. The above commands are conditional, not proof that those wheels exist for every OS. Select only one Torch installation route. Install development and typing dependencies from the project root:

```sh
python -m pip install -e ".[dev,learning]"
python -m pip check
python -m pip freeze > environment-current.txt
python -c "import sys,importlib.metadata as m; print(sys.version); print({p:m.version(p) for p in ('torch','torch-geometric','numpy','pandas','scipy','scikit-learn','matplotlib','ruff','mypy','pytest')})"
```

Do not install the optional CUDA extra merely for the reviewer tests. For GPU use, check driver compatibility with the selected PyTorch build. Record the devices actually used, rather than inferring historical hardware from current hardware.

### 3.3 PyG compatibility adaptation

The consolidated environment required a local adaptation of PyG 2.8.1. The patch skips unsupported TorchScript compilation of two pooling-output classes and adapts the Python 3.15 type-inspection call. It does not replace numerical operators. The original and patched bytes of three dependency files plus historical project-shim evidence are stored under `pyg_patch_evidence/`. The current project shim is verified against its canonical digest, not overwritten.

In a dedicated venv, **before importing PyG to run the tests**:

```sh
python apply_pyg_patch.py --apply
python apply_pyg_patch.py
```

The first command changes only recognized original dependency bytes in the active venv; the second should report zero files changed. Stop on any unexpected interpreter, package version, file hash or path. The script is not a warning filter or a global monkey patch. Avoid concurrent use of the environment; retain patch evidence and third-party notices. This is a documented local compatibility fix, not an upstream PyG release or proof that all upstream operators are validated.

## 4. Route A — code validation without datasets

The POSIX gate is intentionally non-formatting:

```sh
bash validate_final.sh
```

For native Windows or manual execution on any supported platform, run **all** of the following commands in order. Stop immediately on any nonzero exit. Check the patch, use the same paths as the supplied script, and promote Python warnings to errors for imports, tests and probes.

```sh
python --version
python apply_pyg_patch.py
python -m ruff format --check src tests scripts apply_pyg_patch.py
python -m ruff check .
python -m mypy src tests scripts apply_pyg_patch.py
python -m compileall -q src tests scripts apply_pyg_patch.py
python -W error -c "import torch_geometric; import src.models.graphsage; import src.models.hgt; import src.training.diam"
```

Prevent unrelated installed pytest plugins from auto-loading: POSIX `export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`; PowerShell `$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'`.

```sh
python -W error -m pytest -o addopts= -q tests scripts/review/tests
python -W error -m tests.btg_pyg_equivalence_probe --cases 100
python -W error tests/btg_streaming_equivalence_probe.py
python -W error -m tests.verify_btg_streaming
python -m pip check
```

For the same manual suppression scan scope as the POSIX script:

```sh
python -c "import pathlib,re; paths=[p for d in ('src','tests','scripts') for p in pathlib.Path(d).rglob('*.py')]+[pathlib.Path('apply_pyg_patch.py')]; pattern=re.compile(r'#[\s]*(noqa|noinspection|type: ignore)|warnings\.(filterwarnings|simplefilter)'); hits=[f'{p}:{i}' for p in paths for i,line in enumerate(p.read_text(encoding='utf-8').splitlines(),1) if pattern.search(line)]; print('Suppressions:',hits); raise SystemExit(bool(hits))"
```

Report the actual outcomes. The later archived packaging-validation log (originally provided as `EAGT_Release_Validation(2).txt`, included in this candidate under `validation/EAGT_Release_Validation.txt`) records:

| Gate | Recorded outcome |
| --- | --- |
| Ruff format/check | 96 Python sources already formatted; checks passed |
| mypy | 96 sources, no issues |
| pytest | 127 passed, 4.38 s on the reference host |
| PyG targeted vs full-graph | 400 comparisons; maximum absolute logit difference 8.94069672e-08, rtol=1e-5 / atol=1e-5 |
| Mathematical two-layer mean aggregation | 800 comparisons; PASS, rtol=1e-6 / atol=1e-5; a separate instrumented replay recorded maximum difference 0.0 |
| BTG causal streaming against reference path | 40 comparisons; maximum absolute logit difference 1.1920929e-07, rtol=1e-5 / atol=1e-5 |
| Dependencies / final gate | No broken requirements; FINAL: PASS |

The earlier `validation/EAGT_Canonical_Validation.txt` records 95 mypy sources and a maximum causal-probe difference of 5.96046448e-08; it is an earlier run, not a conflicting threshold. All three comparisons use synthetic data. They include duplicate edges, self-loops and empty/zero-degree cases as applicable. Their numerical maxima are observations, not expected bitwise constants. Do not use `tests/benchmark_btg_streaming.py` as a dataset-free test. No historical training, real BTG inference or checkpoint access is necessary for A.

## 5. Frozen data and artifact access

The code archive does not include raw datasets, predictions, model checkpoints, the derived BTG index, split masks or all historical audit gates. Acquire approved artifacts separately. A public dataset link is not proof that a current download has the same bytes as the experimental release.

| Source | Provider and citation | Required local placement |
| --- | --- | --- |
| Elliptic++ KDD 2023 | [Official project](https://github.com/git-disl/EllipticPlusPlus), [paper](https://doi.org/10.1145/3580305.3599803) | `data/raw/elliptic_pp/actors/` and `data/raw/elliptic_pp/transactions/` |
| DIAM Ethereum-S and Ethereum-P | [Official original distribution](https://github.com/TommyDzh/DIAM), [paper](https://doi.org/10.1145/3627673.3679707) | `data/external/diam/original/EthereumS/data.pt` and `EthereumP/data.pt` under that original directory |
| DIAM Bitcoin-M | [Author-provided NPZ mirror](https://huggingface.co/datasets/Tommy-DING/crypto-illicit-account-detection-multigraphs) | `data/external/diam/original/BitcoinM/BitcoinM_graph_dict.npz` |
| Bitcoin Temporal Graph | [Figshare v3](https://doi.org/10.6084/m9.figshare.26305093.v3), [data descriptor](https://doi.org/10.1038/s41597-025-04684-8) | Frozen EAGT-derived files under `data/external/bitcoin_temporal_graph/`; not supplied directly by Figshare in the ready-to-run EAGT binary format |

Elliptic++ actor files: `AddrAddr_edgelist.csv`, `AddrTx_edgelist.csv`, `TxAddr_edgelist.csv`, `wallets_classes.csv`, `wallets_features.csv`. Transaction file: `txs_features.csv`. Verify actor hashes and sizes in `configs/datasets/elliptic_pp_actors.yaml`; other inputs must be checked against original manifests. The DIAM frozen source hashes and expected schema are in `DATASETS` in `src/training/diam.py`. Do not substitute NPZ versions for the two expected PT files. Never deserialize untrusted PT files; the historical loader requires trusted exact-byte datasets and checkpoints.

BTG requires `btg_edges_abr.bin` and `incidence_index/` containing `manifest.json`, `offsets.u64`, `edge_ids.u32`, `incidence_reveal.u32`, `edge_ids_by_reveal.u32`, `reveal_by_alias.u32`, `neighbor_by_reveal.u32` and `out_prefix_by_reveal.u32`. The edge records are little-endian uint32 triples (a, b, reveal). The four frozen primary-file digests and derived-index digests are enforced in `src/training/diam.py`. The edge/offset/incidence binaries together occupy about 57.5 GB (decimal); originals, caches, results and temporary storage materially increase disk requirements. The prior guide recommends substantially more than 116 GB for the full historical workspace; verify the actual local space requirements before any reconstruction. No universal RAM, GPU or elapsed-time guarantee is provided.

The legacy fingerprint registry `configs/audited_artifacts.json` is required by `_audited_fingerprint` in `src/training/diam.py` when accepting historical DIAM batches and legacy BTG evaluation checkpoints. It was absent from the inspected code-only ZIP but has been restored byte-for-byte from two retained packages. All 691 entries match historical audit records (676 DIAM batches and 15 completed BTG evaluations). Its original SHA-256 is `cbeb38cc65ab6c7184fb47f5a46cc773d725dac6a212576b33daa0944bc542b4`; see [the recovery record](review_evidence/PROVENANCE_RECOVERY.md). This verifies consistency of the recovered records, not the current bytes of the underlying files. Do not synthesize an empty registry or create guessed digests. The synthetic tests and read-only statistical analyzer do not require legacy cache reuse.

## 6. Route B — reproduce archived analyses

### 6.1 Required input bundle

Place authorized files at their exact relative paths, without modifying names or bytes:

| Artifact | Required locations/count |
| --- | --- |
| Elliptic++ prediction CSVs | `results/predictions/<model-directory>/<prefix>_seed_<seed>_<split>_temporal_all.csv`: 135 = 8 main models × 5 seeds × 3 splits + 15 transductive diagnostic files |
| DIAM prediction CSVs | `results/predictions/diam_{ethereum_s,ethereum_p,bitcoin_m}_causal_graphsage/seed_<seed>_<split>.csv`: 45 |
| BTG evaluation NPZs | `results/checkpoints/btg_exact_causal_graphsage/seed_<seed>_<split>_evaluation.npz`: 15, not PT weights |
| Elliptic++ canonical modeling index | `splits/elliptic_pp_actors_temporal_v1_modeling.csv`: 920,691 canonical rows |
| Novel-wallet masks | `__review__/novel_wallet_{validation,test_near,test_far}_ids.txt`: 3 (17,878 / 38,508 / 55,148 IDs in the archived audit) |
| Historical review inputs | `review_evidence/SHA256SUMS_review_inputs.txt`: 196 recovered historical digests; three masks require membership verification (see below). Original `review_manifest.json` and cache-manifest coverage are not available. |
| Reference aggregate outputs, input/output digests and run logs | Original archive paths and manifest identifiers, to compare against the new output |

The complete main-analysis preflight expects 199 prediction/index/mask files. Seeds: 42, 123, 2026, 2027, 2028. Splits: `validation`, `test_near`, `test_far`. Model directories and prefixes come from `ELLIPTIC_MODELS` in `scripts/review/analyze_archived_predictions.py`. Binary CSVs require integer `modeling_row_id` (Elliptic++) or `node_id` (DIAM), `target`, `score` and `prediction`. BTG NPZs are loaded with `allow_pickle=False`; the code validates seed/split, label/probability alignment and predictions. Raw graph data and PT weights are not needed to execute these read-only analyses.

#### Verify recovered prediction and index digests

The original `review_manifest.json` was not found. On 2026-12-21 the maintainer reported successful membership checks for all three current masks and 120 strict-causal archived novel-wallet prediction files. The three verified current mask digests are now preserved separately in `review_evidence/SHA256SUMS_verified_masks.txt`; they are not recovered historical hashes. Verify them with the same checksum command as the score/index manifest (substitute the mask manifest path). A later recovery consolidated 195 exact historical prediction digests from the retained review run and the independently recorded modeling-index digest; cross-checks against other archived analyses are documented in [PROVENANCE_RECOVERY.md](review_evidence/PROVENANCE_RECOVERY.md). These 196 entries cover the analyzer's entire expected file grid except the three masks. No cache hash, mask byte hash, or original manifest has been fabricated.

On GNU/Linux:

```sh
sha256sum -c review_evidence/SHA256SUMS_review_inputs.txt
```

Portable equivalent (Linux, macOS, Windows):

```sh
python -c "import hashlib,pathlib; manifest=pathlib.Path('review_evidence/SHA256SUMS_review_inputs.txt'); rows=[line.split('  ',1) for line in manifest.read_text(encoding='utf-8').splitlines() if line.strip()]; bad=[p for h,p in rows if not pathlib.Path(p).is_file() or hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()!=h]; print('Checked:',len(rows),'Failures:',bad); raise SystemExit(bool(bad))"
```

Require all 196 entries to match before using them. The original generic `review_manifest verify` command cannot authenticate an absent historical manifest. A later `freeze` may record current bytes but does not substitute for historical evidence.

#### Validate novel-wallet mask membership

After the verified modeling-index hash passes, reconstruct membership independently from the full index: include unlabeled addresses when determining whether a wallet was observed in an earlier split; select only labeled observations for the masks. The following read-only check applies the canonical chronological policy and checks the recorded counts and exact row-ID membership. It does not check an unrecovered historical mask file hash. Run in a POSIX shell or WSL2; native PowerShell users can pass the same Python body to `python -` using a single-quoted here-string.

```sh
python - <<'PYMASK'
from pathlib import Path
import pandas as pd

root = Path(".")
idx = pd.read_csv(
    root / "splits/elliptic_pp_actors_temporal_v1_modeling.csv",
    usecols=["modeling_row_id", "address", "split", "is_labeled"],
    dtype={"address": "string"},
)
if len(idx) != 920691 or not idx.modeling_row_id.is_unique:
    raise SystemExit("Modeling index row contract failed")
counts = {"validation": 17878, "test_near": 38508, "test_far": 55148}
seen = set()
for split in ("train", "validation", "test_near", "test_far"):
    frame = idx.loc[idx.split == split]
    wallets = set(frame.address.astype(str))
    novel = wallets - seen
    if split in counts:
        expected = set(frame.loc[
            (frame.is_labeled == 1) & frame.address.astype(str).isin(novel),
            "modeling_row_id",
        ].astype(int))
        path = root / "__review__" / f"novel_wallet_{split}_ids.txt"
        ids = [int(v) for v in path.read_text(encoding="utf-8").split()]
        if len(expected) != counts[split] or len(ids) != len(set(ids)) or set(ids) != expected:
            raise SystemExit(f"{split}: novel-wallet mask mismatch")
        print(f"{split}: {len(ids)} IDs; membership PASS")
    seen.update(wallets)
print("NOVEL MASK MEMBERSHIP: PASS")
PYMASK
```

If a mask is missing, reconstruct the same membership into a separate, new mask directory, write sorted unique row IDs one per line, record the new file hashes and pass that directory as `--novel-dir` to the main analyzer. Do not claim that the new serialization is byte-identical to an unavailable historical mask. Existing structural feature caches are outside this recovered score/index manifest; baseline-feature provenance remains limited.

### 6.2 Run the statistical analyses

Use a new, unused output path each time, for example `results/review_reproduction` on a clean review workspace. Run from the project root. Do not use `--allow-partial`, `--exploratory` or `--overwrite` to replicate the full paper protocol.

```sh
python -m scripts.review.analyze_archived_predictions --modeling-index splits/elliptic_pp_actors_temporal_v1_modeling.csv --novel-dir __review__ --bootstrap 1000 --rng-seed 20261207 --out-dir results/review_reproduction
python -m scripts.review.diam_bootstrap_ci --bootstrap 2000 --rng-seed 20261208 --out-dir results/review_reproduction/diam_bootstrap
python -m scripts.review.diam_horizon_contrasts --bootstrap 2000 --rng-seed 20261208 --reference 0.10 --out-dir results/review_reproduction/diam_contrasts
python -m scripts.review.diam_horizon_contrasts --bootstrap 2000 --rng-seed 20261208 --reference 0.01 --out-dir results/review_reproduction/diam_contrasts
python -m scripts.review.elliptic_calibrated_ap --modeling-index splits/elliptic_pp_actors_temporal_v1_modeling.csv --out-dir results/review_reproduction/calibrated_ap
```

The main analysis writes `review_summary.md`, `run_info.json`, CSVs and PNGs. Check `complete=true`, `protocol=full`, `elliptic_resampling=timestep_blocks` and no missing inputs in `run_info.json`. Main analysis uses 1,000 timestep-block bootstrap replicates with the specified seed; DIAM bootstrap/contrast scripts use 2,000 observation resamples, exploratory independent split resampling, and do not account for graph dependence or checkpoint-selection uncertainty. The 1% calibrated-AP contrast is a sensitivity analysis. The per-step calibration script produces 760 rows (8 models × 5 seeds × 19 timesteps) at q=0.10. Keep archived scores and original manifest files read-only; outputs are new files.

### 6.3 Connect outputs to the manuscript

The following map distinguishes directly recalculable analyses from evidence that must be supplied in aggregate or reproduced with additional inputs. File paths in the right column are relative to the corresponding output directory from §6.2 unless stated otherwise. Figures in the manuscript may have been assembled from these results; the scripts do not guarantee an identical typeset figure.

| Manuscript item | Evidence or output |
| --- | --- |
| Tables 1–2; dataset sizes, partitions, prevalence | Dataset and split manifests, canonical modeling index and frozen DIAM/BTG contracts; no single script generates the manuscript tables verbatim |
| Table 3; original55, strict9, feature-set comparison; §7.2 absolute-time ablation | Archived `results/review_baselines/elliptic_pp/per_seed_metrics.csv`, `summary.csv` and `run_info.json`; standalone comparison refits classical baselines, see Route C |
| Tables 4–5; eight main models and exploratory paired intervals | `elliptic/seed_summary.csv`, `elliptic/per_seed_metrics.csv`, `elliptic/bootstrap_ci.csv`; select the stated scope and exclude the diagnostic from the eight-model comparison |
| Table 6 and Figure 1; temporal regimes and calibrated AP | `elliptic/per_timestep.csv`, `elliptic/ap_per_timestep.png`; `calibrated_ap/calibrated_ap_per_timestep.csv`, `calibrated_ap/calibrated_ap_by_period.csv`; combine with archived regime results as needed for ROC-AUC |
| Table 7 and Figure 2; DIAM model vs degree baselines | `diam/horizon_summary.csv`, `diam/ap_auc_prevalence.png` for GraphSAGE only; original degree-baseline summary/per-seed metrics needed for the comparators and final figure |
| Table 8; DIAM GraphSAGE observation-bootstrap metrics and horizon contrasts | `diam_bootstrap/graphsage_bootstrap_ci.csv`, `diam_bootstrap/graphsage_horizon_differences.csv`, `diam_contrasts/graphsage_horizon_contrasts.csv`, `diam_contrasts/graphsage_horizon_contrasts_q0.01.csv` and their manifests |
| Table 9; BTG macro-F1, accuracy, majority baseline | `btg/per_seed.csv` from NPZs; archive of degree-baseline aggregate results needed for corresponding comparator rows |
| Table 10 and Figure 3; BTG per-class results and confusion matrices | `btg/per_class.csv`, `btg/class_summary.csv`, `btg/mean_confusion.csv`, `btg/mean_confusion.png` |
| Table 11; real BTG reduction checks | Historical benchmark records and checkpoint-specific measurements; not regenerated by the synthetic probes |

For BTG, macro-F1 uses the fixed class order BET, EXCHANGE, GAMBLING, INDIVIDUAL, MINING, PONZI, RANSOMWARE, including classes absent from a given target split. Distinguish this metric from present-class macro-F1 and balanced accuracy over supported target classes. Reference five-seed means: validation 0.21946863, near 0.15526791, far 0.13298194. The 15 NPZs contain 66,560 predictions and 465,920 probabilities. The repaired aggregate had 15 unique seed/split keys; the original 17-row CSV included two identical validation duplicates. Its duplicated mean would be 0.22291644 rather than the 0.21946863 matching Table 9. This confirms numerical agreement, not historical proof of which file was originally used. Preserve the original aggregate backup and original/corrected digest records.

Compare seed-level values, sample counts, labels, split identities and aggregated rounded results before drawing conclusions. Original classical comparator scores were not retained in the supplied review archive, so paired GraphSAGE-vs-classical intervals and exact reanalysis of every classical score cannot be claimed. Do not create synthetic substitutes for missing archival evidence. New run manifests demonstrate present inputs/outputs, not complete historical provenance.

## 7. Route C — optional independent regeneration (may be expensive)

This section documents entry points rather than asking a reviewer or maintainer to repeat the months-long neural campaigns. Use a separate copy, inspect each command's `--help` and corresponding config first, and stop on missing immutable inputs or gates. Training and preparation commands can write outputs.

Elliptic++ preparation and audits:

```sh
python -m src.audit.dataset_audit --config configs/datasets/elliptic_pp_actors.yaml
python -m src.data.temporal_split --config configs/experiments/temporal_split.yaml
python -m src.audit.split_validator --config configs/experiments/temporal_split.yaml
python -m src.data.modeling_index --config configs/experiments/modeling_index.yaml
python -m src.audit.feature_temporal_audit --config configs/experiments/feature_temporal_audit.yaml
python -m src.audit.causal_graph_reconstruction_audit --config configs/experiments/causal_graph_reconstruction_audit.yaml
python -m src.data.build_strict_causal_actors --config configs/datasets/elliptic_pp_strict_causal.yaml
python -m src.audit.strict_causal_audit --config configs/experiments/strict_causal_audit.yaml
```

The original split, feature, graph and strict-causal configurations specify their required source/output paths. The eight-model training workflow uses:

```sh
python -m src.training.strict_causal_classical_baselines --config configs/experiments/strict_causal_classical_baselines.yaml
python -m src.training.strict_causal_mlp --config configs/experiments/strict_causal_mlp.yaml
python -m src.training.strict_causal_graphsage --config configs/experiments/strict_causal_graphsage.yaml
python -m src.training.strict_causal_hgt --config configs/experiments/strict_causal_hgt.yaml
python -m src.training.strict_causal_temporal_transformer --config configs/experiments/strict_causal_temporal_transformer.yaml
python -m src.training.strict_causal_graph_temporal_experiment --config configs/experiments/strict_causal_graph_temporal.yaml
```

The earlier classical original-feature diagnostic also has `src.training.classical_baselines` with `configs/experiments/classical_baselines.yaml`. Later runners require historical result-audit gates from preceding stages; for instance T18 requires a passed T17 audit, and the sequence depends on the archived T15 transductive diagnostic. Not every historical gate-generation script is retained. Restore valid historical gate files under `results/reproducibility/` as required by the YAMLs; never manufacture a PASS. The source does not establish a complete end-to-end reconstruction of all historical runs.

DIAM and BTG preparation/training commands:

```sh
python -m src.training.diam --help
python -m src.training.diam --dataset ethereum-s --prepare-only
python -m src.training.diam --dataset ethereum-s
python -m src.training.diam --dataset ethereum-p
python -m src.training.diam --dataset bitcoin-m
python -m src.training.diam --dataset bitcoin-temporal-graph --prepare-only
python -m src.training.diam --dataset bitcoin-temporal-graph --seed 42
```

BTG execution may take much longer than source validation or statistical reanalysis. Replace the example seed only for an explicitly planned independent rerun; omit `--seed` to request all configured BTG seeds. `--evaluate-only` and `--test-far-only` can be very expensive, require compatible saved checkpoints and are not Route B. Missing or altered frozen derived indices are rejected; obtain the verified originals. Legacy cache fingerprints establish identity, not independent proof of each incident edge time.

The following are classical-comparison scripts that may fit models or build caches; they are **not** read-only archived-score reanalysis:

```sh
python -m scripts.review.elliptic_price_of_strictness
python -m scripts.review.degree_baselines diam --dataset all
python -m scripts.review.degree_baselines btg
```

These require frozen data/configurations and the corresponding historical metrics/feature-cache inputs; advanced users should examine the fixed output paths before use. Keep original comparison summaries and manifests even if re-running these scripts is possible.

## 8. Reporting, limits and publication checklist

Record release tag/commit and DOI when assigned; operating system, Python, all installed packages, device, seeds, commands, input/output hashes, wall time, pass/fail results and deviations. The reference package snapshot is supplied separately from the original code-only archive and must be included in the new release manifest. Retain original reference data and manifests separately from generated outputs. New BTG provenance binds model weights and ordered observations; new DIAM cache provenance binds sources, configuration, split arrays and file hashes. Per-file atomic replacement is not a multi-file transaction or a power-loss guarantee. Concurrent writers are unsupported. The stratified BTG alias audit is sampled, not exhaustive. No cross-platform bitwise guarantee or full retrospective causal proof is claimed.

Before depositing a public software release, maintainers should:

1. Retain the recovered original `configs/audited_artifacts.json`, the recovered analysis input digests and their recovery record. Verify current prediction/index hashes and mask membership using Route B. Preserve the later packaging validation log and identify its exact source revision. Provide access to authorized reference predictions and aggregate scientific results with file-level integrity metadata; document restrictions and remaining historical limits.
2. Confirm the software copyright holders and license in the proposed `LICENSE`, and compare the third-party notice with the exact original PyG 2.8.1 distribution license/copyright notice for the redistributed source evidence. The existing MIT metadata is not a substitute for the actual license and rights clearance. Confirm the original dataset terms before distributing row-level derivatives, labels, scores or checkpoints.
3. Confirm the creators and publication metadata of the supplied draft `CITATION.cff` and `.zenodo.json` before public release; [Zenodo prioritizes its JSON file if both are present](https://help.zenodo.org/docs/vcs/describe-software/). Do not invent ORCID, paper DOI, affiliations or author order.
4. Use a new clean staging tree for GitHub; exclude raw data, huge BTG indices, local environments, checkpoints, private reports, caches, credentials and machine-specific files or sensitive log lines. Retain original audit copies privately if a public log needs redaction. Keep only authorized aggregate outputs and metadata in version control. Set Git attributes to preserve exact bytes of hashed files across OS checkouts; validate from a fresh checkout. Do not commit the prior ZIP inside the repository.
5. Rebuild the release manifest once after approved additions and documentation changes, compare all executable source hashes to the canonical baseline, verify all staged files and run Route A on the reference host. Do not recalculate dataset hashes or rewrite historical provenance to make checks pass. Update the documentation and manuscript package statements if the released file count/digest changes.
6. Create the GitHub repository initially in a preparation state. After rights and editorial anonymity requirements are resolved, enable the [Zenodo GitHub integration](https://docs.github.com/en/repositories/archiving-a-github-repository/referencing-and-citing-content) for the public repository, then create a tagged [GitHub release](https://help.zenodo.org/docs/vcs/archive-software/vcs-upload/). Inspect the archived software, verify its contents and metadata, and cite the version-specific DOI in the manuscript. Do not assume additional GitHub release assets are included in the source snapshot; verify the deposited files. Large or restricted research artifacts may require a separate authorized repository or deposit; link only actual records.

Publication of a code release is not equivalent to publication of all research data. If artifacts cannot be redistributed, state the practical access/reconstruction procedure and the verification limits rather than promising full reproducibility from the source ZIP alone.
