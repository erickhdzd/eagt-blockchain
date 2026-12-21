# Recovery of historical artifact fingerprints

Recovered on 2026-12-21 from retained archives; this is a new recovery record, not a contemporaneous experiment manifest. No datasets, model training, inference, or historical data writes were performed.

## Restored registry

`configs/audited_artifacts.json` is the exact original byte sequence from two retained packages. Its SHA-256 is `cbeb38cc65ab6c7184fb47f5a46cc773d725dac6a212576b33daa0944bc542b4`. All 691 entries agree with the retained audit logs: 676 Ethereum-S cache batches (260 train, 61 validation, 133 near, 222 far) and 15 BTG evaluation files. This establishes consistency among historical records, not a fresh verification of the current artifact bytes.

| Source archive or log | SHA-256 |
| --- | --- |
| `EAGT_Fase2_Candidato_Final.zip` | `2964e2a90ce80914c7c55df0257c392eeb68d466d122a25bdf6d709749839430` |
| `EAGT_Recuperacion_Integral_Sin_Supresiones.zip` | `d10b238e94d6e4c8b1de3faf839935b626a03639925afee9e86d5d9ba294ea54` |
| `EAGT_DIAM_Cache_Audit.txt` | `6121dc57ccc3aee66492121e68c80046529ce0c217d9ba8585829de33069a2e8` |
| `EAGT_Checkpoint_Audit.txt` | `d8bfc76cd4c05b319b2075ab691a24c17ff85792f6b0a378c293e0e8ae16e90e` |
| `EAGT_Inventario_20261210_124612.zip` | `a5540b976fd10308a3851e0943ed6a1bb1926e052b11bb28090b5c117bfed060` |

## Recovered archived-analysis input digests

`review_evidence/SHA256SUMS_review_inputs.txt` consolidates the exact 195 historical prediction hashes from the inventory archive check_v8 run log and the modeling-index hash from the calibrated AP and index-freeze manifests. The 120 main Elliptic++ score files also agree with calibrated AP records; the 45 DIAM files agree with bootstrap and horizon-contrast manifests; the 15 BTG evaluation files agree with the restored registry. The 15 transductive score files are recorded in check_v8. The 196 paths exactly match the canonical analyzer’s required files excluding the three novel-wallet masks. The source run was a row-bootstrap check, not a full temporal-block/novel-wallet run.

| Original member inside EAGT_Inventario_20261210_124612.zip (under snapshot/) | SHA-256 |
| --- | --- |
| `results/review_analysis/check_v8/run_info.json` | `a6d84e1f1596fffafb46d47f9661afb3c250b946e6140f81cadd41468411925c` |
| `results/review_analysis/elliptic/calibrated_ap_manifest.json` | `2a4062fc8a20b1ac00577faf96813ea026c9a6b84aabd0de119a827ba8d34ed8` |
| `results/review_analysis/diam/graphsage_bootstrap_manifest.json` | `cb77977b87262448ab1c217f6daaa15d409772f3909740168dac134948327e34` |
| `results/review_analysis/diam/graphsage_horizon_contrasts_q0.01.manifest.json` | `bde38f28e52a8a8499d12bd6d45c2606de222db4b5ebeb9efc89dc92e2352b6a` |
| `splits/elliptic_pp_actors_temporal_v1_freeze.json` | `54c1765a09e4ddf6aea04490571dc074c9efe34530e7365d90889b4449410fe8` |

## Remaining verification

The original `review_manifest.json` and historical mask byte hashes were not found. Do not invent them. Novel-wallet membership is reproducible from the verified modeling index by considering every wallet (including unlabeled rows) in earlier chronological splits and retaining IDs of labeled observations from unseen wallets. Expected mask counts: validation 17,878; near 38,508; far 55,148. Compare existing mask membership with this reconstruction; if unavailable, reconstruct in a separate new location and identify the new bytes explicitly. The recovered prediction/index digest list does not certify baseline feature caches, scores missing from the historical archive, the original mask bytes, or complete historical causality.

Run from the project root:

```sh
sha256sum -c review_evidence/SHA256SUMS_review_inputs.txt
```

The legacy registry can likewise be compared against any available local cache/evaluation files. Preserve original records and never replace recorded digests merely to pass a current verification.

## Maintainer verification, 2026-12-21

The maintainer subsequently reported matching mask membership for all three splits and 120 strict-causal novel-wallet prediction files. The three present-day mask digests are retained in `SHA256SUMS_verified_masks.txt`. These are newly observed digests, not recovered historical mask hashes. No training, inference or file modification was reported. The original generic review manifest remains unavailable.

The maintainer also provided the current digest listing for all 120 strict-causal novel-wallet prediction files. These entries are retained as `SHA256SUMS_verified_novel_predictions.txt`; they are current observed checksums rather than contemporaneous training-time digests.
