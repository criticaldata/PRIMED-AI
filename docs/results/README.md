# Sanitized result artifacts

Aggregate-only copies of the local result JSONs backing the numbers in the top-level
README — per-example predictions and checkpoints stay local (`results/` and `probes/`
are gitignored), so this is what reviewers can diff without data access.

Written by `scripts/export_result_bundle.py`, which strips the per-example
`predictions` / `predictions_val` blocks from the missing-modality JSON and copies the
rest verbatim. `SHA256SUMS` covers both these files and the local raw artifacts
(manifest, the four canonical checkpoints, the full missing-modality JSON); verify a
reproduction from the repo root with:

```bash
shasum -c docs/results/SHA256SUMS
```

Lines for local raw artifacts fail with "No such file" until you have rebuilt them —
that is the checklist of what your reproduction still has to produce.

One caveat on what a pass certifies: probe training is not bit-reproducible across
machines (the same manifest and seed give different checkpoint bytes), so the four
checkpoint lines and the raw `results/missing_modality.json` line only pass on the
machine that last regenerated this bundle. On an independent rerun expect those five to
fail even when every reported number matches — the manifest line and the `docs/results/`
lines are the ones that certify a reproduction.

## Provenance per file

The files here do not all come from one run. Until #111 regenerates the single-split
files, they trace to two different manifests:

| File | Manifest | Rows | Producer |
|---|---|---:|---|
| `missing_modality.metrics.json` | legacy `81694c9b…` | 1,208 | fused checkpoint `7cae4f92…` |
| `fairness_metrics.json` | legacy `81694c9b…` | 1,208 | fused checkpoint `7cae4f92…` |
| `calibration_full.json` | legacy `81694c9b…` | 1,208 | fused checkpoint `7cae4f92…` |
| `calibration_echo_dropped.json` | legacy `81694c9b…` | 1,208 | fused checkpoint `7cae4f92…` |
| `calibration_ecg_dropped.json` | legacy `81694c9b…` | 1,208 | fused checkpoint `7cae4f92…` |
| `baseline_gap.json` | legacy `81694c9b…` | 1,208 | all four probes |
| `failure_report.fused.json` | legacy `81694c9b…` | 1,208 | fused checkpoint `7cae4f92…` |
| `failure_report.ridge.json` | legacy `81694c9b…` | 1,208 | harness Ridge |
| `pooling_ablation.json` | corrected `cfb7664f…` (and clip-16 `09eed550…`) | 1,184 | #88 pooled and clip-16 fused probes |
| `cohort_sensitivity.json` | none: live BigQuery query (#90) | 1,180 at ±24 h | `run_cohort_sensitivity.py` |

The manifest line in `SHA256SUMS` is also the legacy `81694c9b…`. The legacy manifest is the
pre-#75 build that still holds range-upper-bound (`lvef_upper` = 100) labels. The corrected
manifest drops those, leaving 1,184 rows. The live ±24 h BigQuery query now returns 1,180 of
those 1,184 pairs unchanged (four old studies are no longer in the source), as recorded in
`cohort_sensitivity.json`.

To regenerate every single-split file on the corrected manifest, run this from the repo
root on a machine with the data:

```bash
make results-bundle   # = python scripts/regenerate_result_bundle.py --manifest data/processed/echo_hubert_manifest.parquet
```

The runner refuses the legacy manifest and anything that isn't 1,184 rows with hash
`cfb7664f…`. It then retrains the four probes and re-runs every evaluation in this
directory. Finally it re-exports the bundle and fails unless `SHA256SUMS` verifies and
every JSON computed from a manifest names `cfb7664f…`. Update this table in the same PR
that commits the regenerated files.

## Which model produced which file

The missing-modality, fairness, calibration and `failure_report.fused.json` files score the
cross-attention fused checkpoint (`probes/fused/cross_attn_fused.pt`, SHA-256 `7cae4f92…`
until #111 lands). `baseline_gap.json` scores all four probes on the same test frame. The
last two rows of the table above come from separate runs, not from this checkpoint.
`failure_report.ridge.json` comes from the harness's own Ridge on concatenated
embeddings with absent modalities zeroed at inference.

That is a different model, and it disagrees sharply on the dropped conditions — the ridge
report puts drop-echo MAE at 117.5 where the fused checkpoint gives 20.54 — so the two
must never share a table. Both committed copies carry a `provenance` block naming their
producing model.

`failure_report.fused.json` is the file the paper figures should be built from: the same
three views computed off the fused checkpoint's own per-example predictions, with no model
fitted in between — its provenance names the canonical checkpoint (`7cae4f92…`) and
manifest. Regenerate it with

```bash
python scripts/run_failure_analysis.py --predictions results/missing_modality.json
python scripts/export_result_bundle.py
```

on a machine that has the manifest and the raw `results/`.

## Cohort sensitivity

`cohort_sensitivity.json` is the aggregate-only D07 (#62) BigQuery result. It records
the full exclusion funnel for the canonical ±24-hour rule, the ±48-hour and
same-admission sensitivity cohorts, frozen-embedding coverage, query-cost estimates,
the fixed pairing decision, and the four-row live-source drift relative to the corrected
1,184-row local manifest. It contains no patient- or study-level identifiers.

## Echo pooling ablation

`pooling_ablation.json` is the aggregate-only E12 (#77) comparison of the pooled echo
manifest against a controlled clip-16 manifest. It records validation metrics, real-data
attention spread, manifest/checkpoint hashes, and the decision to keep pooled embeddings
canonical. Local manifests, checkpoints, run metadata, and per-example outputs remain
gitignored.
