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

## Which model produced which file

Every file here scores the cross-attention fused checkpoint
(`probes/fused/cross_attn_fused.pt`, SHA-256 `7cae4f92…`) **except**
`failure_report.ridge.json`, which comes from the harness's own Ridge on concatenated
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

## Valve label audit

`valve_label_audit.json` is the aggregate-only D10 (#92) audit of
`mimiciv_echo.structured_measurement` as a study-level label source for aortic stenosis,
mitral regurgitation and tricuspid regurgitation. It records the valve field inventory
(fill rates, grade vocabularies, a bound and sentinel check on the numeric fields), the
label rules, and coverage and positives per condition on every structured TTE, on the
echo studies with video at several nearest-ECG windows, and on the paired cohort rebuilt
live with `build_cohort.py`'s SQL (±24 h, ±48 h, same admission). The live ±24 h rebuild
has 1,180 rows, so counts on the 1,184-row local manifest can differ by a few. It contains
no patient- or study-level identifiers. Regenerate it with

```bash
python scripts/audit_valve_labels.py --project "$GCP_PROJECT_ID"
```

Two things to keep in mind when reading the aortic stenosis block:

- The Doppler rule is mostly a source of negatives. On the ±24 h paired cohort the grade
  field alone labels 135 studies, 51 of them positive (prevalence 0.378). Adding the rule
  labels 900, 57 positive (0.063): 6 more positives and 759 more negatives. Peak velocity
  is recorded in 84.9% of those studies, valve area in 18.2% and mean gradient in 21.1%,
  so most of the added negatives rest on velocity alone. Velocity alone misses low-flow
  low-gradient stenosis, which is concentrated in patients with a low ejection fraction.
  A stricter negative definition (one that also needs an area or a mean gradient) is a
  question for the label builder (#94), not for this audit.
- A grade of "Present - not quantified" or "Cannot exclude" stays unlabelled whatever was
  measured (`n_ungraded_present`, 1,143 of all TTE studies). The rule applies to a blank
  grade only.

The audit stops if any study has more than one row for a field, since the per-study pivot
would otherwise keep one of them silently.

## Echo pooling ablation

`pooling_ablation.json` is the aggregate-only E12 (#77) comparison of the pooled echo
manifest against a controlled clip-16 manifest. It records validation metrics, real-data
attention spread, manifest/checkpoint hashes, and the decision to keep pooled embeddings
canonical. Local manifests, checkpoints, run metadata, and per-example outputs remain
gitignored.
