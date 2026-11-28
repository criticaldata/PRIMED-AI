# Label-quality audit (Task A)

A small clinician review of the LVEF labels behind Task A. One echo-trained reader looks at
50 studies; a senior adjudicator looks only at the cases where the reader and the recorded
label disagree. The aim is an upper bound on the label error rate where a wrong label would
hurt most (near the EF≤40% cutoff, and where the model is badly off). It is not a relabeling
of the cohort.

**No patient data lives in this repo.** The committed pieces are docs, code, tests on
synthetic data and two empty templates. Everything generated from MIMIC goes to
`annotation/output/`, which is gitignored.

## The pieces

| # | What | Where |
|---|------|-------|
| 1 | Study protocol | [protocol.md](protocol.md) |
| 2 | Guide for the reader | [annotator_guide.md](annotator_guide.md) |
| 3 | Labeling sheet (empty template) | [`annotation/templates/labeling_sheet_template.xlsx`](../../annotation/templates/labeling_sheet_template.xlsx) |
| 4 | Adjudication sheet (empty template) | [`annotation/templates/adjudication_sheet_template.xlsx`](../../annotation/templates/adjudication_sheet_template.xlsx) |
| 5 | Sampling and scoring scripts | [`scripts/annotation/`](../../scripts/annotation/) |
| 6 | Onboarding checklist | [onboarding.md](onboarding.md) |

## Workflow

select → read → score → adjudicate → score → summary

```bash
pip install -e ".[annotation]"
```

Rebuild the empty templates (only needed after changing the sheet layout):

```bash
python scripts/annotation/build_templates.py
```

Draw the 50 cases. This needs the manifest and its per-example predictions, so it runs on a
machine with credentialed data access:

```bash
python scripts/annotation/select_annotation_cases.py --predictions results/missing_modality.json --out annotation/output/
```

That writes `labeling_sheet.xlsx` (goes to the reader), `case_key.parquet` (stays with
whoever scores; it holds the label, prediction and stratum) and `selection_manifest.json`
(input hashes, seed, stratum counts). Add `--practice 3` for a separate practice sheet.
`--predictions` also takes the `kfold_results.json` written by `run_kfold_cv.py` (the k-fold
runner in #86, not merged at the time of writing), in which case the sample is drawn from
the pooled out-of-fold predictions. The script refuses to replace an existing case key
unless you pass `--overwrite`: a sheet that is already with a reader can only be scored
against the key it was drawn with.

When the reader returns the sheet, flag the disagreements:

```bash
python scripts/annotation/score_annotations.py --labels annotation/output/labeling_sheet_completed.xlsx --key annotation/output/case_key.parquet
```

That writes `adjudication_sheet.xlsx` with the flagged cases only. When the adjudicator
returns it:

```bash
python scripts/annotation/score_annotations.py --labels annotation/output/labeling_sheet_completed.xlsx --key annotation/output/case_key.parquet --adjudication annotation/output/adjudication_sheet_completed.xlsx
```

That writes `annotation_summary.json`: counts, rates with exact confidence intervals and
reader/label agreement, with no case or study ids. It is the only output that may be
committed, under `docs/results/`, and only after a person has read it.

## Time budget

- Reader: about 2.5–3 minutes a case, 2–2.5 hours in total.
- Adjudicator: 3–5 minutes a flagged case, roughly 15–30 minutes.
