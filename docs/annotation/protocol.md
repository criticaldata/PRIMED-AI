# Label-audit protocol

## Purpose

Bound the LVEF label error rate where errors matter most: near the EF≤40% cutoff, and in
the studies where the model is badly wrong. The result backs the paper's label-quality and
fairness discussion. This is not a relabeling effort; no label is changed by it.

## Sample

50 studies, fixed seed 42, drawn from the canonical 1,184-row manifest using held-out
predictions only (the test split, or pooled out-of-fold predictions from the k-fold run).

| Stratum | n | Definition |
|---|---|---|
| A, near threshold | 20 | Recorded LVEF in [35, 45], drawn at random |
| B, large model error | 20 | Largest \|prediction − label\| with both modalities present, after removing A |
| C, random control | 10 | Uniform from everything left |

Strata do not overlap. If a stratum cannot be filled, the shortfall is taken from C and is
written to `selection_manifest.json`. The stratum of each case is stored in the key file and
is never shown to the reader.

## Blinding

The reader sees no model prediction and no stratum, and in Mode V does not see the recorded
LVEF. Case order is shuffled with the same seed before case ids (`A01`…`A50`) are assigned,
so neither the order nor the id says anything about the stratum.

## Task

**Mode V, visual estimate (primary).** The reader views the study's clips, A4C and A2C
first, PLAX/PSAX as needed, and records:

- visual EF band: <30, 30–39, 40–49, 50–59, ≥60;
- a point estimate, if confident;
- image quality: good / adequate / poor / non-diagnostic;
- confidence: high / medium / low.

**Mode R, report check (only if report text is available).** The reader is shown the
recorded LVEF and checks it against the echo report, recording whether they match and the
LVEF the report states. We have not confirmed that MIMIC-IV-Echo report text is released;
until someone with BigQuery access confirms it, Mode V is the protocol.

## Disagreement rule

A case goes to adjudication if any of these holds:

- **(a) Gate crossing.** The reader and the recorded label fall on opposite sides of 40%.
  With a point estimate, that is `point ≤ 40` against `label ≤ 40`. With a band only, the
  band has to exclude the label's side: 50–59 and ≥60 cross a label ≤ 40; <30 and 30–39
  cross a label > 40. The 40–49 band contains 40 itself, so on its own it never crosses.
- **(b) Large difference.** |reader point estimate − label| ≥ 10 EF points.
- **(c) Unreliable read.** The reader marked the study non-diagnostic, or confidence low.

In Mode R, a "no" on label-matches-report is also flagged, and "can't tell" counts under (c).

## Adjudication

A senior cardiologist who is not the reader reviews the flagged cases only. They see the
reader's answer, the recorded label and the structured field it came from
(`lvef_measurement`), and decide: label correct, label wrong, or indeterminate, plus the
likely error type when it is wrong. They do not see model predictions or strata; they are
judging the label, not the model.

## Analysis

- Error rate (adjudicated "label wrong" over cases reviewed) per stratum and overall, with
  exact Clopper–Pearson 95% intervals. Unflagged and indeterminate cases count as correct.
- What zero errors would mean: 0 of 50 gives an exact 95% upper bound of 7.1%, and 0 of 20
  gives 16.8%. The rule of three (3/n) is the usual shortcut for these, about 6% and 15%;
  it is a one-sided approximation, so we report the exact values.
- Strata A and B are picked because their labels are the most suspect. The overall rate is
  therefore not an estimate of the cohort-wide error rate; stratum C is the closest thing
  to one, and with n = 10 it is weak.
- Errors cross-tabulated by `lvef_measurement` source.
- Reader-versus-label agreement on the five bands, linearly weighted kappa.
- Contingency: a second reader on a subset is only worth it if the error rate turns out to
  be non-trivial. It is not planned otherwise.

## Time budget

Reader: 2.5–3 minutes a case, 2–2.5 hours in total. Adjudicator: 3–5 minutes a flagged case.

## Data governance

Everyone taking part must be PhysioNet-credentialed and have signed the MIMIC-IV,
MIMIC-IV-Echo and MIMIC-IV-ECG data use agreements. The sheets carry MIMIC study ids.
Completed sheets stay on approved storage and never go into git, email or public cloud
drives. Only the aggregate `annotation_summary.json` may leave that storage.
