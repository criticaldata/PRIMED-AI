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

- visual EF band: <30, 30–40, 41–49, 50–59, ≥60. The edges follow the guideline classes
  (reduced ≤40, mildly reduced 41–49), so a reader who calls a study "about 40" lands on
  the same side of the cutoff as a recorded 40;
- a point estimate, if confident;
- image quality: good / adequate / poor / non-diagnostic;
- confidence: high / medium / low.

**Mode R, report check (not available today).** The reader is shown the recorded LVEF and
checks it against the echo report, recording whether they match and the LVEF the report
states. MIMIC-IV-Echo does not release the report text: 907 of the 7,228 video studies carry
an echo report note id, but none of those ids is in any `mimiciv_note` table (checked in the
D10 audit, #114). The sheet layout and scoring for Mode R stay in the code for a future
release; Mode V is the protocol.

## Disagreement rule

A case goes to adjudication if any of these holds:

- **(a) Gate crossing.** The reader and the recorded label fall on opposite sides of 40%.
  With a point estimate, that is `point ≤ 40` against `label ≤ 40`. With a band only, <30
  and 30–40 are the low side and the other three bands the high side.
- **(b) Large difference.** |reader point estimate − label| ≥ 10 EF points. With a band
  only, the label is more than 5 points outside the reader's band (a band is 10 points
  wide, so this is the same rule without the number). A label of 55 against a band of ≥60
  is not flagged; a label of 25 against 41–49 is.
- **(c) Unreliable read.** The reader marked the study non-diagnostic, or confidence low.

In Mode R, a "no" on label-matches-report is also flagged, and "can't tell" counts under (c).

## Adjudication

A senior cardiologist who is not the reader reviews the flagged cases only. They see the
reader's answer, the recorded label and the structured field it came from
(`lvef_measurement`), and decide: label correct, label wrong, or indeterminate, plus the
likely error type when it is wrong. They do not see model predictions or strata; they are
judging the label, not the model.

Most labels are themselves visual estimates, so a flag often means two readers differ, not
that the label is wrong. The decision rule is fixed in advance so the error rate does not
depend on who adjudicates: **label wrong** only if the adjudicator's own read is 10 or more
EF points from the recorded value, or clearly on the other side of 40%. Anything closer is
within reader variation and is **label correct**. **Indeterminate** is for images that
cannot settle it.

About 40% of the cohort's labels are the low end of a reported range ("40–45%" is labelled
40, ">55%" is labelled 55; see the label-composition note on #117). When the key carries
the high end, the adjudication sheet shows it as `recorded_lvef_upper`, and the 10-point
rule is measured from the range, not from its low end. The cohort builder does not write
that column to the manifest yet, so until it does the column is empty and the adjudicator
should treat a recorded value that is a multiple of 5 as possibly the low end of a range.

## Analysis

- Error rate (adjudicated "label wrong" over cases reviewed) per stratum and overall, with
  exact Clopper–Pearson 95% intervals. Unflagged and indeterminate cases count as correct.
- What zero errors would mean: 0 of 50 gives an exact 95% upper bound of 7.1%, and 0 of 20
  gives 16.8%. The rule of three (3/n) is the usual shortcut for these, about 6% and 15%;
  it is a one-sided approximation, so we report the exact values.
- Strata A and B are picked because their labels are the most suspect. The overall rate is
  therefore not an estimate of the cohort-wide error rate; stratum C is the closest thing
  to one, and with n = 10 it is weak.
- Errors cross-tabulated by `lvef_measurement` source, and by label form (single value
  against low end of a range) when the key carries the range.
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
