# Guide for the reader

## What you are doing

You will look at 50 echo studies and give your visual estimate of the left ventricular
ejection fraction for each. We compare your estimates with the LVEF values recorded in the
dataset, to find out how often those recorded values are wrong.

This matters because the model is trained and graded on the recorded values. If they are
unreliable around EF 40%, so is everything we report about detecting reduced EF.

It should take about 2 to 2.5 hours. You can split it over several sittings.

## Opening a case

Each row of the sheet is one study. `study_ref` is the MIMIC-IV-Echo study id.

MIMIC-IV-Echo stores each study as a folder of DICOM files:

```
files/p<first two digits of patient id>/p<patient id>/s<study id>/<study id>_<clip number>.dcm
```

Find the folder named `s<study_ref>`. If you only have the study id, the
`echo-record-list.csv` file that ships with the dataset maps every study id to its file
paths. Where the files sit on your machine or on project storage depends on how you were
given access; see [onboarding.md](onboarding.md).

Any DICOM viewer that plays cine loops will do. Horos (macOS), Weasis and RadiAnt are free
and work. Open the whole study folder so you can move between clips.

Look at the apical four-chamber and two-chamber views first. Use parasternal long-axis and
short-axis views if the apical views are poor or you want to confirm.

## Filling in the sheet

| Column | What to enter |
|---|---|
| `case_id`, `study_ref` | Already filled in. Locked. |
| `reader_ef_band` | Pick one: <30, 30–40, 41–49, 50–59, ≥60 |
| `reader_ef_point` | Optional. One whole number from 5 to 85 (not a range), only if you are confident in it |
| `image_quality` | good, adequate, poor, or non-diagnostic |
| `confidence` | high, medium, or low: how sure you are of the band |
| `views_used` | Free text, for example "A4C, A2C" |
| `comment` | Free text. Anything that affected your read |
| `reader_initials` | Your initials |
| `date` | The date you read the case |

If you were sent the report-check version of the sheet, it has three more columns:
`recorded_lvef` (filled in), `label_matches_report` (yes, no, or can't tell) and
`report_lvef` (the LVEF the report states).

## Choosing a band

Bands are in EF percentage points: below 30, 30 to 40, 41 to 49, 50 to 59, and 60 or above.
They follow the guideline classes, so 40 itself belongs with reduced EF (30 to 40) and 41
to 49 is mildly reduced.

For a borderline case, pick the band you would put in a clinical report. Don't try to
split the difference. Use the other two fields to say how unsure you are: give a point
estimate (for example 40) and set confidence to medium or low.

The line that matters most to us is 40%, and your band says which side of it you are on:
30 to 40 means "40 or below", 41 to 49 means "above 40". The point estimate stays optional.
Give one only if you would stand behind the number.

## When to mark non-diagnostic

Mark `image_quality` as non-diagnostic and leave the band empty when you could not give an
estimate you would stand behind: no usable view of the left ventricle, endocardium not
visible in most segments, or only a clip or two that does not show systolic function. If
you can estimate but the images are poor, give your estimate and mark quality as poor.

## Three examples

These are invented for illustration and are not real patients.

**Clear normal.** Good apical windows. All walls thicken and move in briskly, and the cavity
is small at end-systole. Band ≥60, point estimate 65, quality good, confidence high.

**Clear reduced.** Dilated ventricle, all walls moving poorly, little change in cavity size
through the cycle. Band <30, point estimate 20, quality adequate, confidence high.

**Borderline.** Adequate images. Function looks mildly to moderately reduced, the apex and
septum move less than the lateral wall, and you would hesitate between "about 40" and
"40 to 45". Band 30–40, point estimate 40, quality adequate, confidence medium. In the
comment: "regional variation, EF near 40".

## Don't

- Don't look up the patient's other records, earlier studies or reports.
- Don't try to guess what a model would say. You are not shown any model output, on purpose.
- Don't change rows you have already submitted.
- Don't email the sheet or put it on a personal cloud drive. Return it through the approved
  storage you were given.

## Questions

Contact `<project contact>`.
