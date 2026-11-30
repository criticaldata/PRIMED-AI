#!/usr/bin/env python3
"""Audit MIMIC-IV-Echo structured measurements as a label source for AS, MR and TR (D10, #92).

Answers three questions with aggregate counts:

1. Which structured fields exist for the aortic, mitral and tricuspid valves, how often each is
   filled, and whether any numeric field carries bound or sentinel values (as #75 found for
   ``lvef_upper``).
2. How many studies a study-level label covers, and how many positives it leaves, on every TTE
   in ``structured_measurement``, on the echo studies that have video, and on the paired
   cohort rebuilt with ``build_cohort.py``'s own SQL (+/-24 h, +/-48 h, same admission).
3. Whether echo report text is linked per study.

One row per study is pulled into memory to be counted. Nothing per-study is written: the only
output is the aggregate JSON, which holds no subject, study or measurement identifiers.

Example:
  python scripts/audit_valve_labels.py --project "$GCP_PROJECT_ID"
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from build_cohort import (
    DEFAULT_MAX_BYTES_BILLED,
    ECG_RECORD_LIST,
    ECHO_STRUCTURED,
    ECHO_STUDY_LIST,
    GIB,
    HOSP_ADMISSIONS,
    build_cte_sql,
    estimate_query_bytes,
    get_client,
)

GRADE_FIELDS = [
    "aortic_stenosis",
    "aortic_regurg",
    "mitral_regurg",
    "tricuspid_regurg",
    "mitral_stenosis",
]
TEXT_FIELDS = [
    "av_leaflets",
    "avr_structure1",
    "mv_leaflets",
    "mvr_structure1",
    "tv_leaflets",
    "tvr_structure1",
]
NUMERIC_UNITS = {
    "av_pk_vel": "m/s",
    "av_mean_grad": "mm Hg",
    "av_pk_grad": "mm Hg",
    "av_area_continuity": "cm2",
    "av_vti": "cm",
    "lvot_vti": "cm",
    "lvot_diam": "cm",
    "tr_velocity": "m/s",
    "tr_mmhg": "mm Hg",
    "mv_ero": "cm2",
    "mv_regurg_vol": "mL",
    "mv_mean_grad": "mm Hg",
}
NUM_FIELDS = list(NUMERIC_UNITS)
# Every field the structured query pivots to one column per study.
PIVOT_FIELDS = GRADE_FIELDS + TEXT_FIELDS + NUM_FIELDS

# --- Label rules, one label per echo study ----------------------------------
# The grades are the echo lab's own vocabulary. The lists cover every value present in TTE
# studies; label_studies() stops on a value it does not know, so a new release cannot slip a
# grade past the rule unnoticed.
AS_POS = (
    "Mod (1.0-1.5cm2)",
    "Mod to severe (0.8-1.0cm2)",
    "Severe (<1.0cm2)",
    "Very severe (>5m/s;>60mmHg)",
    "Severe (<0.6cm2/m2)",
    "Low flow/low gradient severe",
)
AS_SEVERE = (
    "Severe (<1.0cm2)",
    "Very severe (>5m/s;>60mmHg)",
    "Severe (<0.6cm2/m2)",
    "Low flow/low gradient severe",
)
AS_NEG = (
    "Minimal",
    "Mild (>1.5cm2)",
    "None, incr vel high output",
    "None, incr grad from AR/stroke vol",
)
AS_UNGRADED = ("Present - not quantified", "Cannot exclude")
MR_POS = ("Mod [2+]", "Moderate-severe (3+)", "Severe (4+)")
MR_SEVERE = ("Severe (4+)",)
MR_NEG = ("Trivial", "Physiologic", "Mild (1+)", "Mild-moderate (1-2+)")
MR_UNGRADED = ("Present, can't qualify", "Incr MV grad from MR")
TR_POS = ("Mod [2+]", "Mod-severe [3+]", "Severe [4+]", "Torrential [4+++]")
TR_SEVERE = ("Severe [4+]", "Torrential [4+++]")
TR_NEG = ("Trivial", "Physiologic", "Mild [1+]", "Mild-mod [1-2+]")
TR_UNGRADED = ("Present, can't qualify",)

# The aortic stenosis grade is blank in most studies while the Doppler values are not. Where
# the grade is blank (not where it is ungraded: those stay unlabelled), a native valve is
# labelled from the measurements: positive if any criterion holds (the lower bounds of
# moderate stenosis). field -> (comparison, threshold, accepted range); a value of 0 or
# outside the range counts as not recorded.
AS_CRITERIA = {
    "av_pk_vel": (">=", 3.0, (0.0, 7.0)),
    "av_mean_grad": (">=", 20.0, (0.0, 150.0)),
    "av_area_continuity": ("<=", 1.5, (0.0, 6.0)),
}
AV_PROSTHESIS = (
    "Bioprosthesis",
    "CoreValve",
    "Bileaflet mechanical",
    "Evolut",
    "Sapien 3",
    "Mechanical",
    "Edwards-Sapien",
    "AVR homograft",
    "Lotus",
    "Other prosthesis",
    "Single tilting disk",
    "SIngle tilting disc",
    "Ball and Cage",
    "Homograft",
)
MV_DEVICE = (
    "Bioprosthesis",
    "Bileaflet",
    "MitraClip",
    "Mechanical",
    "Sapien 3 TMVR",
    "CardiaAQ-Edwards",
    "Edwards-Sapien",
    "Ball and cage",
    "SIngle tilting disc",
    "PASCAL",
    "Annular ring",
)
# Ranges used only to count implausible values in the field inventory.
PLAUSIBLE = {
    "av_pk_vel": (0.3, 7.0),
    "av_mean_grad": (0.0, 150.0),
    "av_pk_grad": (0.0, 250.0),
    "av_area_continuity": (0.1, 6.0),
    "av_vti": (5.0, 250.0),
    "lvot_vti": (3.0, 60.0),
    "lvot_diam": (1.0, 3.5),
    "tr_velocity": (0.5, 6.5),
    "tr_mmhg": (1.0, 170.0),
    "mv_ero": (0.01, 2.0),
    "mv_regurg_vol": (1.0, 250.0),
    "mv_mean_grad": (0.0, 40.0),
}
# Nearest-ECG windows reported on the video studies, in hours (#102 asks for these).
VIDEO_WINDOWS = ((24, "24h"), (48, "48h"), (168, "7d"), (720, "30d"), (2160, "90d"))
PAIRED_SCENARIOS = (
    ("window_24h", "window", 24.0),
    ("window_48h", "window", 48.0),
    ("same_admission", "admission", 24.0),
)


def build_structured_sql() -> str:
    """One row per TTE study: valve fields pivoted wide, nearest-ECG gap, video link."""
    text = ",\n    ".join(
        f"MAX(IF(measurement='{m}', NULLIF(TRIM(result), ''), NULL)) AS {m}"
        for m in GRADE_FIELDS + TEXT_FIELDS
    )
    rows = ",\n    ".join(f"COUNTIF(measurement='{m}') AS row_{m}" for m in PIVOT_FIELDS)
    numeric = ",\n    ".join(
        f"MAX(IF(measurement='{m}', SAFE_CAST(TRIM(result) AS FLOAT64), NULL)) AS {m}"
        for m in NUM_FIELDS
    )
    return f"""
WITH w AS (
  SELECT subject_id, measurement_id, MIN(measurement_datetime) AS echo_time,
    {text},
    {rows},
    {numeric}
  FROM `{ECHO_STRUCTURED}`
  WHERE test_type = 'tte'
  GROUP BY 1, 2
),
near AS (
  -- Gap to the nearest ECG of the same patient, at any distance.
  SELECT w.measurement_id,
         MIN(ABS(DATETIME_DIFF(g.ecg_time, w.echo_time, SECOND))) AS abs_gap_s
  FROM w
  JOIN `{ECG_RECORD_LIST}` g USING (subject_id)
  WHERE g.ecg_time IS NOT NULL
  GROUP BY 1
),
vid AS (
  SELECT measurement_id, COUNT(DISTINCT study_id) AS n_video_studies
  FROM `{ECHO_STUDY_LIST}`
  WHERE measurement_id IS NOT NULL
  GROUP BY 1
)
SELECT w.*, near.abs_gap_s, IFNULL(vid.n_video_studies, 0) AS n_video_studies
FROM w
LEFT JOIN near USING (measurement_id)
LEFT JOIN vid USING (measurement_id)
"""


def build_video_sql() -> str:
    """One row per echo study with video: structured link, report link, nearest-ECG gap."""
    return f"""
WITH base AS (
  SELECT subject_id, study_id, study_datetime, measurement_id, note_id
  FROM `{ECHO_STUDY_LIST}`
  -- NULLs sort first in BigQuery: without the IS NULL key an unlinked row would win.
  QUALIFY ROW_NUMBER() OVER (
    PARTITION BY study_id ORDER BY measurement_id IS NULL, measurement_id
  ) = 1
),
near AS (
  SELECT b.study_id,
         MIN(ABS(DATETIME_DIFF(g.ecg_time, b.study_datetime, SECOND))) AS abs_gap_s
  FROM base b
  JOIN `{ECG_RECORD_LIST}` g USING (subject_id)
  WHERE g.ecg_time IS NOT NULL
  GROUP BY 1
),
adm AS (
  SELECT DISTINCT b.study_id
  FROM base b
  JOIN `{HOSP_ADMISSIONS}` a
    ON a.subject_id = b.subject_id
   AND b.study_datetime BETWEEN a.admittime AND a.dischtime
)
SELECT b.subject_id, b.study_id, b.measurement_id,
       b.note_id IS NOT NULL AS has_note,
       REGEXP_EXTRACT(b.note_id, r'-([A-Za-z]+)-') AS note_type,
       near.abs_gap_s,
       adm.study_id IS NOT NULL AS in_admission
FROM base b
LEFT JOIN near USING (study_id)
LEFT JOIN adm USING (study_id)
"""


def check_one_row_per_field(w: pd.DataFrame) -> None:
    """Stop if a study has two rows for a pivoted field.

    The pivot takes ``MAX(IF(measurement=..., result))``. With two rows for one field that
    keeps the larger string or number without saying so ("Severe" sorts after "Mild"), so
    the labels are only as good as this check.
    """
    repeated = {
        f: int((w[f"row_{f}"] > 1).sum()) for f in PIVOT_FIELDS if (w[f"row_{f}"] > 1).any()
    }
    if repeated:
        raise ValueError(
            f"studies with more than one row for a field (field: n studies): {repeated}; "
            "MAX() would pick one silently"
        )


def label_studies(df: pd.DataFrame) -> pd.DataFrame:
    """Add study-level labels in place. 1 = positive, 0 = negative, NaN = not labelable."""
    for field, known in (
        ("aortic_stenosis", AS_POS + AS_NEG + AS_UNGRADED),
        ("mitral_regurg", MR_POS + MR_NEG + MR_UNGRADED),
        ("tricuspid_regurg", TR_POS + TR_NEG + TR_UNGRADED),
    ):
        unknown = sorted(set(df[field].dropna().unique()) - set(known))
        if unknown:
            raise ValueError(f"{field}: values this audit does not know: {unknown}")

    def graded(field: str, pos: tuple, neg: tuple) -> np.ndarray:
        v = df[field]
        return np.where(v.isin(pos), 1.0, np.where(v.isin(neg), 0.0, np.nan))

    def severe(field: str, sev: tuple, base: str) -> np.ndarray:
        return np.where(df[field].isin(sev), 1.0, np.where(df[base].notna(), 0.0, np.nan))

    df["as_grade"] = graded("aortic_stenosis", AS_POS, AS_NEG)
    df["as_grade_severe"] = severe("aortic_stenosis", AS_SEVERE, "as_grade")
    df["mr"] = graded("mitral_regurg", MR_POS, MR_NEG)
    df["mr_severe"] = severe("mitral_regurg", MR_SEVERE, "mr")
    df["tr"] = graded("tricuspid_regurg", TR_POS, TR_NEG)
    df["tr_severe"] = severe("tricuspid_regurg", TR_SEVERE, "tr")

    recorded, met = [], []
    for field, (op, threshold, (lo, hi)) in AS_CRITERIA.items():
        raw = df[field].astype(float)
        value = raw.where((raw > lo) & (raw <= hi))
        recorded.append(value.notna().to_numpy())
        hit = (value >= threshold) if op == ">=" else (value <= threshold)
        met.append(hit.fillna(False).to_numpy())
    any_met = np.logical_or.reduce(met)
    df["as_any_measure"] = np.logical_or.reduce(recorded)
    df["av_prosthesis"] = df["av_leaflets"].isin(AV_PROSTHESIS) | df["avr_structure1"].notna()
    df["mv_device"] = df["mv_leaflets"].isin(MV_DEVICE) | df["mvr_structure1"].notna()

    # The grade decides where one is recorded. A blank grade leaves it to the measurements,
    # on native valves only. "Present - not quantified" and "Cannot exclude" stay unlabelled:
    # the lab saw or could not rule out stenosis, and a velocity under the threshold must not
    # turn that into a negative. No grade and no measurement is unlabelled too.
    blank = df["aortic_stenosis"].isna()
    by_measure = (blank & df["as_any_measure"] & ~df["av_prosthesis"]).to_numpy()
    rule = df["as_grade"].to_numpy(dtype=float).copy()
    rule[by_measure] = any_met[by_measure].astype(float)
    df["as_rule"] = rule
    # For comparison only: every study without a moderate-or-greater grade read as negative.
    df["as_blank_neg"] = df["as_grade"].fillna(0.0)
    return df


def _pct(mask: pd.Series) -> float:
    return round(100 * float(mask.mean()), 1)


def tally(d: pd.DataFrame, unit: str = "studies") -> dict:
    """Coverage and positives per condition for one cohort. Counts only."""
    out = {f"n_{unit}": int(len(d)), "n_subjects": int(d["subject_id"].nunique())}
    if d.empty:
        return out

    def block(col: str) -> dict:
        labelled = d[col].notna()
        positive = d[col] == 1
        n_labelled = int(labelled.sum())
        return {
            "n_labelled": n_labelled,
            "pct_labelled": _pct(labelled),
            "n_positive": int(positive.sum()),
            "n_positive_subjects": int(d.loc[positive, "subject_id"].nunique()),
            "prevalence_among_labelled": (
                round(int(positive.sum()) / n_labelled, 4) if n_labelled else None
            ),
        }

    out["aortic_stenosis"] = {
        "grade_field_only_mod_or_greater": block("as_grade"),
        "grade_field_only_severe": block("as_grade_severe"),
        "grade_then_doppler_rule_mod_or_greater": block("as_rule"),
        "blank_read_as_negative_mod_or_greater": block("as_blank_neg"),
        "pct_grade_recorded": _pct(d["aortic_stenosis"].notna()),
        "pct_av_peak_velocity_recorded": _pct(d["av_pk_vel"].notna()),
        "pct_av_mean_gradient_recorded": _pct(d["av_mean_grad"].notna()),
        "pct_av_area_recorded": _pct(d["av_area_continuity"].notna()),
        "pct_any_of_three_measures_recorded": _pct(d["as_any_measure"]),
        "n_ungraded_present": int(d["aortic_stenosis"].isin(AS_UNGRADED).sum()),
        "n_aortic_prosthesis": int(d["av_prosthesis"].sum()),
    }
    out["mitral_regurgitation"] = {
        "mod_or_greater": block("mr"),
        "severe": block("mr_severe"),
        "n_ungraded_present": int(d["mitral_regurg"].isin(MR_UNGRADED).sum()),
        "n_mitral_prosthesis_ring_or_clip": int(d["mv_device"].sum()),
    }
    out["tricuspid_regurgitation"] = {
        "mod_or_greater": block("tr"),
        "severe": block("tr_severe"),
        "n_ungraded_present": int(d["tricuspid_regurg"].isin(TR_UNGRADED).sum()),
        "pct_tr_velocity_recorded": _pct(d["tr_velocity"].notna()),
    }
    all_three = d["as_rule"].notna() & d["mr"].notna() & d["tr"].notna()
    any_positive = (d["as_rule"] == 1) | (d["mr"] == 1) | (d["tr"] == 1)
    out["all_three_labelled"] = {
        "n": int(all_three.sum()),
        "pct": _pct(all_three),
        "n_any_positive": int((any_positive & all_three).sum()),
    }
    return out


def field_inventory(w: pd.DataFrame) -> dict:
    """Per-field fill rates, grade vocabularies and a bound / sentinel check on the numbers."""
    fields: dict[str, dict] = {}
    for f in GRADE_FIELDS:
        fields[f] = {
            "type": "graded string",
            "unit": None,
            "n_studies_with_row": int((w[f"row_{f}"] > 0).sum()),
            "n_studies_non_blank": int(w[f].notna().sum()),
            "pct_of_tte_non_blank": _pct(w[f].notna()),
            "values": {str(k): int(v) for k, v in w[f].value_counts().items()},
        }
    for f in NUM_FIELDS:
        v = w[f].dropna().astype(float)
        if v.empty:
            fields[f] = {"type": "numeric", "unit": NUMERIC_UNITS[f], "n_studies_non_blank": 0}
            continue
        lo, hi = PLAUSIBLE[f]
        q = v.quantile([0.001, 0.01, 0.5, 0.99, 0.999])
        top = v.round(3).value_counts()
        fields[f] = {
            "type": "numeric",
            "unit": NUMERIC_UNITS[f],
            "n_studies_non_blank": int(len(v)),
            "pct_of_tte_non_blank": round(100 * len(v) / len(w), 1),
            "min": float(v.min()),
            "p0_1": round(float(q[0.001]), 3),
            "p1": round(float(q[0.01]), 3),
            "median": round(float(q[0.5]), 3),
            "p99": round(float(q[0.99]), 3),
            "p99_9": round(float(q[0.999]), 3),
            "max": float(v.max()),
            "n_zero": int((v == 0).sum()),
            "n_negative": int((v < 0).sum()),
            "plausible_range_used": [lo, hi],
            "n_outside_plausible_range": int(((v < lo) | (v > hi)).sum()),
            "most_common_value": float(top.index[0]),
            "most_common_value_share_pct": round(100 * float(top.iloc[0]) / len(v), 2),
        }
    return {
        "n_tte_studies": int(len(w)),
        "n_tte_subjects": int(w["subject_id"].nunique()),
        "fields": fields,
    }


def label_rules() -> dict:
    return {
        "unit": (
            "one label per echo study (measurement_id); the audit stops if any field has "
            "more than one row in a study"
        ),
        "aortic_stenosis": {
            "positive_grades": AS_POS,
            "severe_grades": AS_SEVERE,
            "negative_grades": AS_NEG,
            "ungraded_treated_as_missing": AS_UNGRADED,
            "doppler_rule_when_grade_blank": {
                field: f"{op} {threshold} (0 or outside {list(rng)} = not recorded)"
                for field, (op, threshold, rng) in AS_CRITERIA.items()
            },
            "doppler_rule_not_applied_to": "prosthetic aortic valves (leaflet field or AVR structure)",
            "not_labelable": (
                "an ungraded grade, whatever was measured; or a blank grade with none of the "
                "three measurements recorded"
            ),
        },
        "mitral_regurgitation": {
            "positive_grades": MR_POS,
            "severe_grades": MR_SEVERE,
            "negative_grades": MR_NEG,
            "ungraded_treated_as_missing": MR_UNGRADED,
            "blank": "missing",
        },
        "tricuspid_regurgitation": {
            "positive_grades": TR_POS,
            "severe_grades": TR_SEVERE,
            "negative_grades": TR_NEG,
            "ungraded_treated_as_missing": TR_UNGRADED,
            "blank": "missing",
        },
    }


def run_audit(client, maximum_bytes_billed: int = DEFAULT_MAX_BYTES_BILLED) -> dict:
    from google.cloud import bigquery

    estimates: dict[str, float] = {}

    def fetch(name: str, sql: str) -> pd.DataFrame:
        estimated = estimate_query_bytes(client, sql)
        estimates[name] = round(estimated / GIB, 3)
        print(f"{name}: dry-run estimate {estimated / GIB:.3f} GiB")
        if estimated > maximum_bytes_billed:
            raise SystemExit(f"{name} exceeds the per-query limit; nothing was run for it")
        job_config = bigquery.QueryJobConfig(maximum_bytes_billed=maximum_bytes_billed)
        return client.query(sql, job_config=job_config).to_dataframe()

    # Every TTE in structured_measurement, video or not.
    w = fetch("structured_tte", build_structured_sql())
    if not w["measurement_id"].is_unique:
        raise SystemExit("structured query returned more than one row per study")
    check_one_row_per_field(w)
    w = label_studies(w)
    gap_h = w["abs_gap_s"] / 3600.0
    structured = {
        "all_tte": tally(w),
        "tte_patient_has_any_ecg": tally(w[w["abs_gap_s"].notna()]),
        "tte_with_ecg_within_168h": tally(w[gap_h <= 168]),
        "tte_with_ecg_within_48h": tally(w[gap_h <= 48]),
        "tte_with_ecg_within_24h": tally(w[gap_h <= 24]),
        "tte_linked_to_video_study": tally(w[w["n_video_studies"] > 0]),
    }

    # Echo studies with video, timed by study_datetime as build_cohort.py does.
    v = fetch("video_studies", build_video_sql())
    if not v["study_id"].is_unique:
        raise SystemExit("video query returned more than one row per study")
    drop = ["subject_id", "echo_time", "abs_gap_s", "n_video_studies"]
    labels = w.drop(columns=drop)
    vj = v.merge(labels, on="measurement_id", how="left", indicator=True)
    linked = vj[vj["_merge"] == "both"]
    vgap = linked["abs_gap_s"] / 3600.0
    in_adm = linked["in_admission"].astype(bool)
    video = {
        "all_video_studies": {
            "n_studies": int(len(v)),
            "n_subjects": int(v["subject_id"].nunique()),
            "n_with_measurement_id": int(v["measurement_id"].notna().sum()),
            "n_distinct_measurement_ids": int(v["measurement_id"].nunique()),
            "n_studies_sharing_a_measurement_id": int(
                v["measurement_id"].dropna().duplicated(keep=False).sum()
            ),
            "n_linked_to_structured_tte": int(len(linked)),
            "n_with_report_note_id": int(v["has_note"].sum()),
            "n_subjects_with_report_note_id": int(v.loc[v["has_note"], "subject_id"].nunique()),
            "report_note_types": {str(k): int(n) for k, n in v["note_type"].value_counts().items()},
        },
        "linked_to_structured": tally(linked),
        "linked_and_patient_has_any_ecg": tally(linked[linked["abs_gap_s"].notna()]),
    }
    for hours, tag in VIDEO_WINDOWS:
        video[f"linked_and_ecg_within_{tag}"] = tally(linked[vgap <= hours])
        video[f"linked_and_ecg_within_{tag}_and_in_admission"] = tally(
            linked[(vgap <= hours) & in_adm]
        )

    # The paired cohort, rebuilt with build_cohort.py's SQL so the rows match D07.
    paired = {}
    video_labels = vj.drop(columns=["subject_id", "_merge"])
    for name, pair_by, hours in PAIRED_SCENARIOS:
        cte = build_cte_sql(hours, hours, 0.0, 100.0, True, pair_by)
        cohort = fetch(f"paired_{name}", cte + "SELECT subject_id, echo_study_id FROM final")
        joined = cohort.merge(
            video_labels, left_on="echo_study_id", right_on="study_id", how="left"
        )
        if len(joined) != len(cohort):
            raise SystemExit(f"{name}: label join changed the row count")
        paired[name] = tally(joined, unit="rows")

    return {
        "task": "D10_valve_label_source_audit",
        "issue": 92,
        "run_date": date.today().isoformat(),
        "sources": {
            "echo_measurements": ECHO_STRUCTURED,
            "echo_studies": ECHO_STUDY_LIST,
            "ecg_records": ECG_RECORD_LIST,
            "admissions": HOSP_ADMISSIONS,
            "cohort_sql": "scripts/build_cohort.py::build_cte_sql (unchanged)",
        },
        "query_safety": {
            "estimate_gib_per_query": estimates,
            "estimate_gib_total": round(sum(estimates.values()), 3),
            "max_gib_per_query": round(maximum_bytes_billed / GIB, 3),
        },
        "label_rules": label_rules(),
        "field_inventory_all_tte": field_inventory(w),
        "coverage_structured_universe_no_video_required": structured,
        "coverage_video_universe": video,
        "coverage_primed_ai_paired_cohort_live_rebuild": paired,
        "notes": [
            "Aggregate counts only; no subject, study or measurement identifiers.",
            "Structured-universe windows use the gap between measurement_datetime and the "
            "nearest ECG of the same patient; video-universe windows use study_datetime, as "
            "build_cohort.py does.",
            "Video-universe windows beyond the paired cohort do not require a point LVEF.",
            "Video studies that share a measurement_id each carry that study's labels, so "
            "those labels are counted once per video study.",
            "min and max in the field inventory are single-study values; every other number "
            "is a count, a share or a quantile.",
            "The aortic stenosis Doppler rule mostly adds negatives, and most of them rest "
            "on peak velocity alone, which misses low-flow low-gradient stenosis.",
            "The live +/-24 h rebuild returns 1,180 rows; the corrected local manifest has "
            "1,184 (D07 release drift).",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--project", default=os.getenv("GCP_PROJECT_ID"))
    parser.add_argument("--output", type=Path, default=Path("docs/results/valve_label_audit.json"))
    parser.add_argument(
        "--max-bytes-billed-gib",
        type=float,
        default=DEFAULT_MAX_BYTES_BILLED / GIB,
        help="Hard BigQuery limit for each query in GiB (default: 25).",
    )
    args = parser.parse_args()
    if args.max_bytes_billed_gib <= 0:
        parser.error("byte limit must be positive")

    client = get_client(args.project)
    result = run_audit(client, int(args.max_bytes_billed_gib * GIB))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
