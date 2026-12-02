"""Build the paired Echo+ECG LVEF cohort from MIMIC-IV on BigQuery.

All filtering happens server-side in BigQuery so we never pull the full ~525K
echo corpus to the client. The script downloads only the final paired cohort
plus a small inclusion/exclusion funnel.

Inclusion criteria (applied in order; counts logged at each step):
  1. Patient has an echocardiogram study            (mimiciv_echo.echo_study_list)
  2. A structured point-estimate LVEF was recorded   (mimiciv_echo.structured_measurement)
     (range upper-bound readings are excluded, #75)
  3. A matched ECG study exists within +/- WINDOW_HOURS of the echo
                                                     (mimiciv_ecg.record_list)
  4. The echo falls inside a hospital admission so   (mimiciv_3_1_hosp.admissions)
     demographics (race etc.) are available

Pairing rule (--pair-by): for each echo study, take the ECG with the smallest
absolute time delta, restricted either to a time window ('window', default) or
to the same hospital admission ('admission'). The window can be asymmetric via
--window-before-hours / --window-after-hours (e.g. allow an ECG up to 30 days
before but only 24h after the echo, matching the screen-first deployment story);
--window-hours sets a symmetric default for both sides. Admission pairing is
encounter-aligned and robust to the documented ECG machine-clock skew. Ties are
broken deterministically so reruns from the same inputs produce the same cohort.

Sources:
- MIMIC-IV          physionet-data.mimiciv_3_1_hosp.{admissions,patients}
- MIMIC-IV-ECG      physionet-data.mimiciv_ecg.record_list
- MIMIC-IV-Echo     physionet-data.mimiciv_echo.{echo_study_list,structured_measurement}

Authentication (per team member, no shared secrets):
  gcloud auth application-default login
  export GCP_PROJECT_ID=<your-billing-gcp-project>
Each member must be PhysioNet-credentialed, have signed the DUAs, and have
requested BigQuery access on the MIMIC-IV, MIMIC-IV-ECG and MIMIC-IV-Echo
PhysioNet project pages.

Outputs (written to cohort/):
- paired.parquet (or paired.csv)  - one row per paired echo study, including the
                                    continuous `lvef` label and the `ef_le_40` gate,
                                    plus `lvef_upper` / `lvef_label_form` (the high
                                    end of a reported range; never the label)
- cohort_funnel.json / .csv       - inclusion/exclusion counts per step
- cohort_flowchart.md             - Mermaid CONSORT-style flow diagram
- demographics_coverage.json      - % non-missing per demographic field (sex, age,
                                    age_band, race) + documented MIMIC limitations

Note: the lead's brief allows a 24-48h window; the cohort definition here uses a
symmetric +/-24h window by default. Override with --window-hours.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import google.auth
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from google.cloud import bigquery

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("build_cohort")

# --- Fully-qualified BigQuery tables --------------------------------------
ECHO_STUDY_LIST = "physionet-data.mimiciv_echo.echo_study_list"
ECHO_RECORD_LIST = "physionet-data.mimiciv_echo.echo_record_list"
ECHO_STRUCTURED = "physionet-data.mimiciv_echo.structured_measurement"
ECG_RECORD_LIST = "physionet-data.mimiciv_ecg.record_list"
HOSP_ADMISSIONS = "physionet-data.mimiciv_3_1_hosp.admissions"
HOSP_PATIENTS = "physionet-data.mimiciv_3_1_hosp.patients"
GIB = 1024**3
DEFAULT_MAX_BYTES_BILLED = 25 * GIB

# LVEF is not stored in a single column: an echo-lab system transition (and the
# stress-echo protocol's separate rest/stress phases) means it appears under
# several measurement identifiers. We take the first available in priority order
# and record which one was used (`lvef_measurement`) so fallbacks are auditable.
#
# Ordering rationale:
#   - Resting point estimates first (lvef -> biplane -> rest_lvef -> rest_biplane
#     -> lvef_3d). These are mostly disjoint across studies (two lab systems), so
#     ordering among them rarely changes the chosen value, only inclusion.
#   - Range upper-bounds (`*_upper`) are EXCLUDED (#75): they are the high end
#     of a reported range, not a point EF. When the chain still used
#     `lvef_upper`, 18 of the 24 cohort rows it labelled carried LVEF = 100.0
#     and the 6 such test rows scored 43.1 MAE against the canonical fused
#     checkpoint vs 10.41 overall (docs/results/baseline_gap.json,
#     `fused_mae_by_lvef_source`) — range-parse artifacts, not measurements. A
#     midpoint conversion is no better with the upper end pinned at 100.
#     `rest_lvef_upper` is the same bound semantics for the stress protocol's
#     rest phase and never occurs in this cohort (see below), so it goes the
#     same way. Studies whose only in-range reading is an upper bound now drop
#     at the `echo_with_lvef` join; `run_lvef_breakdown` counts them so the
#     cost is auditable.
#   - `stress_lvef` is intentionally EXCLUDED: it is EF measured during stress, a
#     different physiological state than the resting EF we are labelling (and it
#     recovers ~1 study in practice). Add it here only if you explicitly want it.
#
# Empirically (this dataset): for the DICOM-linked imaging cohort the rest_*/
# stress_* variants never occur (it is 100% resting TTE), so the extra fallbacks
# change nothing there; they matter only for a measurement-only / ECG-only arm.
LVEF_PRIORITY = [
    "lvef",
    "biplane_lvef",
    "rest_lvef",
    "rest_biplane_lvef",
    "lvef_3d",
]
LVEF_EXCLUDED_BOUNDS = ("lvef_upper", "rest_lvef_upper")
LVEF_IN_LIST = ", ".join(f"'{m}'" for m in LVEF_PRIORITY)
LVEF_ALL_IN_LIST = ", ".join(f"'{m}'" for m in (*LVEF_PRIORITY, *LVEF_EXCLUDED_BOUNDS))

# A range bound never becomes the label (#75), but it is carried beside it. When the report
# gave a range, the label is its LOW end: "40-45%" is stored as lvef = 40, lvef_upper = 45,
# and an open-ended ">55%" as lvef = 55, lvef_upper = 100. The bound is read only from the
# same measurement as the label and only for the field it bounds; biplane and 3D readings
# are measured values with no bound. `add_lvef_range_columns` turns it into `lvef_upper`
# and `lvef_label_form` (#117, #80). `lvef` and `ef_le_40` are unchanged.
LVEF_RANGE_BOUND = {"lvef": "lvef_upper", "rest_lvef": "rest_lvef_upper"}
LVEF_BOUND_IN_LIST = ", ".join(f"'{m}'" for m in LVEF_RANGE_BOUND.values())
OPEN_RANGE_UPPER = 100.0  # how MIMIC-IV-Echo stores the high end of ">=X%"
LVEF_LABEL_FORMS = ("single_value", "closed_range", "open_range", "measured", "invalid_bound")


def lvef_bound_case(col: str) -> str:
    """SQL CASE naming the range-bound field for label source `col`; NULL if it has none."""
    whens = " ".join(f"WHEN '{m}' THEN '{b}'" for m, b in LVEF_RANGE_BOUND.items())
    return f"CASE {col} {whens} END"


def lvef_priority_case(col: str) -> str:
    """SQL CASE ranking `col` by LVEF_PRIORITY; non-chain names sort last."""
    whens = " ".join(f"WHEN '{m}' THEN {i}" for i, m in enumerate(LVEF_PRIORITY))
    return f"CASE {col} {whens} ELSE {len(LVEF_PRIORITY)} END"


# Age-band edges for fairness stratification (E03). Right-open bins [lo, hi):
# adult clinical strata. The top "90+" bin captures MIMIC's age aggregation,
# where patients older than 89 have anchor_age set to 91 (a de-identification
# artifact), so they must not be read as literally 91 years old.
AGE_BAND_EDGES = [18, 40, 55, 65, 75, 90, float("inf")]
AGE_BAND_LABELS = ["18-39", "40-54", "55-64", "65-74", "75-89", "90+"]

# MIMIC-IV `gender` is a curated binary administrative field (M/F), surfaced as
# `sex` here. It is NOT self-reported gender identity. Recorded in cohort
# metadata so the paper limitations section can cite it directly.
GENDER_CURATION_NOTE = (
    "MIMIC-IV `gender` is a curated binary administrative field (M/F), surfaced "
    "here as `sex`. It is not self-reported gender identity and may misclassify "
    "transgender / nonbinary patients; interpret sex-stratified fairness results "
    "with this limitation in mind."
)

# Race strings MIMIC uses for non-responses; counted as missing for coverage.
RACE_MISSING_VALUES = (
    "UNKNOWN",
    "UNABLE TO OBTAIN",
    "PATIENT DECLINED TO ANSWER",
    "",
)


def funnel_stages(pair_by: str, require_admission: bool = True) -> list[tuple[str, str]]:
    """(cte_name, label) per inclusion step, in the order they are applied.

    The last two steps swap order between modes: window pairing matches an ECG by
    time then attaches an admission for demographics; admission pairing requires
    the echo to be inside an admission first, then matches an ECG in that same
    admission.
    """
    common = [
        ("echo_base", "1. Echo studies (all)"),
        ("echo_with_meas", "2. Linked to a structured measurement"),
        ("echo_with_lvef_any", "3. Has an in-range LVEF reading (any source)"),
        ("echo_with_lvef", "4. Point LVEF label (range bounds excluded, #75)"),
        ("echo_with_ecg_subject", "5. Patient also has an ECG (subject overlap)"),
    ]
    if pair_by == "admission":
        return common + [
            ("echo_adm", "6. Echo within a hospital admission"),
            ("ecg_pairs", "7. ECG matched in same admission"),
        ]
    adm_label = (
        "7. Within a hospital admission (demographics)"
        if require_admission
        else "7. Has admission demographics (subset, not a filter)"
    )
    return common + [
        ("ecg_pairs", "6. ECG within window of the echo"),
        ("adm_match", adm_label),
    ]


def get_client(project: str) -> bigquery.Client:
    """BigQuery client billed to the member's own project (ADC, no secrets)."""
    if not project:
        raise RuntimeError(
            "Set GCP_PROJECT_ID to your billing GCP project "
            "(export GCP_PROJECT_ID=<project> and run "
            "`gcloud auth application-default login`)."
        )
    credentials, _ = google.auth.default()
    # Attach a quota project so ADC user-credentials don't warn / throttle.
    if hasattr(credentials, "with_quota_project"):
        credentials = credentials.with_quota_project(project)
    return bigquery.Client(project=project, credentials=credentials)


def build_cte_sql(
    window_before_hours: float,
    window_after_hours: float,
    lvef_min: float,
    lvef_max: float,
    require_admission: bool,
    pair_by: str = "window",
) -> str:
    """Return the shared WITH ... clause used by both the funnel and the fetch.

    Every stage CTE is reduced to exactly one row per echo study so that
    COUNT(*) at any stage is an unambiguous study count and the final cohort
    cannot contain duplicate (subject_id, echo_study_id) rows.

    pair_by:
      "window"     - match the nearest ECG whose time relative to the echo is in
                     [-window_before_hours, +window_after_hours], then attach an
                     admission for demographics. `require_admission` controls
                     whether the admission is mandatory (set it False to keep
                     outpatient pairs). The window may be asymmetric.
      "admission"  - require the echo to fall inside a hospital admission first,
                     then match the nearest ECG occurring in that *same* admission.
                     This is encounter-aligned and robust to ECG clock skew, but
                     ignores the window (delta_hours can span the whole stay).
                     An admission is always mandatory in this mode.
    """
    head = f"""
WITH echo_base AS (
  -- One row per echo study (defensive dedup on study_id).
  SELECT subject_id,
         study_id        AS echo_study_id,
         study_datetime  AS echo_datetime,
         measurement_id
  FROM `{ECHO_STUDY_LIST}`
  QUALIFY ROW_NUMBER() OVER (PARTITION BY study_id ORDER BY measurement_id) = 1
),

echo_with_meas AS (
  SELECT * FROM echo_base WHERE measurement_id IS NOT NULL
),

lvef_candidates AS (
  -- One in-range LVEF reading per measurement_id, drawn from the label chain
  -- plus the excluded range upper-bounds and preferring chain names in the
  -- priority order. `accepted` marks chain membership: a measurement left
  -- unaccepted has ONLY a range-bound reading, so its study drops from the
  -- cohort (#75); the funnel and run_lvef_breakdown count the loss.
  SELECT measurement_id,
         SAFE_CAST(TRIM(REPLACE(result, '%', '')) AS FLOAT64) AS lvef_value,
         measurement AS lvef_measurement,
         measurement IN ({LVEF_IN_LIST}) AS accepted
  FROM `{ECHO_STRUCTURED}`
  WHERE measurement IN ({LVEF_ALL_IN_LIST})
    AND SAFE_CAST(TRIM(REPLACE(result, '%', '')) AS FLOAT64)
        BETWEEN {lvef_min} AND {lvef_max}
  QUALIFY ROW_NUMBER() OVER (
            PARTITION BY measurement_id
            ORDER BY measurement IN ({LVEF_IN_LIST}) DESC,
                     {lvef_priority_case("measurement")},
                     measurement, measurement_datetime, result
          ) = 1
),

echo_with_lvef_any AS (
  -- Funnel stage: studies with ANY in-range LVEF reading, range bounds
  -- included, so the flow records what the #75 exclusion removes.
  SELECT m.subject_id, m.echo_study_id, m.echo_datetime, m.measurement_id,
         c.lvef_value, c.lvef_measurement, c.accepted
  FROM echo_with_meas m
  JOIN lvef_candidates c USING (measurement_id)
),

lvef_bounds AS (
  -- High end of a reported range, one per measurement and bound field. Carried beside
  -- the label as `lvef_upper_recorded`; it never enters the label chain (#75).
  -- Missing and non-numeric bounds are dropped before the one-per-field pick, so an
  -- empty row can never hide a real bound recorded for the same measurement.
  SELECT measurement_id, bound_measurement, bound_value
  FROM (
    SELECT measurement_id,
           measurement AS bound_measurement,
           measurement_datetime,
           SAFE_CAST(TRIM(REPLACE(result, '%', '')) AS FLOAT64) AS bound_value
    FROM `{ECHO_STRUCTURED}`
    WHERE measurement IN ({LVEF_BOUND_IN_LIST})
  )
  WHERE bound_value IS NOT NULL
  QUALIFY ROW_NUMBER() OVER (
            PARTITION BY measurement_id, bound_measurement
            ORDER BY measurement_datetime, bound_value
          ) = 1
),

echo_with_lvef AS (
  SELECT a.subject_id, a.echo_study_id, a.echo_datetime, a.measurement_id,
         a.lvef_value, a.lvef_measurement,
         b.bound_value AS lvef_upper_recorded
  FROM echo_with_lvef_any a
  LEFT JOIN lvef_bounds b
    ON b.measurement_id = a.measurement_id
   AND b.bound_measurement = {lvef_bound_case("a.lvef_measurement")}
  WHERE accepted
),

dicom_counts AS (
  -- Number of echo DICOM files per study (used to tally imaging volume at each
  -- funnel step and to annotate the final cohort).
  SELECT study_id AS echo_study_id, COUNT(*) AS n_dicom_files
  FROM `{ECHO_RECORD_LIST}`
  GROUP BY study_id
),

ecg_subjects AS (
  SELECT DISTINCT subject_id FROM `{ECG_RECORD_LIST}`
),

echo_with_ecg_subject AS (
  -- LVEF echo studies whose patient has >=1 ECG anywhere (subject overlap).
  -- This is the hard ceiling on the paired cohort: an echo can only ever be
  -- paired if its patient appears in MIMIC-IV-ECG at all (~4,002 LVEF patients).
  SELECT el.*
  FROM echo_with_lvef el
  WHERE el.subject_id IN (SELECT subject_id FROM ecg_subjects)
),
"""

    if pair_by == "admission":
        tail = f"""
echo_adm AS (
  -- Echo study that falls inside an admission (earliest if several overlap).
  SELECT el.subject_id, el.echo_study_id, el.echo_datetime,
         el.lvef_value, el.lvef_measurement, el.lvef_upper_recorded,
         a.hadm_id, a.admittime, a.dischtime,
         a.race, a.insurance, a.marital_status, a.language
  FROM echo_with_ecg_subject el
  JOIN `{HOSP_ADMISSIONS}` a
    ON a.subject_id = el.subject_id
   AND el.echo_datetime BETWEEN a.admittime AND a.dischtime
  QUALIFY ROW_NUMBER() OVER (
            PARTITION BY el.echo_study_id ORDER BY a.admittime, a.hadm_id
          ) = 1
),

ecg_pairs AS (
  -- Nearest ECG occurring within the SAME admission window. Deterministic ties.
  SELECT ea.subject_id, ea.echo_study_id, ea.echo_datetime,
         ea.lvef_value, ea.lvef_measurement, ea.lvef_upper_recorded,
         ea.hadm_id, ea.admittime, ea.dischtime,
         ea.race, ea.insurance, ea.marital_status, ea.language,
         r.study_id  AS ecg_record_id,
         r.ecg_time,
         r.file_name AS ecg_file_name,
         r.path      AS ecg_path,
         DATETIME_DIFF(r.ecg_time, ea.echo_datetime, SECOND) / 3600.0 AS delta_hours
  FROM echo_adm ea
  JOIN `{ECG_RECORD_LIST}` r
    ON r.subject_id = ea.subject_id
   AND r.ecg_time BETWEEN ea.admittime AND ea.dischtime
  QUALIFY ROW_NUMBER() OVER (
            PARTITION BY ea.echo_study_id
            ORDER BY ABS(DATETIME_DIFF(r.ecg_time, ea.echo_datetime, SECOND)),
                     r.ecg_time, r.study_id
          ) = 1
),

final AS (
  SELECT
    p.subject_id,
    p.echo_study_id,
    p.ecg_record_id,
    p.echo_datetime,
    p.ecg_time AS ecg_datetime,
    ROUND(p.delta_hours, 4) AS delta_hours,
    p.lvef_value AS lvef,
    p.lvef_measurement,
    p.lvef_upper_recorded,
    (p.lvef_value <= 40) AS ef_le_40,
    p.ecg_file_name,
    p.ecg_path,
    COALESCE(dc.n_dicom_files, 0) AS n_dicom_files,
    p.hadm_id, p.admittime, p.dischtime,
    pt.gender AS sex, pt.anchor_age AS age,
    p.race, p.insurance, p.marital_status, p.language
  FROM ecg_pairs p
  LEFT JOIN `{HOSP_PATIENTS}` pt ON pt.subject_id = p.subject_id
  LEFT JOIN dicom_counts dc ON dc.echo_study_id = p.echo_study_id
)
"""
        return head + tail

    # pair_by == "window"
    before_seconds = int(round(window_before_hours * 3600))
    after_seconds = int(round(window_after_hours * 3600))
    adm_join = "JOIN" if require_admission else "LEFT JOIN"
    tail = f"""
ecg_pairs AS (
  -- Nearest ECG in [-before, +after] of the echo. Negative delta = ECG precedes
  -- the echo. Nearest by absolute gap; deterministic ties.
  SELECT el.subject_id, el.echo_study_id, el.echo_datetime, el.measurement_id,
         el.lvef_value, el.lvef_measurement, el.lvef_upper_recorded,
         r.study_id  AS ecg_record_id,
         r.ecg_time,
         r.file_name AS ecg_file_name,
         r.path      AS ecg_path,
         DATETIME_DIFF(r.ecg_time, el.echo_datetime, SECOND) / 3600.0 AS delta_hours
  FROM echo_with_ecg_subject el
  JOIN `{ECG_RECORD_LIST}` r
    ON r.subject_id = el.subject_id
   AND DATETIME_DIFF(r.ecg_time, el.echo_datetime, SECOND)
       BETWEEN -{before_seconds} AND {after_seconds}
  QUALIFY ROW_NUMBER() OVER (
            PARTITION BY el.echo_study_id
            ORDER BY ABS(DATETIME_DIFF(r.ecg_time, el.echo_datetime, SECOND)),
                     r.ecg_time, r.study_id
          ) = 1
),

adm_match AS (
  -- Admission whose stay window contains the echo (earliest if several).
  SELECT p.subject_id, p.echo_study_id,
         a.hadm_id, a.admittime, a.dischtime,
         a.race, a.insurance, a.marital_status, a.language
  FROM ecg_pairs p
  JOIN `{HOSP_ADMISSIONS}` a
    ON a.subject_id = p.subject_id
   AND p.echo_datetime BETWEEN a.admittime AND a.dischtime
  QUALIFY ROW_NUMBER() OVER (
            PARTITION BY p.echo_study_id ORDER BY a.admittime, a.hadm_id
          ) = 1
),

final AS (
  SELECT
    p.subject_id,
    p.echo_study_id,
    p.ecg_record_id,
    p.echo_datetime,
    p.ecg_time AS ecg_datetime,
    ROUND(p.delta_hours, 4) AS delta_hours,
    p.lvef_value AS lvef,
    p.lvef_measurement,
    p.lvef_upper_recorded,
    (p.lvef_value <= 40) AS ef_le_40,
    p.ecg_file_name,
    p.ecg_path,
    COALESCE(dc.n_dicom_files, 0) AS n_dicom_files,
    am.hadm_id, am.admittime, am.dischtime,
    pt.gender AS sex, pt.anchor_age AS age,
    am.race, am.insurance, am.marital_status, am.language
  FROM ecg_pairs p
  {adm_join} adm_match am USING (echo_study_id)
  LEFT JOIN `{HOSP_PATIENTS}` pt ON pt.subject_id = p.subject_id
  LEFT JOIN dicom_counts dc ON dc.echo_study_id = p.echo_study_id
)
"""
    return head + tail


def build_funnel_sql(cte_sql: str, pair_by: str, require_admission: bool) -> str:
    """Build the funnel query shared by execution and no-charge estimation."""
    parts = [
        f"SELECT '{label}' AS stage, {i} AS step, "
        f"COUNT(*) AS n_studies, "
        f"COUNT(DISTINCT s.subject_id) AS n_subjects, "
        f"COALESCE(SUM(d.n_dicom_files), 0) AS n_dicom_files "
        f"FROM {cte} s LEFT JOIN dicom_counts d USING (echo_study_id)"
        for i, (cte, label) in enumerate(funnel_stages(pair_by, require_admission))
    ]
    return cte_sql + "\n UNION ALL \n".join(parts) + "\nORDER BY step"


def estimate_query_bytes(client: bigquery.Client, sql: str) -> int:
    """Return BigQuery's byte estimate without executing or billing the query."""
    job_config = bigquery.QueryJobConfig(dry_run=True, use_query_cache=False)
    job = client.query(sql, job_config=job_config)
    return int(job.total_bytes_processed or 0)


def _query_to_dataframe(
    client: bigquery.Client, sql: str, maximum_bytes_billed: int | None
) -> pd.DataFrame:
    job_config = bigquery.QueryJobConfig(maximum_bytes_billed=maximum_bytes_billed)
    return client.query(sql, job_config=job_config).to_dataframe()


def run_funnel(
    client: bigquery.Client,
    cte_sql: str,
    pair_by: str,
    require_admission: bool,
    maximum_bytes_billed: int | None = DEFAULT_MAX_BYTES_BILLED,
) -> pd.DataFrame:
    """Count distinct studies and subjects remaining at each inclusion step."""
    sql = build_funnel_sql(cte_sql, pair_by, require_admission)
    df = _query_to_dataframe(client, sql, maximum_bytes_billed)

    df["excluded_studies"] = df["n_studies"].shift(1).fillna(0).astype(int) - df["n_studies"]
    df["excluded_dicom_files"] = (
        df["n_dicom_files"].shift(1).fillna(0).astype(int) - df["n_dicom_files"]
    )
    df.loc[0, ["excluded_studies", "excluded_dicom_files"]] = 0
    return df


def run_fetch(
    client: bigquery.Client,
    cte_sql: str,
    maximum_bytes_billed: int | None = DEFAULT_MAX_BYTES_BILLED,
) -> pd.DataFrame:
    sql = cte_sql + "SELECT * FROM final ORDER BY subject_id, echo_study_id"
    return _query_to_dataframe(client, sql, maximum_bytes_billed)


def run_lvef_breakdown(
    client: bigquery.Client,
    cte_sql: str,
    maximum_bytes_billed: int | None = DEFAULT_MAX_BYTES_BILLED,
) -> pd.DataFrame:
    """Count how often each LVEF variant was used at the LVEF-selection stage.

    Reported over the LVEF-selection stage (before the ECG / admission filters)
    so fallback frequency is visible independent of the downstream pairing.
    Ordered by the configured priority.

    Rows with `excluded=True` are the range-upper-bound studies the #75
    exclusion drops at this stage; they never enter the cohort, so their
    `pct` and `is_fallback` are null and the labelled rows' `pct` still
    partitions to 100.
    """
    sql = (
        cte_sql
        + f"""
SELECT lvef_measurement,
       COUNT(*) AS n_studies,
       ROUND(AVG(lvef_value), 1) AS mean_lvef,
       NOT accepted AS excluded
FROM echo_with_lvef_any
GROUP BY lvef_measurement, accepted
ORDER BY accepted DESC, {lvef_priority_case("lvef_measurement")}, lvef_measurement
"""
    )
    df = _query_to_dataframe(client, sql, maximum_bytes_billed)
    df["excluded"] = df["excluded"].astype(bool)
    labelled = int(df.loc[~df["excluded"], "n_studies"].sum()) or 1
    df["is_fallback"] = (df["lvef_measurement"] != LVEF_PRIORITY[0]).mask(df["excluded"])
    df["pct"] = (df["n_studies"] / labelled * 100).round(2).mask(df["excluded"])
    return df


def write_cohort_summary(
    cohort: pd.DataFrame, path: Path, lvef_min: float, lvef_max: float, ef_threshold: float = 40.0
) -> dict:
    """Compute the LVEF label distribution and write it to JSON (task D02).

    Validates the continuous regression label and the EF<=40% gate.

    Drop / range rules (enforced upstream in SQL, restated here for provenance):
      - A row needs a structured LVEF measurement linked to its echo study;
        echo studies without one are dropped at the `echo_with_lvef` join.
      - LVEF is parsed from `result` (the trailing '%' is stripped), must be
        numeric, and must lie within [lvef_min, lvef_max]; non-numeric or
        out-of-range values are dropped at that same stage.
      - Consequently the final cohort's `lvef` column is non-null by
        construction, so the in-cohort missing rate is expected to be 0. It is
        still computed and reported here so any regression is caught.
    """
    lvef = pd.to_numeric(cohort["lvef"], errors="coerce")
    n_rows = int(len(cohort))
    n_missing = int(lvef.isna().sum())
    n_valid = n_rows - n_missing
    ef_le = cohort["ef_le_40"].astype("boolean")
    n_ef_le = int(ef_le.sum())

    summary = {
        "n_rows": n_rows,
        "n_unique_subjects": int(cohort["subject_id"].nunique()),
        "lvef": {
            "n_valid": n_valid,
            "n_missing": n_missing,
            "missing_rate": round(n_missing / n_rows, 6) if n_rows else None,
            "mean": round(float(lvef.mean()), 4) if n_valid else None,
            "std": round(float(lvef.std()), 4) if n_valid else None,
            "min": round(float(lvef.min()), 4) if n_valid else None,
            "max": round(float(lvef.max()), 4) if n_valid else None,
        },
        "ef_le_40": {
            "threshold": ef_threshold,
            "n_positive": n_ef_le,
            "prevalence": round(n_ef_le / n_valid, 6) if n_valid else None,
        },
        "drop_rules": {
            "require_linked_structured_lvef": True,
            "lvef_valid_range": [lvef_min, lvef_max],
            "out_of_range_or_nonnumeric": "dropped",
            "range_upper_bounds_excluded": list(LVEF_EXCLUDED_BOUNDS),
            "range_upper_bounds_carried_as": "lvef_upper (not a label)",
            "note": (
                "Missing / out-of-range LVEF is dropped upstream in SQL, "
                "so the in-cohort missing rate is 0 by construction. "
                "Range upper-bound readings (*_upper) are not usable labels "
                "(#75) and are excluded from the source chain; the funnel's "
                "label-selection step and cohort_lvef_sources.* record what "
                "that removes (pre-pairing)."
            ),
        },
    }
    if "lvef_label_form" in cohort:
        counts = cohort["lvef_label_form"].value_counts()
        summary["lvef_label_form"] = {form: int(counts.get(form, 0)) for form in LVEF_LABEL_FORMS}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(summary, f, indent=2)
    return summary


def add_lvef_range_columns(cohort: pd.DataFrame) -> pd.DataFrame:
    """Turn the recorded range bound into `lvef_upper` and `lvef_label_form`, in place.

    `lvef_upper` is the high end of the range the report gave, or missing. It is missing
    when the label was a single value (no bound, or a bound equal to the label), when the
    label came from a measured source (biplane, 3D), or when the bound is unusable (below
    the label, or above 100). `lvef_label_form` says which:

      single_value  - one number was reported
      closed_range  - e.g. "40-45%": label 40, lvef_upper 45
      open_range    - e.g. ">55%": label 55, lvef_upper 100
      measured      - biplane or 3D reading, no bound field
      invalid_bound - a bound was recorded but cannot be the high end of the label's range

    The raw `lvef_upper_recorded` column from SQL is consumed. `lvef` and `ef_le_40` are
    not touched: the label stays the low end, as before.
    """
    lvef = pd.to_numeric(cohort["lvef"], errors="coerce")
    if "lvef_upper_recorded" in cohort:
        raw = pd.to_numeric(cohort.pop("lvef_upper_recorded"), errors="coerce")
    else:
        raw = pd.Series(np.nan, index=cohort.index)
    has_bound_field = cohort["lvef_measurement"].isin(list(LVEF_RANGE_BOUND)).to_numpy()
    ranged = has_bound_field & (raw > lvef).to_numpy() & (raw <= OPEN_RANGE_UPPER).to_numpy()
    invalid = has_bound_field & raw.notna().to_numpy() & ~ranged & (raw != lvef).to_numpy()

    form = np.full(len(cohort), "single_value", dtype=object)
    form[~has_bound_field] = "measured"
    form[ranged] = "closed_range"
    form[ranged & (raw == OPEN_RANGE_UPPER).to_numpy()] = "open_range"
    form[invalid] = "invalid_bound"
    cohort["lvef_upper"] = raw.where(ranged).astype(float)
    cohort["lvef_label_form"] = form
    return cohort


def add_age_bands(cohort: pd.DataFrame) -> pd.DataFrame:
    """Add the `age_band` stratification column in place (task D03).

    Right-open bins defined by AGE_BAND_EDGES / AGE_BAND_LABELS. `age` is the
    MIMIC `anchor_age`; patients >89 are aggregated to 91 upstream and land in
    the top "90+" band. Missing ages remain NaN (and so does their band).
    """
    age = pd.to_numeric(cohort["age"], errors="coerce")
    cohort["age_band"] = pd.cut(age, bins=AGE_BAND_EDGES, labels=AGE_BAND_LABELS, right=False)
    return cohort


def write_demographics_coverage(cohort: pd.DataFrame, path: Path) -> dict:
    """Report demographic coverage (% non-missing per field) to JSON (task D03).

    Coverage is reported for the fairness-audit fields `sex`, `age`, `age_band`
    and `race`. MIMIC encodes unknown race as literal strings (not NULL), so
    those are treated as missing for an honest figure. Known MIMIC demographic
    limitations are embedded so they can be lifted into the paper's limitations
    section.
    """
    n_rows = int(len(cohort))
    coverage = {}
    for field in ["sex", "age", "age_band", "race"]:
        col = cohort[field]
        if field == "race":
            present = col.notna() & ~col.astype("string").str.upper().isin(RACE_MISSING_VALUES)
        else:
            present = col.notna()
        n_present = int(present.sum())
        coverage[field] = {
            "n_present": n_present,
            "n_missing": n_rows - n_present,
            "coverage": round(n_present / n_rows, 6) if n_rows else None,
        }

    def _counts(series: pd.Series) -> dict:
        return {str(k): int(v) for k, v in series.value_counts(dropna=False).items()}

    report = {
        "n_rows": n_rows,
        "fields": coverage,
        "value_counts": {
            "sex": _counts(cohort["sex"]),
            "race": _counts(cohort["race"]),
            "age_band": _counts(cohort["age_band"]),
        },
        "age_bands": {
            # Report finite edges + "inf" so the JSON stays standards-compliant.
            "edges": AGE_BAND_EDGES[:-1] + ["inf"],
            "labels": AGE_BAND_LABELS,
            "rule": "right-open bins [lo, hi); age = MIMIC anchor_age.",
        },
        "limitations": {
            "gender_curation": GENDER_CURATION_NOTE,
            "race_missing_values": (
                "Race values "
                + ", ".join(v for v in RACE_MISSING_VALUES if v)
                + " are counted as missing for coverage."
            ),
            "age_aggregation": (
                "MIMIC sets anchor_age to 91 for patients older than 89; these "
                "fall in the 90+ band and are not literal ages."
            ),
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(report, f, indent=2)
    return report


def write_flowchart(funnel: pd.DataFrame, path: Path, pairing_desc: str) -> None:
    """Write a Mermaid CONSORT-style inclusion/exclusion flow diagram."""
    lines = [
        "# Cohort construction flow",
        "",
        f"Paired Echo+ECG LVEF cohort ({pairing_desc}). Generated by `scripts/build_cohort.py`.",
        "",
        "```mermaid",
        "flowchart TD",
    ]
    rows = list(funnel.itertuples(index=False))
    for i, r in enumerate(rows):
        lines.append(
            f'    S{i}["{r.stage}<br/>studies = {r.n_studies:,}<br/>'
            f'patients = {r.n_subjects:,}<br/>DICOM files = {r.n_dicom_files:,}"]'
        )
    for i in range(len(rows) - 1):
        excluded = rows[i].n_studies - rows[i + 1].n_studies
        excluded_dcm = rows[i].n_dicom_files - rows[i + 1].n_dicom_files
        lines.append(f'    E{i}["excluded: {excluded:,} studies, {excluded_dcm:,} DICOM files"]')
    for i in range(len(rows) - 1):
        lines.append(f"    S{i} --> S{i + 1}")
        lines.append(f"    S{i} -.-> E{i}")
    lines.append("```")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--project",
        default=os.getenv("GCP_PROJECT_ID"),
        help="Billing GCP project (default: $GCP_PROJECT_ID).",
    )
    ap.add_argument(
        "--pair-by",
        choices=["window", "admission"],
        default="window",
        help="ECG pairing strategy: nearest within a time window "
        "('window', default) or nearest ECG in the same hospital "
        "admission ('admission', ignores the window).",
    )
    ap.add_argument(
        "--window-hours",
        type=float,
        default=24.0,
        help="Symmetric echo<->ECG gap in hours; sets the default for "
        "both sides (window mode only; default: 24).",
    )
    ap.add_argument(
        "--window-before-hours",
        type=float,
        default=None,
        help="Max hours an ECG may precede the echo (overrides "
        "--window-hours for the 'before' side, e.g. 720 = 30 days).",
    )
    ap.add_argument(
        "--window-after-hours",
        type=float,
        default=None,
        help="Max hours an ECG may follow the echo (overrides "
        "--window-hours for the 'after' side).",
    )
    ap.add_argument(
        "--lvef-min",
        type=float,
        default=0.0,
        help="Drop LVEF results below this value (default: 0).",
    )
    ap.add_argument(
        "--lvef-max",
        type=float,
        default=100.0,
        help="Drop LVEF results above this value (default: 100).",
    )
    ap.add_argument(
        "--no-require-admission",
        dest="require_admission",
        action="store_false",
        help="Keep pairs without a matching admission (race may be null).",
    )
    ap.add_argument(
        "--output-dir",
        default=str(repo_root / "cohort"),
        help="Directory for cohort outputs (default: <repo>/cohort).",
    )
    ap.add_argument(
        "--logs-dir",
        default=str(repo_root / "logs"),
        help="Directory for run logs / summaries (default: <repo>/logs).",
    )
    ap.add_argument(
        "--format",
        choices=["parquet", "csv"],
        default="csv",
        help="Paired cohort output format (default: csv).",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the funnel only; do not download/write the cohort.",
    )
    ap.add_argument(
        "--max-bytes-billed-gib",
        type=float,
        default=DEFAULT_MAX_BYTES_BILLED / GIB,
        help="Hard BigQuery limit for each query in GiB (default: 25).",
    )
    args = ap.parse_args()

    if args.max_bytes_billed_gib <= 0:
        ap.error("--max-bytes-billed-gib must be positive.")
    maximum_bytes_billed = int(args.max_bytes_billed_gib * GIB)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    before_h = (
        args.window_before_hours if args.window_before_hours is not None else args.window_hours
    )
    after_h = args.window_after_hours if args.window_after_hours is not None else args.window_hours
    if before_h < 0 or after_h < 0:
        ap.error("window-before-hours / window-after-hours must be non-negative.")

    client = get_client(args.project)
    if args.pair_by == "admission":
        pairing_desc = "admission (same-stay)"
    elif before_h == after_h:
        pairing_desc = f"window +/-{before_h:.3g}h"
    else:
        pairing_desc = f"window -{before_h:.3g}h..+{after_h:.3g}h (before..after)"
    log.info(
        "BigQuery project: %s | pair_by: %s | LVEF in [%g, %g] | require_admission=%s",
        args.project,
        pairing_desc,
        args.lvef_min,
        args.lvef_max,
        args.require_admission or args.pair_by == "admission",
    )

    cte_sql = build_cte_sql(
        before_h, after_h, args.lvef_min, args.lvef_max, args.require_admission, args.pair_by
    )

    log.info("Computing inclusion/exclusion funnel ...")
    funnel = run_funnel(
        client,
        cte_sql,
        args.pair_by,
        args.require_admission,
        maximum_bytes_billed=maximum_bytes_billed,
    )
    for r in funnel.itertuples(index=False):
        log.info(
            "  %-46s studies=%-7d patients=%-7d dicoms=%-9d (excluded %d studies)",
            r.stage,
            r.n_studies,
            r.n_subjects,
            r.n_dicom_files,
            r.excluded_studies,
        )

    funnel.to_json(out_dir / "cohort_funnel.json", orient="records", indent=2)
    funnel.to_csv(out_dir / "cohort_funnel.csv", index=False)
    write_flowchart(funnel, out_dir / "cohort_flowchart.md", pairing_desc)
    # D05 also expects a paper-ready table under results/
    results_dir = repo_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    funnel.to_csv(results_dir / "cohort_flow.csv", index=False)
    log.info("Wrote funnel + flowchart to %s (and results/cohort_flow.csv)", out_dir)

    log.info("LVEF source breakdown (at LVEF-selection stage):")
    lvef_src = run_lvef_breakdown(client, cte_sql, maximum_bytes_billed=maximum_bytes_billed)
    for r in lvef_src.itertuples(index=False):
        if r.excluded:
            log.info(
                "  %-18s studies=%-7d mean=%-5s [excluded #75]",
                r.lvef_measurement,
                r.n_studies,
                r.mean_lvef,
            )
        else:
            log.info(
                "  %-18s studies=%-7d (%.2f%%) mean=%-5s %s",
                r.lvef_measurement,
                r.n_studies,
                r.pct,
                r.mean_lvef,
                "[fallback]" if r.is_fallback else "[primary]",
            )
    n_upper_only = int(lvef_src.loc[lvef_src["excluded"], "n_studies"].sum())
    log.info(
        "  %d studies drop at label selection (pre-pairing): "
        "only reading is a range upper bound (#75)",
        n_upper_only,
    )
    lvef_src.to_json(out_dir / "cohort_lvef_sources.json", orient="records", indent=2)
    lvef_src.to_csv(out_dir / "cohort_lvef_sources.csv", index=False)

    if args.dry_run:
        log.info("--dry-run set; skipping cohort download.")
        return

    log.info("Fetching paired cohort ...")
    cohort = run_fetch(client, cte_sql, maximum_bytes_billed=maximum_bytes_billed)

    dupes = cohort.duplicated(subset=["subject_id", "echo_study_id"]).sum()
    if dupes:
        raise RuntimeError(f"Found {dupes} duplicate (subject_id, echo_study_id) rows.")
    log.info(
        "Paired cohort: %d rows | %d unique patients | dupes=0",
        len(cohort),
        cohort["subject_id"].nunique(),
    )

    add_age_bands(cohort)
    add_lvef_range_columns(cohort)

    if args.format == "parquet":
        out_path = out_dir / "paired.parquet"
        cohort.to_parquet(out_path, index=False)
    else:
        out_path = out_dir / "paired.csv"
        cohort.to_csv(out_path, index=False)
    log.info("Wrote %s", out_path)

    logs_dir = Path(args.logs_dir)
    summary_path = logs_dir / "cohort_summary.json"
    summary = write_cohort_summary(cohort, summary_path, args.lvef_min, args.lvef_max)
    s = summary["lvef"]
    log.info(
        "LVEF summary: n=%d mean=%.2f std=%.2f min=%.1f max=%.1f missing_rate=%.4f",
        s["n_valid"],
        s["mean"],
        s["std"],
        s["min"],
        s["max"],
        s["missing_rate"],
    )
    log.info(
        "EF<=40 gate: prevalence=%.4f (%d/%d positive)",
        summary["ef_le_40"]["prevalence"],
        summary["ef_le_40"]["n_positive"],
        s["n_valid"],
    )
    log.info("Wrote LVEF summary to %s", summary_path)

    coverage_path = logs_dir / "demographics_coverage.json"
    coverage = write_demographics_coverage(cohort, coverage_path)
    log.info("Demographic coverage (%% non-missing):")
    for field, c in coverage["fields"].items():
        log.info(
            "  %-9s %6.2f%% (%d/%d present)",
            field,
            c["coverage"] * 100,
            c["n_present"],
            coverage["n_rows"],
        )
    log.info("Wrote demographic coverage to %s", coverage_path)


if __name__ == "__main__":
    main()
