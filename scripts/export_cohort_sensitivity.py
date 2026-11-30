#!/usr/bin/env python3
"""Build the consolidated D07 cohort-sensitivity artifact (docs/results/cohort_sensitivity.json).

``run_cohort_sensitivity.py`` writes one funnel per scenario under ``logs/``. The committed
JSON also records embedding coverage of each final cohort and the drift between the live ±24 h
cohort and the locked local manifest. Neither of those was scripted when #90 published the
file. This script produces the whole artifact in one run:

1. the three funnels (±24 h, ±48 h, same admission), each preflighted with a dry run
   against the same byte caps as ``run_cohort_sensitivity.py``;
2. the final rows of each scenario, matched against the EchoJEPA study inventory and the
   HuBERT-ECG record inventory;
3. the live ±24 h pairs compared with the local manifest's (echo_study_id, ecg_study_id).

Only aggregate counts are written. No subject, study or record identifiers leave the machine.

Pass ``--check docs/results/cohort_sensitivity.json`` to compare the result with the
committed file. The script exits non-zero and lists every differing field, so a rerun that
no longer reproduces the artifact fails loudly instead of overwriting it. Use ``--run-date``
to pin the date when checking.

Example:
  python scripts/export_cohort_sensitivity.py --project "$GCP_PROJECT_ID" \\
      --echo-inventory data/interim/echo_study_embeddings_vjepa2.1-vitl-mimic-pt-100.parquet \\
      --ecg-inventory data/interim/hubert_ecg_embeddings.parquet \\
      --local-manifest data/processed/echo_hubert_manifest.parquet \\
      --run-date 2026-09-21 --check docs/results/cohort_sensitivity.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
from build_cohort import (
    DEFAULT_MAX_BYTES_BILLED,
    GIB,
    build_cte_sql,
    build_funnel_sql,
    estimate_query_bytes,
    get_client,
    run_fetch,
    run_funnel,
)
from run_cohort_sensitivity import DEFAULT_MAX_TOTAL_BYTES_BILLED

N_COMMON_STAGES = 5
SCENARIOS = {
    "window_24h": {"pair_by": "window", "hours": 24.0},
    "window_48h": {"pair_by": "window", "hours": 48.0},
    "same_admission": {"pair_by": "admission", "hours": 24.0},
}
BASELINE = "window_24h"

SOURCES = {
    "echo_studies": "physionet-data.mimiciv_echo.echo_study_list",
    "echo_records": "physionet-data.mimiciv_echo.echo_record_list",
    "echo_measurements": "physionet-data.mimiciv_echo.structured_measurement",
    "ecg_records": "physionet-data.mimiciv_ecg.record_list",
    "admissions": "physionet-data.mimiciv_3_1_hosp.admissions",
    "patients": "physionet-data.mimiciv_3_1_hosp.patients",
}

# The pairing decision is the team's call from #62, not something this script derives. It is
# fixed text here so a rerun cannot quietly rewrite it. The numbers in the sentences are filled
# from the run.
CANONICAL_DECISION = (
    "Keep nearest ECG within +/-24 hours as the primary cohort. Report +/-48 hours and "
    "same-admission matching as sensitivity analyses; do not silently replace the canonical "
    "manifest."
)


def _stage_label(stage: str) -> str:
    """Strip the 'N. ' step prefix build_cohort puts on every funnel label."""
    return re.sub(r"^\d+\.\s*", "", str(stage))


def _counts(row: Mapping[str, Any]) -> dict[str, int]:
    return {
        "n_studies": int(row["n_studies"]),
        "n_subjects": int(row["n_subjects"]),
        "excluded_studies": int(row["excluded_studies"]),
    }


def common_funnel(funnels: Mapping[str, pd.DataFrame]) -> list[dict[str, Any]]:
    """The first five stages, which every scenario shares. Refuses if they disagree."""
    reference = None
    for name, funnel in funnels.items():
        if len(funnel) != N_COMMON_STAGES + 2:
            raise ValueError(f"{name}: expected {N_COMMON_STAGES + 2} stages, got {len(funnel)}")
        head = [
            {"stage": _stage_label(row["stage"]), **_counts(row)}
            for _, row in funnel.head(N_COMMON_STAGES).iterrows()
        ]
        if reference is None:
            reference = head
        elif head != reference:
            raise ValueError(f"{name}: shared funnel stages differ from {BASELINE}")
    return reference or []


def scenario_block(
    name: str,
    funnel: pd.DataFrame,
    baseline_rows: int,
    coverage: Mapping[str, int],
) -> dict[str, Any]:
    pair_stage, final_stage = funnel.iloc[N_COMMON_STAGES], funnel.iloc[N_COMMON_STAGES + 1]
    if SCENARIOS[name]["pair_by"] == "admission":
        keys = ("echo_within_admission", "final_same_admission_pair")
    else:
        keys = ("pairing_stage", "final_after_admission")
    final_rows = int(final_stage["n_studies"])
    if coverage["n_rows"] != final_rows:
        raise ValueError(
            f"{name}: fetched {coverage['n_rows']} rows but the funnel ends at {final_rows}"
        )
    gain = final_rows - baseline_rows
    return {
        "scenario": name,
        keys[0]: _counts(pair_stage),
        keys[1]: _counts(final_stage),
        "gain_vs_24h": gain,
        "gain_vs_24h_pct": round(gain / baseline_rows * 100, 2) if baseline_rows else 0.0,
        "echo_embedding_rows": int(coverage["echo_embedding_rows"]),
        "ecg_embedding_rows": int(coverage["ecg_embedding_rows"]),
        "both_embedding_rows": int(coverage["both_embedding_rows"]),
    }


def embedding_coverage(
    rows: pd.DataFrame, echo_keys: pd.DataFrame, ecg_keys: pd.DataFrame
) -> dict[str, int]:
    """Count final-cohort rows that have a cached echo study vector and ECG record vector."""
    echo_index = pd.MultiIndex.from_frame(
        echo_keys[["subject_id", "echo_study_id"]].astype("int64")
    )
    ecg_index = pd.MultiIndex.from_frame(ecg_keys[["subject_id", "ecg_study_id"]].astype("int64"))
    row_echo = pd.MultiIndex.from_frame(rows[["subject_id", "echo_study_id"]].astype("int64"))
    row_ecg = pd.MultiIndex.from_arrays(
        [rows["subject_id"].astype("int64"), rows["ecg_record_id"].astype("int64")]
    )
    has_echo = row_echo.isin(echo_index)
    has_ecg = row_ecg.isin(ecg_index)
    return {
        "n_rows": int(len(rows)),
        "echo_embedding_rows": int(has_echo.sum()),
        "ecg_embedding_rows": int(has_ecg.sum()),
        "both_embedding_rows": int((has_echo & has_ecg).sum()),
    }


def release_drift(live_24h: pd.DataFrame, local_manifest: pd.DataFrame) -> dict[str, Any]:
    """Compare live ±24 h echo->ECG pairs with the locked local manifest's pairs."""
    live = live_24h.set_index("echo_study_id")["ecg_record_id"].astype("int64")
    local = local_manifest.set_index("echo_study_id")["ecg_study_id"].astype("int64")
    for label, series in (("live", live), ("local", local)):
        if series.index.duplicated().any():
            raise ValueError(f"{label} cohort has more than one row per echo study")
    shared = live.index.intersection(local.index)
    changed = int((live.loc[shared] != local.loc[shared]).sum())
    old_only = int(len(local.index.difference(live.index)))
    live_only = int(len(live.index.difference(local.index)))
    if live_only == 0 and changed == 0:
        interpretation = (
            f"The live result is a strict {len(live):,}-row subset of the corrected "
            f"{len(local):,}-row local manifest. Preserve the existing manifest for reported "
            "models until the team locks the source snapshot and explicitly approves a rebuild."
        )
    else:
        interpretation = (
            f"The live result differs from the corrected {len(local):,}-row local manifest: "
            f"{live_only} live-only studies and {changed} shared studies with a different ECG "
            "pair. Review before any rebuild."
        )
    return {
        "corrected_local_manifest_rows": int(len(local)),
        "live_24h_rows": int(len(live)),
        "shared_echo_studies": int(len(shared)),
        "old_only_echo_studies": old_only,
        "live_only_echo_studies": live_only,
        "identical_echo_ecg_pairs": int(len(shared)) - changed,
        "shared_echo_studies_with_changed_ecg_pair": changed,
        "interpretation": interpretation,
    }


def findings(
    common: list[dict[str, Any]],
    scenarios: list[dict[str, Any]],
    *,
    material_gain_pct: float,
) -> dict[str, Any]:
    base = next(s for s in scenarios if s["scenario"] == BASELINE)
    eligible = common[-1]["n_studies"]
    failed = base["pairing_stage"]["excluded_studies"]
    failed_pct = failed / eligible * 100 if eligible else 0.0
    wider = {s["scenario"]: s for s in scenarios if s["scenario"] != BASELINE}
    w48, adm = wider["window_48h"], wider["same_admission"]
    final_key = {
        "window_48h": "final_after_admission",
        "same_admission": "final_same_admission_pair",
    }
    coverage_binding = any(
        s["both_embedding_rows"]
        < s[final_key.get(s["scenario"], "final_after_admission")]["n_studies"]
        for s in scenarios
    )
    return {
        "binding_constraint": (
            f"The ECG-to-echo time window: {failed:,} of {eligible:,} studies with a point LVEF "
            f"and subject-level ECG overlap ({failed_pct:.2f}%) fail the +/-24 hour pairing stage."
        ),
        "embedding_coverage_is_binding": coverage_binding,
        "material_growth_by_relaxing_window": w48["gain_vs_24h_pct"] >= material_gain_pct,
        # Every wider scenario only adds rows by admitting temporally weaker pairs, which is
        # the definition of weakening the protocol, so this is false by construction.
        "material_growth_without_weakening_pairing_protocol": False,
        "canonical_decision": CANONICAL_DECISION,
        "rationale": (
            f"The 48-hour rule adds {w48['gain_vs_24h']:,} rows ({w48['gain_vs_24h_pct']:.2f}%) "
            f"and same-admission matching adds {adm['gain_vs_24h']:,} "
            f"({adm['gain_vs_24h_pct']:.2f}%), but both admit temporally weaker pairs. "
            + (
                "Every recovered row already has both frozen embeddings, so encoder extraction "
                "is not the limiting step."
                if not coverage_binding
                else "Some recovered rows lack a frozen embedding, so extraction also limits "
                "the cohort."
            )
        ),
    }


def assemble(
    *,
    run_date: str,
    funnels: Mapping[str, pd.DataFrame],
    coverage: Mapping[str, Mapping[str, int]],
    drift: dict[str, Any],
    echo_inventory: dict[str, Any],
    ecg_inventory: dict[str, Any],
    estimate_gib_per_scenario: float,
    max_gib_per_query: float,
    max_gib_preflight_total: float,
    material_gain_pct: float = 10.0,
) -> dict[str, Any]:
    missing = set(SCENARIOS) - set(funnels)
    if missing:
        raise ValueError(f"missing scenario funnels: {sorted(missing)}")
    common = common_funnel({name: funnels[name] for name in SCENARIOS})
    baseline_rows = int(funnels[BASELINE].iloc[-1]["n_studies"])
    scenarios = [
        scenario_block(name, funnels[name], baseline_rows, coverage[name]) for name in SCENARIOS
    ]
    return {
        "task": "D07_cohort_recovery",
        "issue": 62,
        "run_date": run_date,
        "sources": {
            **SOURCES,
            "echo_embedding_inventory": echo_inventory,
            "ecg_embedding_inventory": ecg_inventory,
        },
        "query_safety": {
            "estimate_gib_per_scenario": estimate_gib_per_scenario,
            "max_gib_per_query": _whole(max_gib_per_query),
            "max_gib_preflight_total": _whole(max_gib_preflight_total),
        },
        "common_funnel": common,
        "scenarios": scenarios,
        "findings": findings(common, scenarios, material_gain_pct=material_gain_pct),
        "release_drift": drift,
    }


def _whole(value: float) -> float | int:
    return int(value) if float(value).is_integer() else value


def diff_json(expected: Any, actual: Any, path: str = "") -> list[str]:
    """Every leaf path where two JSON documents disagree."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        out = []
        for key in sorted(set(expected) | set(actual)):
            sub = f"{path}.{key}" if path else str(key)
            if key not in actual:
                out.append(f"{sub}: missing from the new result")
            elif key not in expected:
                out.append(f"{sub}: not in the committed file")
            else:
                out += diff_json(expected[key], actual[key], sub)
        return out
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return [f"{path}: length {len(expected)} != {len(actual)}"]
        return [
            line
            for i, (e, a) in enumerate(zip(expected, actual))
            for line in diff_json(e, a, f"{path}[{i}]")
        ]
    if expected != actual:
        return [f"{path}: committed {expected!r}, new {actual!r}"]
    return []


def _parquet_keys(path: Path, columns: list[str]) -> pd.DataFrame:
    return pd.read_parquet(path, columns=columns)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--project", default=os.getenv("GCP_PROJECT_ID"))
    ap.add_argument("--echo-inventory", type=Path, required=True)
    ap.add_argument("--ecg-inventory", type=Path, required=True)
    ap.add_argument("--local-manifest", type=Path, required=True)
    ap.add_argument("--echo-model", default="vjepa2.1-vitl-mimic-pt-100")
    ap.add_argument("--ecg-model", default="HuBERT-ECG")
    ap.add_argument("--run-date", default=dt.date.today().isoformat())
    ap.add_argument("--output", type=Path, default=Path("logs/cohort_sensitivity.json"))
    ap.add_argument(
        "--check",
        type=Path,
        help="Committed JSON to compare against; exit 1 listing every difference.",
    )
    ap.add_argument("--max-bytes-billed-gib", type=float, default=DEFAULT_MAX_BYTES_BILLED / GIB)
    ap.add_argument(
        "--max-total-bytes-billed-gib", type=float, default=DEFAULT_MAX_TOTAL_BYTES_BILLED / GIB
    )
    args = ap.parse_args()

    client = get_client(args.project)
    max_bytes = int(args.max_bytes_billed_gib * GIB)
    ctes = {
        name: build_cte_sql(spec["hours"], spec["hours"], 0.0, 100.0, True, spec["pair_by"])
        for name, spec in SCENARIOS.items()
    }

    # Preflight every query (funnel and row fetch) before any of them is billed.
    funnel_estimates, all_estimates = {}, []
    for name, cte in ctes.items():
        funnel_sql = build_funnel_sql(cte, SCENARIOS[name]["pair_by"], True)
        fetch_sql = cte + "SELECT * FROM final ORDER BY subject_id, echo_study_id"
        funnel_estimates[name] = estimate_query_bytes(client, funnel_sql)
        all_estimates += [funnel_estimates[name], estimate_query_bytes(client, fetch_sql)]
    if max(all_estimates) > max_bytes:
        ap.error(f"an estimated query exceeds the {args.max_bytes_billed_gib:g} GiB cap")
    if sum(all_estimates) > args.max_total_bytes_billed_gib * GIB:
        ap.error(f"estimated total exceeds {args.max_total_bytes_billed_gib:g} GiB cap")

    echo_keys = _parquet_keys(args.echo_inventory, ["subject_id", "echo_study_id"])
    ecg_keys = _parquet_keys(args.ecg_inventory, ["subject_id", "ecg_study_id"])

    funnels, coverage, rows = {}, {}, {}
    for name, cte in ctes.items():
        funnels[name] = run_funnel(
            client, cte, SCENARIOS[name]["pair_by"], True, maximum_bytes_billed=max_bytes
        )
        rows[name] = run_fetch(client, cte, maximum_bytes_billed=max_bytes)
        coverage[name] = embedding_coverage(rows[name], echo_keys, ecg_keys)

    local = _parquet_keys(args.local_manifest, ["echo_study_id", "ecg_study_id"])
    result = assemble(
        run_date=args.run_date,
        funnels=funnels,
        coverage=coverage,
        drift=release_drift(rows[BASELINE], local),
        echo_inventory={"model": args.echo_model, "study_rows": int(len(echo_keys))},
        ecg_inventory={"model": args.ecg_model, "record_rows": int(len(ecg_keys))},
        estimate_gib_per_scenario=round(max(funnel_estimates.values()) / GIB, 3),
        max_gib_per_query=args.max_bytes_billed_gib,
        max_gib_preflight_total=args.max_total_bytes_billed_gib,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")

    if args.check:
        differences = diff_json(json.loads(args.check.read_text()), result)
        if differences:
            print(f"\n{len(differences)} field(s) differ from {args.check}:", file=sys.stderr)
            for line in differences:
                print(f"  {line}", file=sys.stderr)
            raise SystemExit(1)
        print(f"matches {args.check}")


if __name__ == "__main__":
    main()
