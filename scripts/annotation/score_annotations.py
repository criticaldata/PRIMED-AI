#!/usr/bin/env python3
"""Score a completed label-audit sheet.

Without --adjudication: apply the disagreement rule and write adjudication_sheet.xlsx with
the flagged cases only. With it: write annotation_summary.json, which is aggregate-only (no
case or study ids) and is the one output that may be committed, after human review.

Example:
  python scripts/annotation/score_annotations.py \
    --labels annotation/output/labeling_sheet_completed.xlsx \
    --key annotation/output/case_key.parquet
  python scripts/annotation/score_annotations.py \
    --labels annotation/output/labeling_sheet_completed.xlsx \
    --key annotation/output/case_key.parquet \
    --adjudication annotation/output/adjudication_sheet_completed.xlsx
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from primed_ai.annotation import scoring, sheets

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("score_annotations")

# the checkout this script sits in, which is not necessarily where primed_ai is installed from
OUTPUT_DIR = Path(__file__).resolve().parents[2] / "annotation" / "output"


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--labels", required=True, help="Completed labeling sheet (.xlsx).")
    ap.add_argument("--key", required=True, help="case_key.parquet from the selection step.")
    ap.add_argument("--adjudication", help="Completed adjudication sheet (.xlsx).")
    ap.add_argument("--out", default=str(OUTPUT_DIR))
    ap.add_argument(
        "--force-out", action="store_true", help="Allow --out outside annotation/output/."
    )
    args = ap.parse_args()

    out = sheets.resolve_out_dir(args.out, OUTPUT_DIR, args.force_out)
    try:
        labels = sheets.read_sheet(args.labels, sheets.LABELING_COLUMNS)
        scored = scoring.flag_cases(labels, pd.read_parquet(args.key))
        if args.adjudication:
            adjudication = sheets.read_sheet(args.adjudication, sheets.ADJUDICATION_COLUMNS)
            summary = scoring.summarize(scored, adjudication)
    except ValueError as err:
        raise SystemExit(str(err)) from err

    if not args.adjudication:
        flagged = scoring.adjudication_rows(scored)
        sheets.save_workbook(sheets.adjudication_workbook(flagged), out / "adjudication_sheet.xlsx")
        log.info(
            "%d of %d cases flagged -> %s",
            len(flagged),
            len(scored),
            out / "adjudication_sheet.xlsx",
        )
        return

    (out / "annotation_summary.json").write_text(json.dumps(summary, indent=2))
    log.info("wrote %s", out / "annotation_summary.json")
    print(json.dumps(summary["by_stratum"], indent=2))


if __name__ == "__main__":
    main()
