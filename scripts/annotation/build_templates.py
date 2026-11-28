#!/usr/bin/env python3
"""Write the two empty label-audit templates under annotation/templates/.

These are the only spreadsheets that get committed: headers, dropdowns and the instructions
tab, no rows. Output is byte-stable, so rerunning leaves no git diff.

Example:
  python scripts/annotation/build_templates.py
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from primed_ai.annotation import sheets

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("build_templates")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--out", default=str(Path(__file__).resolve().parents[2] / "annotation" / "templates")
    )
    args = ap.parse_args()

    out = Path(args.out)
    sheets.save_workbook(sheets.labeling_workbook(), out / "labeling_sheet_template.xlsx")
    sheets.save_workbook(sheets.adjudication_workbook(), out / "adjudication_sheet_template.xlsx")
    log.info("wrote labeling and adjudication templates to %s", out)


if __name__ == "__main__":
    main()
