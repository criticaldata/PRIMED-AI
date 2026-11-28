#!/usr/bin/env python3
"""Draw the label-audit sample and write the blinded reader sheet plus its key.

Needs the joined manifest and the per-example predictions scored on it, so it has to run
where the credentialed data lives. Everything it writes carries MIMIC study ids and stays
under the gitignored annotation/output/.

Example:
  python scripts/annotation/select_annotation_cases.py \
    --predictions results/missing_modality.json --out annotation/output/
  python scripts/annotation/select_annotation_cases.py \
    --predictions results/kfold/kfold_results.json --practice 3
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from primed_ai.annotation import selection, sheets
from primed_ai.probes.common import sha256_file
from primed_ai.utils.run_manifest import get_git_sha

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("select_annotation_cases")

# the checkout this script sits in, which is not necessarily where primed_ai is installed from
OUTPUT_DIR = Path(__file__).resolve().parents[2] / "annotation" / "output"


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--manifest", default="data/processed/echo_hubert_manifest.parquet")
    ap.add_argument(
        "--predictions",
        required=True,
        help="missing_modality.json from evaluate_missing_modality.py, or kfold_results.json "
        "from run_kfold_cv.py for pooled out-of-fold predictions.",
    )
    ap.add_argument("--split", default="test", choices=sorted(selection.PREDICTION_BLOCKS))
    ap.add_argument("--n-near", type=int, default=20)
    ap.add_argument("--n-error", type=int, default=20)
    ap.add_argument("--n-random", type=int, default=10)
    ap.add_argument("--near-low", type=float, default=35.0)
    ap.add_argument("--near-high", type=float, default=45.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mode", choices=("visual", "report"), default="visual")
    ap.add_argument(
        "--practice",
        type=int,
        default=0,
        metavar="N",
        help="Also write practice_sheet.xlsx with N cases from outside the sample.",
    )
    ap.add_argument("--out", default=str(OUTPUT_DIR))
    ap.add_argument(
        "--force-out", action="store_true", help="Allow --out outside annotation/output/."
    )
    ap.add_argument("--overwrite", action="store_true", help="Replace an existing case key.")
    args = ap.parse_args()

    for path in (args.manifest, args.predictions):
        if not Path(path).is_file():
            raise SystemExit(f"not found: {path}")
    out = sheets.resolve_out_dir(args.out, OUTPUT_DIR, args.force_out)
    if (out / "case_key.parquet").exists() and not args.overwrite:
        raise SystemExit(
            f"{out / 'case_key.parquet'} already exists. A sheet that is out with a reader can "
            "only be scored against the key it was drawn with, so a redraw needs --overwrite."
        )

    cases = selection.load_cases(args.manifest, args.predictions, args.split)
    try:
        sample, practice, shortfalls = selection.select_cases(
            cases,
            n_near=args.n_near,
            n_error=args.n_error,
            n_random=args.n_random,
            near_low=args.near_low,
            near_high=args.near_high,
            seed=args.seed,
            n_practice=args.practice,
        )
    except ValueError as err:
        ap.error(str(err))

    sheets.save_workbook(sheets.labeling_workbook(sample, args.mode), out / "labeling_sheet.xlsx")
    sample.to_parquet(out / "case_key.parquet", index=False)
    if args.practice:
        sheets.save_workbook(
            sheets.labeling_workbook(practice, args.mode), out / "practice_sheet.xlsx"
        )

    counts = {s: int((sample["stratum"] == s).sum()) for s in selection.STRATA}
    (out / "selection_manifest.json").write_text(
        json.dumps(
            {
                "task": "label_audit_case_selection",
                "manifest": str(Path(args.manifest).resolve()),
                "manifest_sha256": sha256_file(args.manifest),
                "predictions": str(Path(args.predictions).resolve()),
                "predictions_sha256": sha256_file(args.predictions),
                "split": args.split,
                "mode": args.mode,
                "seed": args.seed,
                "near_window": [args.near_low, args.near_high],
                "n_eligible": len(cases),
                "stratum_counts": counts,
                "shortfalls": shortfalls,
                "n_practice": len(practice),
                "git_sha": get_git_sha(),
                "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            },
            indent=2,
        )
    )
    log.info("selected %d of %d held-out studies: %s", len(sample), len(cases), counts)
    log.info("wrote labeling_sheet.xlsx, case_key.parquet and selection_manifest.json to %s", out)
    log.info("only labeling_sheet.xlsx goes to the reader; the key stays with whoever scores")


if __name__ == "__main__":
    main()
