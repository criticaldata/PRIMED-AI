"""Workbook layout for the label-audit sheets, plus the guard on where they get written.

The reader's sheet deliberately has no recorded LVEF (visual mode), prediction, stratum or
residual column -- those live in ``case_key.parquet`` only. Filled sheets carry MIMIC study
ids, so they are DUA-protected and belong under the gitignored ``annotation/output/``.
"""

from __future__ import annotations

import io
import logging
import re
import subprocess
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, Protection
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

log = logging.getLogger(__name__)

GUIDE = "docs/annotation/annotator_guide.md"

# guideline classes: 30–40 is the top of EF<=40 and 41–49 is mildly reduced, so the band
# alone says which side of the gate the reader is on
EF_BANDS = ("<30", "30–40", "41–49", "50–59", "≥60")
IMAGE_QUALITY = ("good", "adequate", "poor", "non-diagnostic")
CONFIDENCE = ("high", "medium", "low")
REPORT_MATCH = ("yes", "no", "can't tell")
DECISIONS = ("label_correct", "label_wrong", "indeterminate")
ERROR_TYPES = (
    "wrong_source_field",
    "transcription",
    "range_or_unit_artifact",
    "measurement_method_disagreement",
    "image_quality",
    "other",
)
# whole numbers only; report_lvef is a transcription, so it gets the full physical range
EF_NUMBER_RANGES = {"reader_ef_point": (5, 85), "report_lvef": (1, 100)}

LABELING_COLUMNS = (
    "case_id",
    "study_ref",
    "reader_ef_band",
    "reader_ef_point",
    "image_quality",
    "confidence",
    "views_used",
    "comment",
    "reader_initials",
    "date",
)
# Report mode shows the recorded value, because checking it against the report is the task.
REPORT_COLUMNS = ("recorded_lvef", "label_matches_report", "report_lvef")
ADJUDICATION_COLUMNS = (
    "case_id",
    "study_ref",
    "recorded_lvef",
    "recorded_lvef_upper",
    "lvef_measurement",
    "reader_ef_band",
    "reader_ef_point",
    "reader_comment",
    "flag_reason",
    "adjudicator_decision",
    "error_type",
    "adjudicator_ef_band",
    "adjudicator_comment",
    "adjudicator_initials",
    "date",
)
# What the reader must never be shown; the tests hold the labeling sheet to this.
BLINDED_COLUMNS = (
    "recorded_lvef",
    "recorded_lvef_upper",
    "lvef",
    "prediction",
    "residual",
    "stratum",
)

DROPDOWNS = {
    "reader_ef_band": EF_BANDS,
    "image_quality": IMAGE_QUALITY,
    "confidence": CONFIDENCE,
    "label_matches_report": REPORT_MATCH,
    "adjudicator_decision": DECISIONS,
    "error_type": ERROR_TYPES,
    "adjudicator_ef_band": EF_BANDS,
}
WIDTHS = {
    "views_used": 22,
    "comment": 44,
    "reader_comment": 44,
    "adjudicator_comment": 44,
    "flag_reason": 34,
    "error_type": 32,
}
LABELING_LOCKED = ("case_id", "study_ref", "recorded_lvef")
ADJUDICATION_LOCKED = ADJUDICATION_COLUMNS[:9]

LABELING_INSTRUCTIONS = (
    "1. One row per echo study. Open the study named in study_ref in your DICOM viewer.",
    "2. Start with A4C and A2C; add PLAX/PSAX if you need them.",
    "3. reader_ef_band: pick the band you would report clinically.",
    "4. reader_ef_point: optional whole number, only if you are confident in it.",
    "5. image_quality: good / adequate / poor / non-diagnostic.",
    "6. confidence: how sure you are of the band (high / medium / low).",
    "7. Non-diagnostic study: set image_quality to non-diagnostic and leave the band empty.",
    "8. Do not look up the patient's other records or try to guess a model output.",
    "9. Do not edit rows you have already returned.",
    "10. The sheet holds MIMIC study ids: approved storage only, never email or git.",
)
ADJUDICATION_INSTRUCTIONS = (
    "1. These are only the cases the reader's answer flagged. You must not be the reader.",
    "2. Review the study yourself. recorded_lvef is the label; if recorded_lvef_upper is "
    "filled, the report gave a range and the label is its low end.",
    "3. adjudicator_decision: label_wrong only if your own read is 10 or more points from "
    "the recorded value or range, or clearly on the other side of 40.",
    "4. error_type: fill it in when the label is wrong.",
    "5. lvef_measurement is the structured field the recorded LVEF was taken from.",
    "6. flag_reason says why the case is here; it is not a verdict.",
    "7. You are judging the recorded label. No model output is shown, on purpose.",
    "8. adjudicator_ef_band: your own read of the study.",
    "9. Use indeterminate when the images cannot settle it.",
    "10. The sheet holds MIMIC study ids: approved storage only, never email or git.",
)


def labeling_columns(mode: str = "visual") -> tuple[str, ...]:
    if mode == "visual":
        return LABELING_COLUMNS
    if mode == "report":
        return (
            *LABELING_COLUMNS[:2],
            REPORT_COLUMNS[0],
            *LABELING_COLUMNS[2:],
            *REPORT_COLUMNS[1:],
        )
    raise ValueError(f"unknown mode {mode!r}; use 'visual' or 'report'")


def _workbook(
    columns, rows: pd.DataFrame | None, locked, instructions, n_blank: int = 50
) -> Workbook:
    wb = Workbook()
    ws = wb.active
    ws.title = "cases"
    ws.append(list(columns))
    for cell in ws[1]:
        cell.font = Font(bold=True)
    n_rows = n_blank if rows is None else len(rows)
    if rows is not None:
        for rec in rows.reindex(columns=list(columns)).itertuples(index=False):
            ws.append([None if pd.isna(v) else v for v in rec])

    last = max(n_rows, 1) + 1
    for i, col in enumerate(columns, start=1):
        letter = get_column_letter(i)
        ws.column_dimensions[letter].width = WIDTHS.get(col, max(14, len(col) + 3))
        span = f"{letter}2:{letter}{last}"
        if col in DROPDOWNS:
            dv = DataValidation(
                type="list", formula1='"' + ",".join(DROPDOWNS[col]) + '"', allow_blank=True
            )
            dv.error = "Pick a value from the list."
            ws.add_data_validation(dv)
            dv.add(span)
        elif col in EF_NUMBER_RANGES:
            lo, hi = EF_NUMBER_RANGES[col]
            dv = DataValidation(
                type="whole",
                operator="between",
                formula1=str(lo),
                formula2=str(hi),
                allow_blank=True,
            )
            dv.error = f"Whole number between {lo} and {hi}, or leave it empty."
            ws.add_data_validation(dv)
            dv.add(span)
        if col not in locked:
            for row in range(2, last + 1):
                ws.cell(row=row, column=i).protection = Protection(locked=False)

    ws.freeze_panes = "A2"
    # no password: this stops accidental edits to ids and headers, it is not access control
    ws.protection.sheet = True
    ws.protection.formatColumns = False
    ws.protection.formatRows = False

    info = wb.create_sheet("instructions")
    info.column_dimensions["A"].width = 100
    for line in instructions:
        info.append([line])
    info.append([f"Full guide: {GUIDE}"])

    # fixed stamps so regenerating the committed templates is not a git diff
    wb.properties.created = wb.properties.modified = datetime(2026, 1, 1)
    return wb


def labeling_workbook(rows: pd.DataFrame | None = None, mode: str = "visual") -> Workbook:
    """Reader's sheet. ``rows`` needs case_id and study_ref (plus recorded_lvef in report mode)."""
    return _workbook(labeling_columns(mode), rows, LABELING_LOCKED, LABELING_INSTRUCTIONS)


def adjudication_workbook(rows: pd.DataFrame | None = None) -> Workbook:
    return _workbook(ADJUDICATION_COLUMNS, rows, ADJUDICATION_LOCKED, ADJUDICATION_INSTRUCTIONS)


def save_workbook(wb: Workbook, path: str | Path) -> None:
    """Save so that identical content gives identical bytes.

    openpyxl stamps the save time into docProps/core.xml and the zip writer stamps every
    member, so both are pinned here.
    """
    buf = io.BytesIO()
    wb.save(buf)
    stamp = re.compile(rb"(<dcterms:modified[^>]*>)[^<]*")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(buf) as src, zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as dst:
        for item in src.infolist():
            fixed = zipfile.ZipInfo(item.filename, date_time=(1980, 1, 1, 0, 0, 0))
            fixed.compress_type = zipfile.ZIP_DEFLATED
            fixed.external_attr = item.external_attr
            data = src.read(item.filename)
            if item.filename == "docProps/core.xml":
                data = stamp.sub(rb"\g<1>2026-01-01T00:00:00Z", data)
            dst.writestr(fixed, data)


def read_sheet(path: str | Path, columns) -> pd.DataFrame:
    """Read a filled-in ``cases`` sheet, refusing one that has lost a column."""
    df = pd.read_excel(path, sheet_name="cases", engine="openpyxl")
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing column(s) {missing}; was the header row edited?")
    return df[df["case_id"].notna()].reset_index(drop=True)


def resolve_out_dir(out: str | Path, allowed: str | Path, force: bool = False) -> Path:
    """Return ``out`` resolved, refusing anything outside ``allowed`` unless forced.

    ``allowed`` is the checkout's gitignored ``annotation/output/``. The scripts pass it from
    their own location, so it follows the checkout being run rather than wherever the package
    happens to be installed from.
    """
    out, allowed = Path(out).resolve(), Path(allowed).resolve()
    if out != allowed and allowed not in out.parents:
        if not force:
            raise SystemExit(
                f"refusing to write annotation files to {out}: they carry MIMIC study ids and "
                f"belong under {allowed} (gitignored). Pass --force-out to override."
            )
        # the directory has to exist first: a dir-only ignore rule does not match a bare name
        out.mkdir(parents=True, exist_ok=True)
        rc = subprocess.run(
            ["git", "check-ignore", "-q", str(out)], cwd=out, capture_output=True
        ).returncode
        # 0 = ignored, 1 = inside a work tree and NOT ignored, 128 = not in a repository
        if rc == 1:
            log.warning(
                "!!! %s is inside a git work tree and is NOT ignored. Do not commit anything "
                "written there: it holds DUA-protected study ids and labels.",
                out,
            )
    out.mkdir(parents=True, exist_ok=True)
    return out
