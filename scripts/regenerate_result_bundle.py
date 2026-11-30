#!/usr/bin/env python3
"""E14b (#111): regenerate the single-split result bundle on the corrected manifest.

`docs/results/` currently mixes two cohort generations: the single-split JSONs and the
manifest line in SHA256SUMS trace to the legacy 1,208-row manifest (SHA-256 `81694c9b…`,
pre-#75, still holding `lvef_upper` = 100 rows), while `pooling_ablation.json` (#88) and
the k-fold run (#86) trace to the corrected 1,184-row manifest (`cfb7664f…`). This runs
the whole single-split pipeline, in order, on one manifest so the bundle has a single
provenance again:

  1. guard the input manifest (row count, not the legacy hash, expected hash)
  2. train_probes.py            -> probes/{ecg,echo,concat,fused}/
  3. evaluate_missing_modality  -> results/missing_modality.json
  4. evaluate_fairness          -> results/fairness/
  5. evaluate_calibration       -> results/calibration/{full,echo_dropped,ecg_dropped}/
  6. diagnose_baseline_gap      -> results/baseline_gap.json
  7. run_failure_analysis       -> results/failure/ (ridge) and results/failure_fused/
  8. export_result_bundle       -> docs/results/ + SHA256SUMS
  9. verify: the `shasum -c docs/results/SHA256SUMS` equivalent, and every bundle JSON
     that names a manifest must name this one

Every stage is a subprocess on the existing script, with the flags the README documents,
so this adds no second implementation of anything. Run from the repo root:

  python scripts/regenerate_result_bundle.py --manifest data/processed/echo_hubert_manifest.parquet

`--dry-run` prints the commands without running them. `--skip-train` reuses the current
checkpoints (only valid if they were trained on this same manifest).
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

from primed_ai.probes.common import sha256_file

# Pre-#75 manifest with the six lvef_upper = 100 test rows. Never regenerate from it.
LEGACY_MANIFEST_SHA256 = "81694c9ba20fbf4af596c942c0fa3acf76275248142204e02324681f7c7a982d"
LEGACY_MANIFEST_ROWS = 1208
# Corrected post-#75 manifest: the one pooling_ablation.json (#88) and the #86 k-fold run
# record as their input.
CORRECTED_MANIFEST_SHA256 = "cfb7664f5e95a3b8419ec6107ff71c8eb04fed15c9a14465f9cbc6b8ff2481ef"
CORRECTED_MANIFEST_ROWS = 1184

CALIBRATION_CONDITIONS = ("full", "echo_dropped", "ecg_dropped")
# The committed fairness artifact stratifies these two; keep it that way unless the team
# decides otherwise, so the rerun differs from the old file only in its inputs.
FAIRNESS_CONDITIONS = ("full", "echo_dropped")
# Bundle files that are not computed from the manifest and so carry no manifest hash.
NO_MANIFEST_HASH = frozenset({"cohort_sensitivity.json"})
HASH_KEYS = ("manifest_sha256", "input_sha256")


class ManifestError(SystemExit):
    pass


def count_rows(path: Path) -> int:
    import pyarrow.parquet as pq

    return pq.ParquetFile(path).metadata.num_rows


def check_manifest(
    path: Path,
    expected_rows: int = CORRECTED_MANIFEST_ROWS,
    expected_sha256: str | None = CORRECTED_MANIFEST_SHA256,
) -> str:
    """Refuse to regenerate from anything but the intended manifest. Returns its SHA-256."""
    if not path.is_file():
        raise ManifestError(f"manifest not found: {path}")
    digest = sha256_file(path)
    if digest == LEGACY_MANIFEST_SHA256:
        raise ManifestError(
            f"{path} is the legacy pre-#75 {LEGACY_MANIFEST_ROWS}-row manifest "
            f"({LEGACY_MANIFEST_SHA256[:8]}…), which still holds lvef_upper = 100 rows. "
            "Rebuild it with the corrected build_cohort.py (#85) before regenerating."
        )
    rows = count_rows(path)
    if rows != expected_rows:
        raise ManifestError(
            f"{path} has {rows} rows, expected {expected_rows}"
            + (" (the legacy pre-#75 row count)" if rows == LEGACY_MANIFEST_ROWS else "")
        )
    if expected_sha256 and digest != expected_sha256:
        raise ManifestError(
            f"{path} SHA-256 is {digest}, expected {expected_sha256}. Pass "
            "--expected-sha256 '' to accept a different 1,184-row build, and say why in "
            "the PR that commits the bundle."
        )
    return digest


def build_commands(args: argparse.Namespace) -> list[list[str]]:
    py = sys.executable
    m, results, probes = args.manifest, Path(args.results), Path(args.probes)
    fused = str(probes / "fused" / "cross_attn_fused.pt")
    preds = str(results / "missing_modality.json")
    dims = ["--echo-dim", "1024", "--ecg-dim", "768"]
    cmds: list[list[str]] = []
    if not args.skip_train:
        cmds.append(
            [py, "scripts/train_probes.py", "--manifest", m, "--probe", "all"]
            + ["--out-dir", str(probes), "--fusion-dim", str(args.fusion_dim)]
            + ["--seed", str(args.seed)]
        )
    cmds.append(
        [py, "scripts/evaluate_missing_modality.py", "--manifest", m, "--checkpoint", fused]
        + ["--output", preds, "--embed-dim", str(args.fusion_dim), *dims]
        + ["--seed", str(args.seed), "--n-bootstrap", str(args.n_bootstrap)]
    )
    cmds.append(
        [py, "scripts/evaluate_fairness.py", "--manifest", m, "--checkpoint", fused]
        + ["--out", str(results / "fairness"), "--conditions", *FAIRNESS_CONDITIONS]
        + ["--embed-dim", str(args.fusion_dim), *dims]
    )
    for cond in CALIBRATION_CONDITIONS:
        cmds.append(
            [py, "scripts/evaluate_calibration.py", "--predictions", preds]
            + ["--condition", cond, "--out", str(results / "calibration")]
        )
    cmds.append(
        [py, "scripts/diagnose_baseline_gap.py", "--manifest", m, "--probes-dir", str(probes)]
        + ["--fusion-dim", str(args.fusion_dim), "--n-bootstrap", str(args.n_bootstrap)]
        + ["--seed", str(args.seed), "--out", str(results / "baseline_gap.json")]
    )
    cmds.append(
        [py, "scripts/run_failure_analysis.py", "--manifest", m]
        + ["--out", str(results / "failure")]
    )
    cmds.append(
        [py, "scripts/run_failure_analysis.py", "--predictions", preds]
        + ["--out", str(results / "failure_fused")]
    )
    cmds.append(
        [py, "scripts/export_result_bundle.py", "--manifest", m, "--results", str(results)]
        + ["--probes", str(probes), "--out", args.out]
    )
    return cmds


def verify_sums(sums_path: Path) -> list[str]:
    """`shasum -a 256 -c` in Python. Returns one message per failing line."""
    failures = []
    for line in sums_path.read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split("  ", 1)
        actual = sha256_file(name)
        if actual is None:
            failures.append(f"{name}: missing")
        elif actual != digest:
            failures.append(f"{name}: checksum mismatch")
    return failures


def _hash_values(obj: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key in HASH_KEYS and isinstance(value, str):
                found.add(value)
            else:
                found |= _hash_values(value)
    elif isinstance(obj, list):
        for value in obj:
            found |= _hash_values(value)
    return found


def check_bundle_provenance(out: Path, manifest_sha256: str) -> list[str]:
    """Every bundle JSON computed from a manifest must name this one, and none the legacy."""
    problems = []
    for path in sorted(out.glob("*.json")):
        hashes = _hash_values(json.loads(path.read_text()))
        if LEGACY_MANIFEST_SHA256 in hashes:
            problems.append(f"{path.name}: still names the legacy manifest")
        elif path.name not in NO_MANIFEST_HASH and manifest_sha256 not in hashes:
            problems.append(f"{path.name}: does not name manifest {manifest_sha256[:8]}…")
    return problems


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--manifest", default="data/processed/echo_hubert_manifest.parquet")
    ap.add_argument("--results", default="results")
    ap.add_argument("--probes", default="probes")
    ap.add_argument("--out", default="docs/results")
    ap.add_argument("--expected-rows", type=int, default=CORRECTED_MANIFEST_ROWS)
    ap.add_argument(
        "--expected-sha256",
        default=CORRECTED_MANIFEST_SHA256,
        help="'' skips the exact-hash check (the row-count and legacy checks still run)",
    )
    ap.add_argument("--fusion-dim", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-bootstrap", type=int, default=1000)
    ap.add_argument("--skip-train", action="store_true", help="reuse existing checkpoints")
    ap.add_argument("--dry-run", action="store_true", help="print the commands only")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cmds = build_commands(args)
    if args.dry_run:
        for cmd in cmds:
            print(shlex.join(cmd))
        return 0

    digest = check_manifest(Path(args.manifest), args.expected_rows, args.expected_sha256 or None)
    print(f"manifest ok: {args.manifest} ({args.expected_rows} rows, {digest[:8]}…)")
    for cmd in cmds:
        print(f"\n$ {shlex.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)

    out = Path(args.out)
    problems = verify_sums(out / "SHA256SUMS") + check_bundle_provenance(out, digest)
    if problems:
        print("\nbundle check FAILED:\n  " + "\n  ".join(problems))
        return 1
    print(f"\nbundle check passed: SHA256SUMS verifies and every JSON names {digest[:8]}…")
    return 0


if __name__ == "__main__":
    sys.exit(main())
