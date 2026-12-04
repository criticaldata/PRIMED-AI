#!/usr/bin/env python3
"""Train the LVEF probes from the joined EchoJEPA + HuBERT manifest (M10).

Only the ECG-only probe had a CLI before this; the other three were library-only.
All four now read the single manifest written by ``build_echo_hubert_manifest.py``
instead of the older cohort + separate-embedding-table layout.

Encoder dims are read off the manifest rather than passed in — mismatched ``--embed-dim``
against a checkpoint is the failure mode called out in the README. The fused probe's
internal width is separate and stays a flag (``--fusion-dim``), since it is a capacity
choice rather than a property of the data.

Modality-dropout training (M13, #103) is the ``fused_dropout`` probe: the fused probe is
trained once per dropout rate in ``--dropout-grid``, and the rate with the lowest mean
validation MAE over full, echo-dropped and ECG-dropped input is kept, with every rate's
per-condition validation metrics recorded in ``fused_dropout/sweep.json``. Each rate's
checkpoint stays under ``fused_dropout/sweep/p<rate>/`` on purpose: the fold comparison
reads every rate, not only the selected one. The checkpoint at ``fused_dropout/`` is a copy
of the selected rate's. It writes to its own directory so the complete-input ``fused``
checkpoint stays as the comparison row. ``all`` still means the four M10 probes.

Example:
  python scripts/train_probes.py --manifest data/processed/echo_hubert_manifest.parquet
  python scripts/train_probes.py --probe fused --epochs 80
  python scripts/train_probes.py --probe fused_dropout --null-tokens
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from primed_ai.probes import manifest as manifest_io
from primed_ai.probes import run_concat_mlp, run_cross_attn, run_ecg_only, run_echo_only
from primed_ai.probes.common import sha256_file
from primed_ai.utils.run_manifest import save_run_metadata

PROBES = ("ecg", "echo", "concat", "fused")
DROPOUT_PROBE = "fused_dropout"
# Every rate stays below 0.5, so complete pairs remain in training (1 - 2p of samples).
DEFAULT_DROPOUT_GRID = (0.1, 0.2, 0.3)
SWEEP_SELECTION_RULE = (
    "lowest mean val MAE over full, echo_dropped and ecg_dropped; ties to the smaller rate"
)
CONDITIONS = ("full", "echo_dropped", "ecg_dropped")

CHECKPOINT_FILES = {
    "ecg": "ecg_only.joblib",
    "echo": "echo_only.pt",
    "concat": "concat_mlp.pt",
    "fused": "cross_attn_fused.pt",
    DROPOUT_PROBE: "cross_attn_fused.pt",
}


def _parse_grid(text: str) -> tuple[float, ...]:
    try:
        grid = tuple(sorted({float(x) for x in text.split(",") if x.strip()}))
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"bad --dropout-grid {text!r}: {e}") from e
    if not grid or any(not 0.0 < p < 0.5 for p in grid):
        raise argparse.ArgumentTypeError(
            f"--dropout-grid values must lie in (0, 0.5), got {text!r} — a sample never "
            "loses both branches, so at 0.5 no training sample would keep both"
        )
    return grid


def _val_row(p: float, res: dict, checkpoint: Path) -> dict:
    row = {"modality_dropout": p, "checkpoint_sha256": sha256_file(checkpoint)}
    for condition in CONDITIONS:
        metrics = res["val"][condition]
        row[f"val_{condition}_mae"] = metrics["mae"]
        row[f"val_{condition}_ef40_auroc"] = metrics["ef40_auroc"]
    row["val_combined_mae"] = sum(row[f"val_{c}_mae"] for c in CONDITIONS) / len(CONDITIONS)
    return row


def sweep_modality_dropout(
    manifest_path: str,
    out_dir: Path,
    *,
    grid: tuple[float, ...],
    null_tokens: bool,
    fusion_dim: int,
    echo_dim: int,
    ecg_dim: int,
    epochs: int,
    seed: int,
) -> dict:
    """Train one fused probe per dropout rate and keep the best on combined val MAE.

    Both the epoch within each run and the rate across runs are selected on the mean
    validation MAE over full, echo-dropped and ECG-dropped input, since the model is
    trained for all three. Per-condition metrics are recorded per rate so the cost to
    complete inputs and the gain under a missing branch can be read side by side. Ties go
    to the smaller rate.

    Every rate's checkpoint is kept under ``sweep/p<rate>/`` on purpose, so the per-rate
    comparison across folds can be reported; the copy at ``out_dir`` is the selected one.
    """
    rows = []
    results = {}
    for p in grid:
        run_dir = out_dir / "sweep" / f"p{p:g}"
        res = run_cross_attn(
            manifest_path,
            out_dir=str(run_dir),
            embed_dim=fusion_dim,
            echo_dim=echo_dim,
            ecg_dim=ecg_dim,
            epochs=epochs,
            seed=seed,
            modality_dropout=p,
            null_tokens=null_tokens,
        )
        results[p] = res
        rows.append(_val_row(p, res, run_dir / CHECKPOINT_FILES["fused"]))

    best = min(rows, key=lambda r: (r["val_combined_mae"], r["modality_dropout"]))
    selected = best["modality_dropout"]
    selected_dir = out_dir / "sweep" / f"p{selected:g}"
    for name in (CHECKPOINT_FILES["fused"], "results.json"):
        shutil.copy2(selected_dir / name, out_dir / name)

    sweep = {
        "task": "M13_modality_dropout_sweep",
        "issue": 103,
        "selection_rule": SWEEP_SELECTION_RULE,
        "null_tokens": null_tokens,
        "grid": list(grid),
        "seed": seed,
        "epochs": epochs,
        "selected_modality_dropout": selected,
        "rows": rows,
    }
    (out_dir / "sweep.json").write_text(json.dumps(sweep, indent=2))
    return {
        **results[selected],
        "sweep": sweep,
    }


def _metadata_task(selected: tuple[str, ...], modality_dropout: float) -> str:
    """Name the run in ``run_metadata.json``: M13 when dropout training ran, else M10."""
    if DROPOUT_PROBE in selected:
        return "M13_modality_dropout_sweep"
    if "fused" in selected and modality_dropout > 0:
        return "M13_modality_dropout_training"
    return "M10_probe_training"


def _train(
    name: str,
    manifest_path: str,
    out_root: Path,
    *,
    epochs: int,
    seed: int,
    fusion_dim: int,
    modality_dropout: float = 0.0,
    null_tokens: bool = False,
    dropout_grid: tuple[float, ...] = DEFAULT_DROPOUT_GRID,
) -> dict:
    out = str(out_root / name)
    if name == "ecg":
        return run_ecg_only(manifest_path, out_dir=out, seed=seed)

    echo_dim, ecg_dim = manifest_io.dims(manifest_io.load(manifest_path))
    if name == "echo":
        return run_echo_only(
            manifest_path, out_dir=out, embed_dim=echo_dim, epochs=epochs, seed=seed
        )
    if name == "concat":
        return run_concat_mlp(
            manifest_path,
            out_dir=out,
            echo_dim=echo_dim,
            ecg_dim=ecg_dim,
            epochs=epochs,
            seed=seed,
        )
    if name == DROPOUT_PROBE:
        return sweep_modality_dropout(
            manifest_path,
            out_root / name,
            grid=dropout_grid,
            null_tokens=null_tokens,
            fusion_dim=fusion_dim,
            echo_dim=echo_dim,
            ecg_dim=ecg_dim,
            epochs=epochs,
            seed=seed,
        )
    return run_cross_attn(
        manifest_path,
        out_dir=out,
        embed_dim=fusion_dim,
        echo_dim=echo_dim,
        ecg_dim=ecg_dim,
        epochs=epochs,
        seed=seed,
        modality_dropout=modality_dropout,
        null_tokens=null_tokens,
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--manifest", default="data/processed/echo_hubert_manifest.parquet")
    ap.add_argument("--probe", choices=(*PROBES, DROPOUT_PROBE, "all"), default="all")
    ap.add_argument("--out-dir", default="probes")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument(
        "--fusion-dim",
        type=int,
        default=256,
        help="Width the fused probe projects both modalities to. Defaults to the 256 the "
        "existing checkpoint used; passing the echo dim instead is an 8.7x parameter jump "
        "for no measured gain.",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--modality-dropout",
        type=float,
        default=0.0,
        help="M13: per-sample probability of dropping each branch while training the "
        "`fused` probe, never both, below 0.5 so complete pairs remain. 0 keeps M09 "
        "training unchanged; above 0 the checkpoint is selected on mean val MAE over "
        "full and both masked conditions.",
    )
    ap.add_argument(
        "--null-tokens",
        action="store_true",
        help="M13: replace a dropped branch with a learned per-branch token instead of "
        "zeros, in training and in the masked evaluation conditions. Applies to "
        "`fused_dropout`, and to `fused` only with --modality-dropout > 0.",
    )
    ap.add_argument(
        "--dropout-grid",
        type=_parse_grid,
        default=DEFAULT_DROPOUT_GRID,
        help="M13: comma-separated dropout rates swept by `fused_dropout` "
        f"(default {','.join(f'{p:g}' for p in DEFAULT_DROPOUT_GRID)}).",
    )
    args = ap.parse_args()
    if not 0.0 <= args.modality_dropout < 0.5:
        ap.error(f"--modality-dropout must be in [0, 0.5), got {args.modality_dropout}")
    trains_fused = args.probe in ("fused", "all")
    if args.null_tokens and trains_fused and args.modality_dropout == 0:
        ap.error(
            "--null-tokens needs --modality-dropout > 0 for the `fused` probe: with no "
            "branch dropped in training the tokens get no gradient"
        )

    if not Path(args.manifest).exists():
        raise SystemExit(
            f"manifest not found: {args.manifest}\n"
            "Build it first with `make reproduce-echo-hubert-local` (needs the embedding "
            "parquets and the paired cohort — see docs/echo_hubert_loader.md)."
        )

    out_root = Path(args.out_dir)
    selected = PROBES if args.probe == "all" else (args.probe,)
    summary = {}
    for name in selected:
        res = _train(
            name,
            args.manifest,
            out_root,
            epochs=args.epochs,
            seed=args.seed,
            fusion_dim=args.fusion_dim,
            modality_dropout=args.modality_dropout,
            null_tokens=args.null_tokens,
            dropout_grid=args.dropout_grid,
        )
        summary[name] = res
        # ecg_only nests its metrics under "splits"; the torch probes put them at top level.
        metrics = res.get("splits", res)
        print(f"{name:7s} val={metrics.get('val', {})} test={metrics.get('test', {})}")

    (out_root / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    echo_dim, ecg_dim = manifest_io.dims(manifest_io.load(args.manifest))
    metadata = {
        "task": _metadata_task(selected, args.modality_dropout),
        "manifest": str(Path(args.manifest).resolve()),
        "manifest_sha256": sha256_file(args.manifest),
        "checkpoint_sha256": {
            name: sha256_file(out_root / name / CHECKPOINT_FILES[name]) for name in selected
        },
        "probes": list(selected),
        "seed": args.seed,
        "epochs": args.epochs,
        "fusion_dim": args.fusion_dim,
        "echo_dim": echo_dim,
        "ecg_dim": ecg_dim,
        # a clip-level manifest carries (n_clips, dim) per study; pooled carries (dim,)
        "echo_tokens_are_clip_level": manifest_io.is_clip_level(args.manifest),
        "n_dropped_nonfinite": {k: v.get("n_dropped_nonfinite") for k, v in summary.items()},
    }
    # M13 keys appear only when M13 training ran, so an M10 run's metadata is unchanged.
    if "fused" in selected and (args.modality_dropout > 0 or args.null_tokens):
        metadata["fused_modality_dropout"] = args.modality_dropout
        metadata["fused_null_tokens"] = args.null_tokens
        metadata["fused_checkpoint_selection"] = summary["fused"]["checkpoint_selection"]
    if DROPOUT_PROBE in selected:
        sweep = summary[DROPOUT_PROBE]["sweep"]
        metadata["fused_dropout"] = {
            "null_tokens": args.null_tokens,
            "grid": sweep["grid"],
            "selected_modality_dropout": sweep["selected_modality_dropout"],
            "selection_rule": sweep["selection_rule"],
            "selected_val_combined_mae": next(
                r["val_combined_mae"]
                for r in sweep["rows"]
                if r["modality_dropout"] == sweep["selected_modality_dropout"]
            ),
        }
    save_run_metadata(out_root, metadata)
    print(f"\nwrote {out_root / 'summary.json'} and {out_root / 'run_metadata.json'}")


if __name__ == "__main__":
    main()
