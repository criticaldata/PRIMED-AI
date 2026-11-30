#!/usr/bin/env python3
"""Build the E12 pooled-vs-clip-level artifact (docs/results/pooling_ablation.json).

#88 published the file from two ``train_probes.py`` runs and an attention readout that
was never committed. This script regenerates it from those two run directories:

  python scripts/train_probes.py --manifest data/processed/echo_hubert_manifest.parquet \\
      --out-dir probes/pooled
  python scripts/train_probes.py --manifest data/processed/echo_hubert_manifest_clip16.parquet \\
      --out-dir probes/clip16
  python scripts/export_pooling_ablation.py \\
      --pooled-run probes/pooled --clip-run probes/clip16 \\
      --echo-study-embeddings data/interim/echo_study_embeddings_clip16.parquet \\
      --check docs/results/pooling_ablation.json

It reads each run's ``summary.json`` and ``run_metadata.json``, re-hashes the manifest and
fused checkpoint each metadata file names and refuses if a hash differs, and checks that the
two manifests hold the same cohort, labels, splits and ECG vectors. It then reloads each fused
checkpoint and measures ECG-to-echo attention on the validation split.

``--check`` compares the result with the committed file, exits 1 and lists every differing
field. Two definitions were not recorded when #88 published the file, so a ``--check``
mismatch on these fields means the definition here differs, not that the run does:

- ``source_n_echo_clips.p95`` uses numpy's default linear percentile;
- ``mean_weight_std`` is the population standard deviation (ddof=0).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from export_cohort_sensitivity import diff_json

from primed_ai.probes.cross_attn import (
    CrossAttnFusedProbe,
    fused_probe_loader,
    prepare_fused_probe_data,
)

COHORT_COLUMNS = ["subject_id", "echo_study_id", "ecg_study_id", "lvef", "split"]
POOLED_NOTE = (
    "The pooled vector is tiled to eight identical echo tokens for the fused loader, so an "
    "eight-token shape does not imply token diversity."
)
ATTENTION_METHOD = (
    "mean attention over heads; range and standard deviation calculated across non-padded "
    "echo keys for the single ECG query"
)


def _number(value: float) -> int | float:
    value = float(value)
    return int(value) if value.is_integer() else round(value, 4)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def same_cohort(pooled: pd.DataFrame, clip: pd.DataFrame) -> bool:
    """Same rows, labels, splits and ECG vectors: the controls the ablation depends on."""
    if len(pooled) != len(clip):
        return False
    key = ["subject_id", "echo_study_id"]
    a = pooled.sort_values(key).reset_index(drop=True)
    b = clip.sort_values(key).reset_index(drop=True)
    if not a[COHORT_COLUMNS].equals(b[COHORT_COLUMNS]):
        return False
    return all(
        np.array_equal(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        for x, y in zip(a["ecg_embedding"], b["ecg_embedding"])
    )


def clip_count_stats(n_echo_clips: pd.Series, max_clips: int) -> dict[str, int | float]:
    counts = n_echo_clips.to_numpy()
    return {
        "min": _number(counts.min()),
        "median": _number(np.median(counts)),
        "p95": _number(np.percentile(counts, 95)),
        "max": _number(counts.max()),
        f"studies_with_at_least_{max_clips}_clips": int((counts >= max_clips).sum()),
        f"studies_with_fewer_than_{max_clips}_clips": int((counts < max_clips).sum()),
    }


@torch.no_grad()
def attention_stats(model: CrossAttnFusedProbe, loader, *, clip_level: bool) -> dict[str, Any]:
    """ECG-to-echo attention over the validation loader, per example then summarised.

    ``nn.MultiheadAttention`` returns head-averaged weights by default. ECG tokens are a tiled
    pooled vector, so every ECG query row is identical and the first one stands for them all.
    """
    captured: list[torch.Tensor] = []
    handle = model.fusion.ecg_to_echo.register_forward_hook(
        lambda _m, _inp, out: captured.append(out[1].detach().cpu())
    )
    model.eval()
    ranges, stds, valid_counts = [], [], []
    try:
        for batch in loader:
            captured.clear()
            model(batch["echo"], batch["ecg"], echo_mask=batch["echo_mask"])
            weights = captured[0][:, 0, :]  # (batch, echo keys) for the first ECG query
            for row, pad in zip(weights.numpy(), batch["echo_mask"].numpy()):
                valid = row[~pad]
                valid_counts.append(len(valid))
                ranges.append(float(valid.max() - valid.min()))
                stds.append(float(valid.std()))
    finally:
        handle.remove()

    counts = np.asarray(valid_counts)
    stats: dict[str, Any] = {"examples": int(len(counts))}
    if clip_level:
        stats["examples_with_more_than_one_echo_token"] = int((counts > 1).sum())
    else:
        stats = {"implementation_note": POOLED_NOTE, **stats}
    stats["valid_echo_tokens"] = {
        "min": _number(counts.min()),
        "median": _number(np.median(counts)),
        "max": _number(counts.max()),
    }
    stats["mean_weight_range"] = round(float(np.mean(ranges)), 6)
    stats["max_weight_range"] = round(float(np.max(ranges)), 6)
    stats["mean_weight_std"] = round(float(np.mean(stds)), 6)
    return stats


def fused_validation_attention(run_dir: Path, meta: dict[str, Any]) -> dict[str, Any]:
    parts, _ = prepare_fused_probe_data(meta["manifest"])
    model = CrossAttnFusedProbe(
        meta["fusion_dim"], echo_dim=meta["echo_dim"], ecg_dim=meta["ecg_dim"]
    )
    state = torch.load(run_dir / "fused" / "cross_attn_fused.pt", map_location="cpu")
    model.load_state_dict(state)
    loader = fused_probe_loader(parts["val"], embed_dim=meta["echo_dim"], batch_size=64)
    return attention_stats(model, loader, clip_level=bool(meta["echo_tokens_are_clip_level"]))


def validation_metrics(summary: dict[str, Any]) -> dict[str, Any]:
    echo = summary["echo"]["val"]["attentive"]
    fused = summary["fused"]["val"]["full"]
    return {
        "ecg_ridge_mae": summary["ecg"]["splits"]["val"]["ridge_mae"],
        "echo_attentive": {"mae": echo["mae"], "ef40_auroc": echo["ef40_auroc"]},
        "concat": {k: summary["concat"]["val"][k] for k in ("mae", "ef40_auroc")},
        "fused_full": {"mae": fused["mae"], "ef40_auroc": fused["ef40_auroc"]},
    }


def assemble(
    *,
    pooled_summary: dict[str, Any],
    pooled_meta: dict[str, Any],
    clip_summary: dict[str, Any],
    clip_meta: dict[str, Any],
    cohort: pd.DataFrame,
    same_cohort_and_ecg: bool,
    clip_stats: dict[str, Any],
    source_echo_studies: int,
    max_clips: int,
    attention: dict[str, dict[str, Any]],
    manifest_labels: dict[str, str],
) -> dict[str, Any]:
    clip = f"clip{max_clips}"
    for field in ("git_sha", "seed", "epochs", "fusion_dim"):
        if pooled_meta[field] != clip_meta[field]:
            raise ValueError(
                f"runs differ on {field}: {pooled_meta[field]!r} vs {clip_meta[field]!r}"
            )
    if pooled_meta["echo_tokens_are_clip_level"] or not clip_meta["echo_tokens_are_clip_level"]:
        raise ValueError("--pooled-run must be pooled and --clip-run must be clip-level")
    if not same_cohort_and_ecg:
        raise ValueError("the two manifests differ in cohort, labels, splits or ECG vectors")

    metrics = {"pooled": validation_metrics(pooled_summary), clip: validation_metrics(clip_summary)}
    pooled_mae = metrics["pooled"]["fused_full"]["mae"]
    clip_mae = metrics[clip]["fused_full"]["mae"]
    canonical = clip if clip_mae < pooled_mae else "pooled"
    attention_restored = attention[clip]["mean_weight_range"] > 0
    if canonical == "pooled":
        rationale = (
            (
                "Clip-level tokens restored non-degenerate ECG-to-echo attention, but did not "
                if attention_restored
                else "Clip-level tokens neither restored ECG-to-echo attention nor "
            )
            + "improve the pre-specified fused validation MAE. The canonical missing-modality "
            "rerun was therefore not triggered."
        )
    else:
        rationale = (
            "Clip-level tokens improved the pre-specified fused validation MAE, so the "
            "canonical missing-modality rerun is triggered on the clip-level manifest."
        )

    def metric_pair(*path: str) -> dict[str, Any]:
        out = {}
        for regime in ("pooled", clip):
            value: Any = metrics[regime]
            for key in path:
                value = value[key]
            out[regime] = value
        return out

    split_counts = cohort["split"].value_counts()
    return {
        "task_id": "E12",
        "title": "Pooled vs clip-level EchoJEPA tokens",
        "status": "measured",
        "decision": {
            "canonical_regime": canonical,
            "selection_split": "validation",
            "selection_metric": "fused.full.mae",
            "pooled_mae": pooled_mae,
            f"{clip}_mae": clip_mae,
            f"{clip}_minus_pooled_mae": round(clip_mae - pooled_mae, 4),
            "rationale": rationale,
        },
        "experimental_control": {
            "repo_git_sha": pooled_meta["git_sha"],
            "seed": pooled_meta["seed"],
            "epochs": pooled_meta["epochs"],
            "fusion_dim": pooled_meta["fusion_dim"],
            "same_cohort_labels_splits_and_ecg_embeddings": True,
            "cohort_rows": int(len(cohort)),
            "splits": {s: int(split_counts.get(s, 0)) for s in ("train", "val", "test")},
            "fused_rows_after_nonfinite_filter": pooled_summary["fused"]["n"],
        },
        "clip_construction": {
            "max_clips": max_clips,
            "sampling": "even-stride subsample from each study",
            "source_echo_studies": int(source_echo_studies),
            "source_n_echo_clips": clip_stats,
        },
        "provenance": {
            regime: {
                "manifest": manifest_labels[regime],
                "manifest_sha256": meta["manifest_sha256"],
                "echo_tokens_are_clip_level": bool(meta["echo_tokens_are_clip_level"]),
                "fused_checkpoint_sha256": meta["checkpoint_sha256"]["fused"],
            }
            for regime, meta in (("pooled", pooled_meta), (clip, clip_meta))
        },
        "validation_metrics": {
            "ecg_ridge_mae": metric_pair("ecg_ridge_mae"),
            "echo_attentive": metric_pair("echo_attentive"),
            "concat": metric_pair("concat"),
            "fused_full": metric_pair("fused_full"),
        },
        "ecg_to_echo_attention_on_validation": {"method": ATTENTION_METHOD, **attention},
    }


def _load_run(run_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    summary = json.loads((run_dir / "summary.json").read_text())
    meta = json.loads((run_dir / "run_metadata.json").read_text())
    missing = {"ecg", "echo", "concat", "fused"} - set(summary)
    if missing:
        raise SystemExit(f"{run_dir}: summary.json lacks probes {sorted(missing)}")
    manifest_hash = sha256(Path(meta["manifest"]))
    if manifest_hash != meta["manifest_sha256"]:
        raise SystemExit(f"{run_dir}: manifest {meta['manifest']} no longer matches its hash")
    fused_hash = sha256(run_dir / "fused" / "cross_attn_fused.pt")
    if fused_hash != meta["checkpoint_sha256"]["fused"]:
        raise SystemExit(f"{run_dir}: fused checkpoint no longer matches its hash")
    return summary, meta


def _display_path(path: str) -> str:
    try:
        return str(Path(path).resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return path


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--pooled-run", type=Path, required=True)
    ap.add_argument("--clip-run", type=Path, required=True)
    ap.add_argument(
        "--echo-study-embeddings",
        type=Path,
        required=True,
        help="Per-study clip-level echo parquet the clip manifest was joined from.",
    )
    ap.add_argument("--max-clips", type=int, default=16)
    ap.add_argument("--output", type=Path, default=Path("logs/pooling_ablation.json"))
    ap.add_argument("--check", type=Path, help="Committed JSON to compare against.")
    args = ap.parse_args()

    pooled_summary, pooled_meta = _load_run(args.pooled_run)
    clip_summary, clip_meta = _load_run(args.clip_run)
    pooled_manifest = pd.read_parquet(pooled_meta["manifest"])
    clip_manifest = pd.read_parquet(clip_meta["manifest"])
    retained = clip_manifest.get("n_echo_clips_retained")
    if retained is None or int(retained.max()) != args.max_clips:
        raise SystemExit(f"clip manifest does not retain up to --max-clips {args.max_clips}")

    clip = f"clip{args.max_clips}"
    result = assemble(
        pooled_summary=pooled_summary,
        pooled_meta=pooled_meta,
        clip_summary=clip_summary,
        clip_meta=clip_meta,
        cohort=pooled_manifest,
        same_cohort_and_ecg=same_cohort(pooled_manifest, clip_manifest),
        clip_stats=clip_count_stats(clip_manifest["n_echo_clips"], args.max_clips),
        source_echo_studies=pq.ParquetFile(args.echo_study_embeddings).metadata.num_rows,
        max_clips=args.max_clips,
        attention={
            "pooled": fused_validation_attention(args.pooled_run, pooled_meta),
            clip: fused_validation_attention(args.clip_run, clip_meta),
        },
        manifest_labels={
            "pooled": _display_path(pooled_meta["manifest"]),
            clip: _display_path(clip_meta["manifest"]),
        },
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
