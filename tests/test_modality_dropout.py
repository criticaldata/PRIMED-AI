"""M13 (#103): modality-dropout training and learned null tokens for the fused probe.

Fixture data is synthetic and only exercises the wiring. Nothing here says whether
dropout training helps; that comes from the real five-fold run.
"""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from primed_ai.probes.common import sha256_file
from primed_ai.probes.cross_attn import (
    CrossAttnFusedProbe,
    _train_epoch,
    fused_probe_loader,
    prepare_fused_probe_data,
    run,
    sample_branch_drops,
)

ECHO_DIM, ECG_DIM, FUSION_DIM = 8, 6, 8


def _manifest(path, n=60):
    rng = np.random.default_rng(0)
    echo = rng.standard_normal((n, ECHO_DIM)).astype(np.float32)
    ecg = rng.standard_normal((n, ECG_DIM)).astype(np.float32)
    lvef = 45.0 + 8.0 * echo[:, 0] + 3.0 * ecg[:, 0]
    pd.DataFrame(
        {
            "subject_id": np.arange(n),
            "echo_study_id": np.arange(n) + 1000,
            "ecg_study_id": np.arange(n) + 2000,
            "lvef": lvef,
            "ef_le_40": lvef <= 40.0,
            "split": np.array(["train", "val", "test"])[np.arange(n) % 3],
            "echo_embedding": list(echo),
            "ecg_embedding": list(ecg),
        }
    ).to_parquet(path, index=False)
    return path


def _inputs(batch=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    echo = torch.randn(batch, 3, ECHO_DIM, generator=g)
    ecg = torch.randn(batch, 2, ECG_DIM, generator=g)
    return echo, ecg


def _state(path):
    return torch.load(path, map_location="cpu")


# --- branch sampling ---------------------------------------------------------------


@pytest.mark.parametrize("p", [0.0, 0.1, 0.3, 0.49])
def test_dropout_never_drops_both_branches(p):
    g = torch.Generator().manual_seed(0)
    drop_echo, drop_ecg = sample_branch_drops(20_000, p, g)
    assert not (drop_echo & drop_ecg).any()
    # each branch is dropped at rate p (binomial SE at n=20k is < 0.004)
    assert drop_echo.float().mean().item() == pytest.approx(p, abs=0.015)
    assert drop_ecg.float().mean().item() == pytest.approx(p, abs=0.015)


@pytest.mark.parametrize("p", [0.1, 0.3, 0.49])
def test_dropout_below_half_keeps_complete_training_pairs(p):
    drop_echo, drop_ecg = sample_branch_drops(20_000, p, torch.Generator().manual_seed(1))
    complete = ~(drop_echo | drop_ecg)
    assert complete.float().mean().item() == pytest.approx(1 - 2 * p, abs=0.015)


@pytest.mark.parametrize("p", [-0.1, 0.5, 0.51, 1.0])
def test_dropout_rate_outside_range_is_rejected(p, tmp_path):
    with pytest.raises(ValueError, match="0, 0.5"):
        sample_branch_drops(4, p)
    with pytest.raises(ValueError, match="0, 0.5"):
        run(_manifest(tmp_path / "m.parquet"), out_dir=str(tmp_path / "f"), modality_dropout=p)


# --- p = 0 leaves M09 unchanged ---------------------------------------------------


def _train(tmp_path, name, **kw):
    out = tmp_path / name
    res = run(
        tmp_path / "m.parquet",
        out_dir=str(out),
        embed_dim=FUSION_DIM,
        echo_dim=ECHO_DIM,
        ecg_dim=ECG_DIM,
        epochs=3,
        seed=11,
        device="cpu",
        **kw,
    )
    return res, _state(out / "cross_attn_fused.pt")


def test_zero_dropout_reproduces_default_training(tmp_path):
    _manifest(tmp_path / "m.parquet")
    res_default, state_default = _train(tmp_path, "default")
    res_zero, state_zero = _train(tmp_path, "zero", modality_dropout=0.0, null_tokens=False)
    assert state_default.keys() == state_zero.keys()
    for k in state_default:
        assert torch.equal(state_default[k], state_zero[k]), k
    assert res_default["test"] == res_zero["test"]
    assert "echo_null" not in state_default


def test_null_tokens_without_dropout_are_rejected(tmp_path):
    _manifest(tmp_path / "m.parquet")
    with pytest.raises(ValueError, match="null_tokens needs modality_dropout > 0"):
        _train(tmp_path, "tokens_only", null_tokens=True)


def test_selection_defaults_to_full_without_dropout_and_combined_with_it(tmp_path):
    _manifest(tmp_path / "m.parquet")
    res_m09, _ = _train(tmp_path, "m09")
    res_m13, _ = _train(tmp_path, "m13", modality_dropout=0.2, null_tokens=True)
    assert res_m09["checkpoint_selection"] == "full"
    assert res_m13["checkpoint_selection"] == "combined"
    with pytest.raises(ValueError, match="selection must be one of"):
        _train(tmp_path, "bad", selection="masked")


def test_combined_selection_keeps_the_epoch_with_the_lowest_mean_val_mae(tmp_path, monkeypatch):
    import primed_ai.probes.cross_attn as ca

    _manifest(tmp_path / "m.parquet")
    # Per epoch (full, echo_dropped, ecg_dropped) val MAE. Full alone would pick epoch 0;
    # the three-condition mean picks epoch 1.
    scripted = iter([(1.0, 9.0, 9.0), (2.0, 3.0, 3.0), (5.0, 5.0, 5.0)])
    kept = {}

    def fake_eval(model, loader, device, condition):
        if condition == "full":
            fake_eval.row = next(scripted)
            fake_eval.epoch += 1
            kept[fake_eval.epoch] = {k: v.detach().clone() for k, v in model.state_dict().items()}
        idx = ca.MISSING_MODALITY_CONDITIONS.index(condition)
        return {"mae": fake_eval.row[idx]}

    fake_eval.epoch = -1
    monkeypatch.setattr(ca, "_eval_condition", fake_eval)
    monkeypatch.setattr(ca, "evaluate_missing_modality", lambda *a, **k: {})
    _, state = _train(tmp_path, "sel", modality_dropout=0.2, selection="combined")
    for k in state:
        assert torch.equal(state[k], kept[1][k]), k


def test_bool_and_per_sample_zero_masks_agree_without_null_tokens():
    """The per-sample path used in training must zero exactly as the M09 path does."""
    torch.manual_seed(0)
    model = CrossAttnFusedProbe(FUSION_DIM, echo_dim=ECHO_DIM, ecg_dim=ECG_DIM).eval()
    echo, ecg = _inputs()
    everyone = torch.ones(echo.size(0), dtype=torch.bool)
    nobody = torch.zeros_like(everyone)
    with torch.no_grad():
        assert torch.allclose(
            model(echo, ecg, mask_echo=True), model(echo, ecg, mask_echo=everyone, mask_ecg=nobody)
        )
        assert torch.allclose(
            model(echo, ecg, mask_ecg=True), model(echo, ecg, mask_echo=nobody, mask_ecg=everyone)
        )


def test_dropout_draws_from_its_own_generator(tmp_path):
    """Shuffling and nn.Dropout consume the global stream identically with and without
    modality dropout, so a p>0 run differs from p=0 only in the dropped branches."""
    parts, _ = prepare_fused_probe_data(_manifest(tmp_path / "m.parquet"))
    rng_after = []
    for p in (0.0, 0.3):
        torch.manual_seed(3)
        model = CrossAttnFusedProbe(FUSION_DIM, echo_dim=ECHO_DIM, ecg_dim=ECG_DIM)
        loader = fused_probe_loader(parts["train"], embed_dim=ECHO_DIM, batch_size=8, shuffle=True)
        _train_epoch(
            model,
            loader,
            torch.optim.Adam(model.parameters()),
            "cpu",
            modality_dropout=p,
            generator=torch.Generator().manual_seed(3),
        )
        rng_after.append(torch.get_rng_state())
    assert torch.equal(rng_after[0], rng_after[1])


def test_null_tokens_do_not_change_the_other_initial_weights():
    torch.manual_seed(5)
    plain = CrossAttnFusedProbe(FUSION_DIM, echo_dim=ECHO_DIM, ecg_dim=ECG_DIM).state_dict()
    torch.manual_seed(5)
    with_null = CrossAttnFusedProbe(
        FUSION_DIM, echo_dim=ECHO_DIM, ecg_dim=ECG_DIM, null_tokens=True
    ).state_dict()
    assert set(with_null) - set(plain) == {"echo_null", "ecg_null"}
    for k in plain:
        assert torch.equal(plain[k], with_null[k]), k
    assert not with_null["echo_null"].any() and not with_null["ecg_null"].any()


# --- null tokens --------------------------------------------------------------------


def test_masked_branch_is_replaced_by_the_null_token():
    torch.manual_seed(0)
    model = CrossAttnFusedProbe(
        FUSION_DIM, echo_dim=ECHO_DIM, ecg_dim=ECG_DIM, null_tokens=True
    ).eval()
    with torch.no_grad():
        model.echo_null.copy_(torch.linspace(-1, 1, FUSION_DIM))
        model.ecg_null.copy_(torch.linspace(1, -1, FUSION_DIM))
    echo_a, ecg = _inputs(seed=0)
    echo_b, _ = _inputs(seed=1)
    with torch.no_grad():
        # a masked echo branch carries no information about the echo input...
        out_a = model(echo_a, ecg, mask_echo=True)
        assert torch.allclose(out_a, model(echo_b, ecg, mask_echo=True))
        # ...and is exactly the model run on null tokens in place of the projected echo
        proj_ecg = model.ecg_proj(ecg)
        null_echo = model.echo_null.expand(echo_a.size(0), echo_a.size(1), -1)
        assert torch.allclose(out_a, model.head(model.fusion(null_echo, proj_ecg)))
        # and differs from zero masking once the token has moved off zero
        zero_masked = CrossAttnFusedProbe(FUSION_DIM, echo_dim=ECHO_DIM, ecg_dim=ECG_DIM).eval()
        zero_masked.load_state_dict(
            {k: v for k, v in model.state_dict().items() if not k.endswith("_null")}
        )
        assert not torch.allclose(out_a, zero_masked(echo_a, ecg, mask_echo=True))


def test_per_sample_masks_only_touch_the_flagged_rows():
    torch.manual_seed(0)
    model = CrossAttnFusedProbe(
        FUSION_DIM, echo_dim=ECHO_DIM, ecg_dim=ECG_DIM, null_tokens=True
    ).eval()
    echo, ecg = _inputs()
    drop = torch.tensor([True, False, False, True, False])
    with torch.no_grad():
        mixed = model(echo, ecg, mask_echo=drop)
        full = model(echo, ecg)
        masked = model(echo, ecg, mask_echo=True)
    assert torch.allclose(mixed[drop], masked[drop])
    assert torch.allclose(mixed[~drop], full[~drop])


def test_null_tokens_learn_under_dropout_training(tmp_path):
    _manifest(tmp_path / "m.parquet")
    _, state = _train(tmp_path, "m13", modality_dropout=0.3, null_tokens=True)
    assert state["echo_null"].abs().sum() > 0
    assert state["ecg_null"].abs().sum() > 0


# --- checkpoint round trip ----------------------------------------------------------


def test_from_state_dict_reads_the_null_token_flag(tmp_path):
    plain = CrossAttnFusedProbe(FUSION_DIM, echo_dim=ECHO_DIM, ecg_dim=ECG_DIM)
    with_null = CrossAttnFusedProbe(
        FUSION_DIM, echo_dim=ECHO_DIM, ecg_dim=ECG_DIM, null_tokens=True
    )
    for model in (plain, with_null):
        torch.save(model.state_dict(), tmp_path / "c.pt")
        loaded = CrossAttnFusedProbe.from_state_dict(
            _state(tmp_path / "c.pt"), FUSION_DIM, echo_dim=ECHO_DIM, ecg_dim=ECG_DIM
        )
        assert loaded.null_tokens is model.null_tokens
        for k, v in model.state_dict().items():
            assert torch.equal(loaded.state_dict()[k], v)

    half = with_null.state_dict()
    del half["ecg_null"]
    with pytest.raises(ValueError, match="only one of the two null tokens"):
        CrossAttnFusedProbe.from_state_dict(half, FUSION_DIM, echo_dim=ECHO_DIM, ecg_dim=ECG_DIM)


def test_missing_modality_eval_scores_a_dropout_checkpoint_with_its_null_tokens(tmp_path):
    """E01/E07 must reload an M13 checkpoint and reproduce the training-time scores."""
    from primed_ai.evaluation.missing_modality import run as run_missing

    path = _manifest(tmp_path / "m.parquet")
    res, _ = _train(tmp_path, "m13", modality_dropout=0.3, null_tokens=True)
    assert res["modality_dropout"] == 0.3 and res["null_tokens"] is True

    scored = run_missing(
        path,
        checkpoint_path=tmp_path / "m13" / "cross_attn_fused.pt",
        output_path=str(tmp_path / "missing.json"),
        embed_dim=FUSION_DIM,
        echo_dim=ECHO_DIM,
        ecg_dim=ECG_DIM,
        n_bootstrap=5,
        device="cpu",
    )
    assert scored["config"]["null_tokens"] is True
    assert "learned null token" in scored["notes"]
    for condition in ("full", "echo_dropped", "ecg_dropped"):
        assert scored["test"][condition] == res["test"][condition], condition


def test_missing_modality_eval_keeps_zero_masking_for_an_m09_checkpoint(tmp_path):
    from primed_ai.evaluation.missing_modality import run as run_missing

    path = _manifest(tmp_path / "m.parquet")
    res, _ = _train(tmp_path, "m09")
    scored = run_missing(
        path,
        checkpoint_path=tmp_path / "m09" / "cross_attn_fused.pt",
        output_path=str(tmp_path / "missing.json"),
        embed_dim=FUSION_DIM,
        echo_dim=ECHO_DIM,
        ecg_dim=ECG_DIM,
        n_bootstrap=5,
        device="cpu",
    )
    assert scored["config"]["null_tokens"] is False
    assert scored["notes"] == (
        "Dropped conditions mask one branch at inference only; no unimodal retraining."
    )
    assert scored["test"] == res["test"]


def test_fairness_loader_accepts_a_dropout_checkpoint(tmp_path):
    from primed_ai.evaluation.fairness import load_model

    model = CrossAttnFusedProbe(FUSION_DIM, echo_dim=ECHO_DIM, ecg_dim=ECG_DIM, null_tokens=True)
    torch.save(model.state_dict(), tmp_path / "c.pt")
    loaded, _ = load_model(tmp_path / "c.pt", FUSION_DIM, "cpu", ECHO_DIM, ECG_DIM)
    assert loaded.null_tokens is True


# --- CLI sweep ----------------------------------------------------------------------


def _cli(*args):
    return subprocess.run(
        [sys.executable, "scripts/train_probes.py", *args],
        check=True,
        capture_output=True,
        text=True,
    )


def test_cli_sweep_selects_on_combined_val_mae_and_records_masked_metrics(tmp_path):
    path = _manifest(tmp_path / "m.parquet")
    out = tmp_path / "probes"
    _cli(
        "--manifest",
        str(path),
        "--out-dir",
        str(out),
        "--probe",
        "fused_dropout",
        "--null-tokens",
        "--dropout-grid",
        "0.1,0.3",
        "--fusion-dim",
        str(FUSION_DIM),
        "--epochs",
        "2",
    )
    sweep = json.loads((out / "fused_dropout" / "sweep.json").read_text())
    assert sweep["grid"] == [0.1, 0.3] and sweep["null_tokens"] is True
    rows = {r["modality_dropout"]: r for r in sweep["rows"]}
    assert set(rows) == {0.1, 0.3}
    for row in rows.values():
        for condition in ("full", "echo_dropped", "ecg_dropped"):
            assert f"val_{condition}_mae" in row and f"val_{condition}_ef40_auroc" in row
        mean = sum(row[f"val_{c}_mae"] for c in ("full", "echo_dropped", "ecg_dropped")) / 3
        assert row["val_combined_mae"] == pytest.approx(mean)
    best = min(rows.values(), key=lambda r: (r["val_combined_mae"], r["modality_dropout"]))
    assert sweep["selected_modality_dropout"] == best["modality_dropout"]
    assert sweep["selection_rule"].startswith("lowest mean val MAE over full")

    # the selected checkpoint is the one copied up, and it carries its null tokens
    kept = out / "fused_dropout" / "cross_attn_fused.pt"
    assert rows[sweep["selected_modality_dropout"]]["checkpoint_sha256"] == sha256_file(kept)
    assert "echo_null" in _state(kept)

    meta = json.loads((out / "run_metadata.json").read_text())
    assert meta["task"] == sweep["task"] == "M13_modality_dropout_sweep"
    assert meta["probes"] == ["fused_dropout"]
    # every rate's checkpoint is kept, not only the selected copy
    for p in sweep["grid"]:
        assert (out / "fused_dropout" / "sweep" / f"p{p:g}" / "cross_attn_fused.pt").is_file()
    assert meta["fused_dropout"]["selected_modality_dropout"] == sweep["selected_modality_dropout"]
    assert meta["fused_dropout"]["null_tokens"] is True
    assert meta["fused_dropout"]["selected_val_combined_mae"] == pytest.approx(
        best["val_combined_mae"]
    )
    kept_results = json.loads((out / "fused_dropout" / "results.json").read_text())
    assert kept_results["checkpoint_selection"] == "combined"
    assert meta["checkpoint_sha256"]["fused_dropout"] is not None


def test_cli_rejects_a_dropout_rate_of_half_or_more(tmp_path):
    path = _manifest(tmp_path / "m.parquet")
    for flag, value in (
        ("--dropout-grid", "0.2,0.5"),
        ("--dropout-grid", "0.2,0.6"),
        ("--modality-dropout", "0.5"),
        ("--modality-dropout", "0.7"),
    ):
        proc = subprocess.run(
            [sys.executable, "scripts/train_probes.py", "--manifest", str(path), flag, value],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 2
        assert "0.5" in proc.stderr


def test_default_dropout_grid_stays_below_half():
    import train_probes  # scripts/ is on sys.path via conftest

    assert train_probes.DEFAULT_DROPOUT_GRID == (0.1, 0.2, 0.3)


@pytest.mark.parametrize("probe", ["fused", "all"])
def test_cli_rejects_null_tokens_without_dropout(tmp_path, probe):
    path = _manifest(tmp_path / "m.parquet")
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/train_probes.py",
            "--manifest",
            str(path),
            "--probe",
            probe,
            "--null-tokens",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2
    assert "--null-tokens needs --modality-dropout > 0" in proc.stderr


def test_m10_run_metadata_has_no_m13_keys(tmp_path):
    path = _manifest(tmp_path / "m.parquet")
    out = tmp_path / "probes"
    _cli("--manifest", str(path), "--out-dir", str(out), "--probe", "fused", "--epochs", "1")
    meta = json.loads((out / "run_metadata.json").read_text())
    assert meta["task"] == "M10_probe_training"
    assert not any(k.startswith("fused_") for k in meta)


def test_fused_run_with_dropout_is_named_m13_in_metadata(tmp_path):
    path = _manifest(tmp_path / "m.parquet")
    out = tmp_path / "probes"
    _cli(
        "--manifest",
        str(path),
        "--out-dir",
        str(out),
        "--probe",
        "fused",
        "--epochs",
        "1",
        "--modality-dropout",
        "0.2",
    )
    meta = json.loads((out / "run_metadata.json").read_text())
    assert meta["task"] == "M13_modality_dropout_training"
    assert meta["fused_modality_dropout"] == 0.2
