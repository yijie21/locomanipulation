"""The LocoMan takeover-root rule (tail guard, lost-from-start) and the risk predictor's shapes."""

import numpy as np
import pytest
import torch

from locomani.locoman import risk


def episode(n=41, step=10, risk_value=0.1, alert_at=None, risks=None):
    ticks = [i * step for i in range(n)]
    values = risks if risks is not None else [risk_value] * n
    return [dict(tick=t, risk=r, phys_alert=alert_at is not None and t >= alert_at) for t, r in zip(ticks, values)]


def root_tick(records, **kwargs):
    index, info = risk.select_takeover_root(records, **kwargs)
    assert info["t0_tick"] == records[index]["tick"]
    return info


def test_defaults_match_the_spec():
    import inspect

    params = inspect.signature(risk.select_takeover_root).parameters
    defaults = {k: params[k].default for k in ("risk_hi", "risk_lo", "risk_jump", "rewind_ticks", "min_tick")}
    assert defaults == dict(risk_hi=0.65, risk_lo=0.35, risk_jump=0.15, rewind_ticks=80, min_tick=20)


def test_terminal_failure_without_alert_rewinds_from_the_end():
    info = root_tick(episode())  # ticks 0..400, all low risk, no alert
    assert info["alert_source"] == "terminal"
    assert info["root_rule"] == "tail_guard"
    assert info["t0_tick"] == 400 - 80


def test_physical_alert_on_the_last_record_rewinds_from_the_end():
    info = root_tick(episode(alert_at=400))
    assert info["alert_source"] == "physical"
    assert info["t0_tick"] == 320


def test_risk_crossing_on_the_last_record_rewinds_from_the_end():
    risks = [0.1] * 40 + [0.9]
    info = root_tick(episode(risks=risks))
    assert info["alert_source"] == "risk"
    assert info["t_alert"] == 400
    assert info["t0_tick"] == 320


def test_end_tick_beyond_the_records_counts_as_the_episode_end():
    info = root_tick(episode(n=21), end_tick=220)  # last record at 200, episode ends at 220
    assert info["root_rule"] == "tail_guard"
    assert info["t0_tick"] == 140


def test_short_episode_clamps_the_root_to_min_tick():
    info = root_tick(episode(n=6))  # ticks 0..50
    assert info["root_rule"] == "tail_guard"
    assert info["t0_tick"] == 20


def test_all_fail_predictor_takes_over_from_the_start():
    info = root_tick(episode(risk_value=0.9))
    assert info["alert_source"] == "terminal"
    assert info["root_rule"] == "lost_from_start"
    assert info["t0_tick"] == 20


def test_all_fail_predictor_with_a_physical_alert_still_roots_early():
    info = root_tick(episode(risk_value=0.95, alert_at=250), end_tick=400)
    assert info["alert_source"] == "physical"
    assert info["root_rule"] == "lost_from_start"
    assert info["t0_tick"] == 20


def test_mid_episode_alert_keeps_the_legacy_low_risk_root():
    info = root_tick(episode(alert_at=200), end_tick=2400)
    assert info["root_rule"] == "low_risk"
    assert info["t0_tick"] == 190


def test_mid_risk_physical_alert_rewinds():
    info = root_tick(episode(n=101, risk_value=0.5, alert_at=300), end_tick=1000)
    assert info["root_rule"] == "rewind"
    assert info["t0_tick"] == 220


def test_risk_jump_over_the_running_minimum_is_an_alert():
    risks = [0.2] * 15 + [0.4] * 26
    info = root_tick(episode(risks=risks), end_tick=2400)
    assert info["alert_source"] == "risk"
    assert info["t_alert"] == 150
    assert info["root_rule"] == "low_risk"
    assert info["t0_tick"] == 140


def test_the_root_never_falls_in_the_tail():
    rng = np.random.default_rng(0)
    for _ in range(300):
        n = int(rng.integers(2, 60))
        records = episode(n=n, risks=rng.uniform(0, 1, n).tolist())
        if rng.random() < 0.5:
            records[-1]["phys_alert"] = True
        index, info = risk.select_takeover_root(records)
        end = records[-1]["tick"]
        clean = [r["tick"] for r in records if not r["phys_alert"]]
        first_eligible = ([t for t in clean if t >= 20] or clean)[0]
        assert end - info["t0_tick"] >= 40 or info["t0_tick"] == first_eligible
        assert not records[index]["phys_alert"]


def test_invalid_inputs():
    with pytest.raises(ValueError, match="No records"):
        risk.select_takeover_root([])
    with pytest.raises(ValueError, match="min_tail"):
        risk.select_takeover_root(episode(), min_tail=100)
    with pytest.raises(ValueError, match="No clean"):
        risk.select_takeover_root(episode(alert_at=0))


def test_predictor_and_monitor(tmp_path):
    torch.manual_seed(0)
    model = risk.FailureRiskPredictor().eval()
    batch = 3
    out = model(
        torch.randn(batch, risk.NUM_VIS_TOKENS, risk.VIS_DIM).half(),
        torch.randn(batch, risk.PROP_HIST, risk.PROP_DIM),
        torch.randn(batch, risk.ACT_FEAT_DIM),
        torch.tensor([0, 1, 9]),
        torch.tensor([3, 3, 3]),
        torch.rand(batch),
    )
    assert out.shape == (batch,)
    path = tmp_path / "risk_best.pt"
    torch.save(model.state_dict(), path)
    loaded = risk.load_predictor(path)
    chunk = np.zeros((risk.CHUNK_LEN, risk.ACTION_DIM), np.float32)
    assert risk.summarize_action_chunk(chunk).shape == (risk.ACT_FEAT_DIM,)
    tokens = risk.pool_visual_tokens(torch.randn(1, 50, risk.VIS_DIM), torch.ones(1, 50, dtype=torch.bool))
    assert tokens.shape == (risk.NUM_VIS_TOKENS, risk.VIS_DIM) and tokens.dtype == torch.float16
    args = (tokens, np.zeros((risk.PROP_HIST, risk.PROP_DIM), np.float32), chunk, 1, 3, 0.5)
    assert risk.FailureMonitor(None, physical=object()).predict_risk(*args) == 0.0
    score = risk.FailureMonitor(None, predictor=loaded, physical=object()).predict_risk(*args)
    assert 0.0 < score < 1.0
