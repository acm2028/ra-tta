import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ratta.config import load_config  # noqa: E402
from ratta.signal.pat import frame_period, match_beats, pat_steps, record_lag  # noqa: E402
from ratta.signal.pulse import ppg_quality, pulse_fiducials  # noqa: E402

CFG = load_config(ROOT / "configs" / "fasttrack.yaml")
FS = 500


def pulse_train(onsets, n, rise=0.15, width=0.5, amp=1.0, base=0.0):
    """Smooth pulses (gamma-like) starting at `onsets` seconds."""
    t = np.arange(n) / FS
    x = np.full(n, float(base))
    for o in onsets:
        a, b = max(0, int(o * FS)), min(n, int((o + 1.5) * FS))
        if b > a:
            u = np.clip(t[a:b] - o, 0, None) / rise
            x[a:b] += amp * (u ** 2) * np.exp(2 * (1 - u))
    return x


def ecg_like(beats, n, rng):
    t = np.arange(n) / FS
    x = rng.normal(0, 0.01, n)
    for b in beats:
        for dt, w, h in ((-0.17, 0.025, .12), (-0.03, .008, -.1), (0, .010, 1.0), (.03, .009, -.2), (.25, .045, .3)):
            c = b + dt
            i, j = max(0, int((c - .25) * FS)), min(n, int((c + .25) * FS))
            if j > i:
                x[i:j] += h * np.exp(-0.5 * ((t[i:j] - c) / w) ** 2)
    return x


def make_case(minutes=60, seed=0, frame=0.0):
    """PAT and arterial lag share a slow physiological change; PLETH adds 0.4 s device delay."""
    rng = np.random.default_rng(seed)
    n = minutes * 60 * FS
    rr = 0.85 + np.convolve(rng.normal(0, .05, int(minutes * 60 / .8)), np.ones(3) / 3, "same")
    beats = np.cumsum(rr)
    beats = beats[beats < minutes * 60 - 2]
    ptt = 0.20 + 0.02 * np.sin(2 * np.pi * beats / 420)
    ecg = ecg_like(beats, n, rng)
    art = pulse_train(beats + ptt, n, rise=.12, amp=50, base=70) + rng.normal(0, .2, n)
    ppg = pulse_train(beats + ptt + 0.40, n) + rng.normal(0, .002, n)
    if frame:                                                    # sample-and-hold frames
        k = int(round(frame * FS))
        ppg = np.repeat(ppg[::k], k)[:n]
    return ecg, ppg, art, beats, ptt


def test_fiducials_and_quality():
    on = np.arange(0.4, 9.5, 0.8)
    x = pulse_train(on, 10 * FS)
    f = pulse_fiducials(x, FS, CFG.pulse)
    assert 9 <= len(f["foot"]) <= len(on)
    j = np.abs(f["upstroke"][:, None] - on[None]).argmin(1)
    lag = f["upstroke"] - on[j]
    assert np.ptp(lag) < 0.004 and np.all(f["foot"] < f["upstroke"]) and np.all(f["upstroke"] < f["peak"])
    assert np.nanstd(f["pw50"]) < 0.01 and ppg_quality(x, FS, f["foot"], CFG.pulse, 5) > 0.99
    noise = np.random.default_rng(0).normal(size=10 * FS)
    fn = pulse_fiducials(noise, FS, CFG.pulse)
    assert not ppg_quality(noise, FS, fn["foot"], CFG.pulse, 5) >= CFG.quality.q1


def test_flat_or_missing_ppg_gives_no_beats():
    assert len(pulse_fiducials(np.zeros(5000), FS, CFG.pulse)["foot"]) == 0
    assert len(pulse_fiducials(np.full(5000, np.nan), FS, CFG.pulse)["foot"]) == 0


def test_lag_beyond_next_r_peak_and_matching():
    rng = np.random.default_rng(1)
    r = np.cumsum(0.55 + rng.normal(0, .03, 400))                # lag 0.65 s is longer than one RR
    lag = record_lag([r], [r + 0.65 + rng.normal(0, .003, 400)])
    assert abs(lag["lag_s"] - 0.65) < 0.011
    f = np.delete(r + 0.65, 10)
    m = match_beats(r, f, lag["lag_s"])
    assert m[10] == -1 and m[9] == 9 and m[11] == 10
    used = m[m >= 0]
    assert len(set(used)) == len(used) and np.all(np.diff(used) > 0)


def test_frame_period():
    _, held, _, _, _ = make_case(2, frame=0.016)
    fr = frame_period(held, FS)
    assert abs(fr["period_s"] - 0.016) < 0.001
    _, smooth, _, _, _ = make_case(2)
    assert np.isnan(frame_period(smooth, FS)["period_s"])


def test_step_flagged_but_drift_is_not():
    rng = np.random.default_rng(2)
    x = 0.6 + rng.normal(0, .001, 200)
    y = x.copy()
    y[100:] += 0.016
    assert list(pat_steps(y, (.008, .024))) == [100]
    assert len(pat_steps(x, (.008, .024))) == 0
    assert len(pat_steps(x + np.linspace(0, .06, 200), (.008, .024))) == 0


@pytest.mark.parametrize("group", ["dev", "test"])
def test_phase2_end_to_end(tmp_path, group):
    for s in ("raw_vitaldb", "targets", "reports", "splits"):
        (tmp_path / s).mkdir()
    ids = [1, 2]
    truth = {}
    for c in ids:
        ecg, ppg, art, beats, ptt = make_case(45, seed=c, frame=0.016)
        if c == 2:
            ppg[20 * 60 * FS:21 * 60 * FS] = np.nan
        np.savez_compressed(tmp_path / "raw_vitaldb" / f"{c}.npz", ecg=ecg.astype("f4"), ppg=ppg.astype("f4"),
                            art=art.astype("f4"), t0_s=0.0)
        n = 45 * 6
        pd.DataFrame({"minute": np.arange(n) // 6, "sbp": 120.0, "dbp": 70.0}).to_parquet(
            tmp_path / "targets" / f"{c}.parquet")
        truth[c] = pd.Series(ptt).groupby((beats // 60).astype(int)).median()
    pd.DataFrame({"caseid": ids, "align_pass": [True, True]}).to_csv(
        tmp_path / "reports" / "targets_summary.csv", index=False)
    doc = {"patients": {"vitaldb:1": group, "vitaldb:2": group}, "raw_vitaldb_cases": {group: ids},
           "case_patient": {"1": "vitaldb:1", "2": "vitaldb:2"}}
    (tmp_path / "splits" / "split_x.json").write_text(json.dumps(doc))
    (tmp_path / "splits" / "split_latest.txt").write_text("split_x.json")
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "06_extract_pat.py"), "--group", group, "--workers", "2"],
                       env={**__import__("os").environ, "RATTA_WORK_DIR": str(tmp_path)}, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    suf = "" if group == "dev" else "_test"
    S = pd.read_csv(tmp_path / "reports" / f"pat_summary{suf}.csv").set_index("caseid")
    assert (S.status == "ok").all() and (S.match_rate_upstroke > .7).all(), S.T.to_string()
    for c in ids:
        M = pd.read_parquet(tmp_path / "minutes" / f"{c}.parquet").set_index("minute")
        p = M.pat_upstroke.dropna()
        assert len(p) > 35
        t = truth[c].reindex(p.index)
        assert np.std((p - p.median()) - (t - t.median())) < 0.003     # within-record PAT follows the truth
        if group == "test":
            assert "sbp" not in M and M.art_foot.isna().all()          # no arterial data for test patients
    if group == "dev":
        assert (S.rho_upstroke > 0.8).all() and "sbp" in M, S.T.to_string()
        assert 20 not in M.index
        t = (tmp_path / "reports" / "pat_report.md").read_text()
        assert "Primary fiducial" in t and "upstroke minus foot" in t


def test_quality_with_a_foot_before_the_window():
    """Stopped the first start of final test A on 24 December 2026, before any result."""
    from ratta.signal.pulse import ppg_quality, pulse_fiducials
    x = pulse_train(np.arange(.3, 11, .8), 5000, rise=.15) + .01 * np.random.default_rng(0).normal(size=5000)
    feet = pulse_fiducials(x, 500, CFG.pulse)["foot"]
    q = ppg_quality(x, 500, feet, CFG.pulse, 5)
    cut = np.r_[feet[0] - .8, feet]                                       # one more pulse that starts before the window
    assert cut[0] < 0 and ppg_quality(x, 500, cut, CFG.pulse, 5) == pytest.approx(q)
