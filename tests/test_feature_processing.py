"""Tests for scripts/feature_processing.py on a small synthetic supervised.npz."""
import importlib
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import subprocess

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("neuralop")   # inspect_processed_data imports them

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def make_npz(path, n=20, seed=0):
    rng = np.random.default_rng(seed)
    start = datetime(2025, 10, 1, 0, tzinfo=timezone.utc)
    times = [start + timedelta(hours=i) for i in range(n)]
    iso = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")
    latest = np.array([[iso(t + timedelta(minutes=o) - timedelta(minutes=9)) for o in (-120, -60, 0)]
                       for t in times])
    latest[0, 0] = ""   # one missing station reading
    num_mask = rng.random((n, 3, 5, 32, 32)) > 0.2
    rain = np.where(rng.random((n, 2, 32, 32)) > 0.8, rng.gamma(1.0, 2.0, (n, 2, 32, 32)), 0.0)
    rain[:5] = 0.0      # five completely dry samples
    np.savez(path,
             X_goes=(220 + 60 * rng.random((n, 3, 1, 32, 32))).astype("float32"),
             X_goes_mask=np.ones((n, 3, 1, 32, 32), bool),
             X_numerical=np.where(num_mask, rng.normal(10, 5, (n, 3, 5, 32, 32)), 0).astype("float32"),
             X_num_mask=num_mask,
             Y_rain_mm=rain.astype("float32"), Y_rain_mask=np.ones((n, 2, 32, 32), bool),
             issuance_times_utc=np.array([iso(t) for t in times]),
             latest_station_observation_times_utc=latest,
             lat_grid=np.zeros((32, 32), "float32"), lon_grid=np.zeros((32, 32), "float32"))


@pytest.fixture()
def fp(tmp_path, monkeypatch):
    path = tmp_path / "supervised.npz"
    make_npz(path)
    monkeypatch.setenv("WEATHER550_NPZ", str(path))
    monkeypatch.syspath_prepend(str(SCRIPTS))
    for name in ("inspect_processed_data", "feature_processing"):
        sys.modules.pop(name, None)
    return importlib.import_module("feature_processing")


# 1. cyclical encoding ---------------------------------------------------------

def test_hour_encoding_uses_local_time(fp):
    # 2025-10-01 is EDT (UTC-4): 04Z = midnight, 10Z = 6 am, 16Z = noon, 22Z = 6 pm local
    feats = fp.cyclical_time_features(["2025-10-01T04:00:00Z", "2025-10-01T10:00:00Z",
                                       "2025-10-01T16:00:00Z", "2025-10-01T22:00:00Z"])
    np.testing.assert_allclose(feats, [[0, 1], [1, 0], [0, -1], [-1, 0]], atol=1e-6)


def test_hour_encoding_after_dst_ends(fp):
    # 2025-11-03 is EST (UTC-5): 05Z = midnight local
    np.testing.assert_allclose(fp.cyclical_time_features(["2025-11-03T05:00:00Z"]), [[0, 1]], atol=1e-6)


def test_time_channels_shape_and_validity(fp):
    t = fp.time_encoding_ndarray(0, 4)
    assert t.shape == (4, 4, 32, 32)
    assert np.all(t[:, 1::2] == 1) and np.all(np.abs(t[:, 0::2]) <= 1)
    assert fp.time_encoding_ndarray(0, 4, day_of_year=True).shape == (4, 8, 32, 32)


# 3. station-time alignment ------------------------------------------------------

def test_observation_age(fp):
    ages = fp.observation_age_ndarray(0, 20)
    assert ages.shape == (20, 3)
    assert np.isnan(ages[0, 0])
    np.testing.assert_allclose(ages[1:], 9.0)
    ch = fp.obs_age_channels(0, 2)
    assert ch.shape == (2, 6, 32, 32)
    assert ch[0, 1].max() == 0 and ch[1, 1].min() == 1   # missing reading -> validity 0
    assert fp.keep_by_obs_age(0, 20, 5).sum() == 0
    assert fp.keep_by_obs_age(0, 20, 10).sum() == 20


# 3. normalization statistics ----------------------------------------------------

def test_masked_stats_ignore_masked_cells_and_leave_masks_alone(fp):
    x, pairs, names = fp.build_numerical_input(0, 20, {"time": True})
    assert x.shape == (20, 34, 32, 32) and len(names) == 34
    mean, std = fp.masked_stats(x, pairs)
    valid = x[:, 1] > 0.5
    assert mean[0] == pytest.approx(x[:, 0][valid].mean(), rel=1e-4)   # placeholder zeros ignored
    assert mean[0] != pytest.approx(x[:, 0].mean(), rel=1e-2)
    assert np.all(mean[1:30:2] == 0) and np.all(std[1:30:2] == 1)      # validity channels untouched
    assert np.all(mean[30:] == 0) and np.all(std[30:] == 1)            # time channels untouched


def test_log_rain_stats(fp):
    y = fp.rain_targets(0, 20)
    mean, _ = fp.masked_stats(y, fp.interleaved_pairs(4), log_channels=[0, 2])
    assert mean[0] == pytest.approx(np.log1p(y[:, 0]).mean(), rel=1e-4)


# 4. input building ----------------------------------------------------------------

def test_default_inputs_match_teammate_loaders(fp):
    import inspect_processed_data as ipd
    x, _, names = fp.build_numerical_input(0, 20, {})
    np.testing.assert_array_equal(x, ipd.get_numerical_data_and_validity_ndarray(0, 20))
    assert names[:4] == ["temperature_c@t-2h", "temperature_c@t-2h_valid", "dewpoint_c@t-2h", "dewpoint_c@t-2h_valid"]
    g, _, gnames = fp.build_goes_input(0, 20, {})
    np.testing.assert_array_equal(g, ipd.get_goes_data_and_validity_ndarray(0, 20))
    assert gnames == ["goes_c13_K@t-2h", "goes_c13_K@t-2h_valid", "goes_c13_K@t-1h",
                      "goes_c13_K@t-1h_valid", "goes_c13_K@t", "goes_c13_K@t_valid"]


def test_prepare_inputs_script(fp, tmp_path):
    import os
    out = tmp_path / "model_inputs.npz"
    env = dict(os.environ)
    run = subprocess.run([sys.executable, str(SCRIPTS / "prepare_inputs.py"), "--out", str(out), "--time",
                          "--obs-age", "--stats-range", "0", "12", "--max-obs-age", "10"],
                         capture_output=True, text=True, env=env)
    assert run.returncode == 0, run.stderr
    with np.load(out) as d:
        assert d["X_numerical_model"].shape == (20, 40, 32, 32)
        assert d["X_goes_model"].shape == (20, 10, 32, 32)
        assert d["Y_rain_model"].shape == (20, 4, 32, 32)
        assert len(d["numerical_channel_names"]) == 40 and len(d["goes_channel_names"]) == 10
        assert d["numerical_mean"].shape == (40,) and d["goes_std"].shape == (10,)
        assert d["source_index"].tolist() == list(range(20))
        # unnormalized: raw Kelvin values still there
        assert d["X_goes_model"][:, 0].min() > 200
