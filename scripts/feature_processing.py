from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterable, Optional, Sequence
from zoneinfo import ZoneInfo

import numpy as np

import inspect_processed_data as ipd

LOCAL_TZ = ZoneInfo("America/New_York")
# History steps in supervised.npz are t-2h, t-1h, t.
HISTORY_OFFSETS_MINUTES = (-120, -60, 0)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _load(key: str, lbound: int, rbound: int) -> np.ndarray:
    with np.load(ipd.DATA_PATH, allow_pickle=False) as data:
        return np.asarray(data[key])[lbound:rbound]


def _parse_utc(text: str) -> datetime:
    text = str(text).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _constant_pairs(values: np.ndarray, grid: tuple[int, int]) -> np.ndarray:
    """(n, k) scalars -> (n, 2k, H, W) interleaved [value, validity=1] channels."""
    n, k = values.shape
    out = np.ones((n, 2 * k, *grid), dtype=np.float32)
    out[:, 0::2] = values[:, :, None, None].astype(np.float32)
    return out


def _grid_shape() -> tuple[int, int]:
    with np.load(ipd.DATA_PATH, allow_pickle=False) as data:
        return tuple(np.shape(data["lat_grid"]))


# ---------------------------------------------------------------------------
# 1. cyclical time encoding
# ---------------------------------------------------------------------------

def cyclical_time_features(times_utc: Iterable[str], day_of_year: bool = False) -> np.ndarray:
    """Return (n, 2) [sin_h, cos_h] or (n, 4) with [sin_d, cos_d] appended.

    Uses local New Jersey time (EDT/EST) because the daily convection cycle
    follows local solar time, not UTC.
    """
    rows = []
    for t in times_utc:
        local = _parse_utc(t).astimezone(LOCAL_TZ)
        hour = local.hour + local.minute / 60.0
        row = [np.sin(2 * np.pi * hour / 24.0), np.cos(2 * np.pi * hour / 24.0)]
        if day_of_year:
            doy = local.timetuple().tm_yday - 1
            row += [np.sin(2 * np.pi * doy / 365.0), np.cos(2 * np.pi * doy / 365.0)]
        rows.append(row)
    return np.asarray(rows, dtype=np.float32).reshape(len(rows), 4 if day_of_year else 2)


def time_encoding_ndarray(lbound: int, rbound: int, day_of_year: bool = False) -> np.ndarray:
    """(n, 4 or 8, H, W) constant channels [sin_h, 1, cos_h, 1(, sin_d, 1, cos_d, 1)]."""
    feats = cyclical_time_features(_load("issuance_times_utc", lbound, rbound), day_of_year)
    return _constant_pairs(feats, _grid_shape())


def n_time_channels(day_of_year: bool = False) -> int:
    return 8 if day_of_year else 4


# ---------------------------------------------------------------------------
# 2. station-time alignment
# ---------------------------------------------------------------------------

def observation_age_minutes(issuance_times: Sequence[str], latest_obs: np.ndarray,
                            offsets: Sequence[int] = HISTORY_OFFSETS_MINUTES) -> np.ndarray:
    """Age of the newest ASOS reading at each history step, in minutes.

    Returns (n, len(offsets)); NaN where no station reading was selected.
    """
    latest_obs = np.asarray(latest_obs)
    ages = np.full(latest_obs.shape, np.nan, dtype=np.float64)
    for i, t in enumerate(issuance_times):
        t = _parse_utc(t)
        for j, off in enumerate(offsets):
            stamp = str(latest_obs[i, j]).strip()
            if stamp:
                step_time = t.timestamp() + off * 60
                ages[i, j] = (step_time - _parse_utc(stamp).timestamp()) / 60.0
    return ages


def observation_age_ndarray(lbound: int, rbound: int) -> np.ndarray:
    return observation_age_minutes(_load("issuance_times_utc", lbound, rbound),
                                   _load("latest_station_observation_times_utc", lbound, rbound))


def obs_age_channels(lbound: int, rbound: int) -> np.ndarray:
    """(n, 6, H, W): [age_h, valid] per history step. Missing readings get value 0, valid 0."""
    ages = observation_age_ndarray(lbound, rbound) / 60.0
    out = _constant_pairs(np.nan_to_num(ages, nan=0.0), _grid_shape())
    out[:, 1::2] = (~np.isnan(ages))[:, :, None, None].astype(np.float32)
    return out


def keep_by_obs_age(lbound: int, rbound: int, max_age_minutes: Optional[float]) -> np.ndarray:
    """Boolean (n,) mask of samples whose newest reading at step t is at most max_age old."""
    ages = observation_age_ndarray(lbound, rbound)
    if max_age_minutes is None:
        return np.ones(ages.shape[0], dtype=bool)
    latest = ages[:, -1]
    return np.isfinite(latest) & (latest <= max_age_minutes)


# ---------------------------------------------------------------------------
# 3. normalization statistics (computed here, applied on the model side)
# ---------------------------------------------------------------------------

def interleaved_pairs(channels: int) -> list[tuple[int, Optional[int]]]:
    """Layout used by the existing loaders: (0,1), (2,3), ... value then mask."""
    return [(c, c + 1) for c in range(0, channels, 2)]


def masked_stats(x: np.ndarray, pairs: Sequence[tuple[int, Optional[int]]],
                 log_channels: Sequence[int] = ()) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean/std over valid cells only, for x of shape (N, C, H, W).

    ``pairs`` lists (value_channel, mask_channel or None). Channels not listed
    (validity masks, sin/cos time channels) get mean 0 and std 1, i.e. unchanged.
    Pass the TRAINING range only.
    """
    c = x.shape[1]
    mean = np.zeros(c, dtype=np.float64)
    std = np.ones(c, dtype=np.float64)
    log_set = set(log_channels)
    for vc, mc in pairs:
        v = x[:, vc].astype(np.float64)
        if vc in log_set:
            v = np.log1p(np.clip(v, 0, None))
        w = (x[:, mc] > 0.5) if mc is not None else np.ones(v.shape, dtype=bool)
        vals = v[w]
        if vals.size:
            mean[vc] = vals.mean()
            std[vc] = max(vals.std(), 1e-6)
    return mean.astype(np.float32), std.astype(np.float32)


# ---------------------------------------------------------------------------
# 4. input building
# ---------------------------------------------------------------------------

NUMERICAL_FEATURES = ("temperature_c", "dewpoint_c", "humidity_pct", "wind_speed_mps", "pressure_hpa")
HISTORY_LABELS = ("t-2h", "t-1h", "t")


def _paired_names(names: Iterable[str]) -> list[str]:
    out = []
    for n in names:
        out += [n, f"{n}_valid"]
    return out


def time_channel_names(day_of_year: bool = False) -> list[str]:
    return _paired_names(["hour_sin", "hour_cos"] + (["doy_sin", "doy_cos"] if day_of_year else []))


def _append_time(parts: list, names: list, l: int, r: int, cfg: dict) -> None:
    if cfg.get("time", False):
        parts.append(time_encoding_ndarray(l, r, cfg.get("doy", False)))
        names += time_channel_names(cfg.get("doy", False))   # sin/cos: not normalized


def build_numerical_input(l: int, r: int, cfg: dict):
    """Numerical (30) [+ time 4/8] [+ obs age 6].

    Returns (x (n, C, H, W) float32, value/mask pairs for normalization, channel names).
    """
    num = ipd.get_numerical_data_and_validity_ndarray(l, r).astype(np.float32)
    parts, pairs = [num], interleaved_pairs(num.shape[1])
    names = _paired_names(f"{f}@{h}" for h in HISTORY_LABELS for f in NUMERICAL_FEATURES)
    _append_time(parts, names, l, r, cfg)
    if cfg.get("obs_age", False):
        offset = sum(p.shape[1] for p in parts)
        age = obs_age_channels(l, r)
        parts.append(age)
        pairs += [(offset + c, offset + c + 1) for c in range(0, age.shape[1], 2)]
        names += _paired_names(f"obs_age_hours@{h}" for h in HISTORY_LABELS)
    return np.concatenate(parts, axis=1), pairs, names


def build_goes_input(l: int, r: int, cfg: dict):
    """GOES (6) [+ time 4/8]. Returns (x, pairs, channel names)."""
    goes = ipd.get_goes_data_and_validity_ndarray(l, r).astype(np.float32)
    parts, pairs = [goes], interleaved_pairs(goes.shape[1])
    names = _paired_names(f"goes_c13_K@{h}" for h in HISTORY_LABELS)
    _append_time(parts, names, l, r, cfg)
    return np.concatenate(parts, axis=1), pairs, names


def rain_targets(l: int, r: int) -> np.ndarray:
    """(n, 4, H, W): [rain +1h, valid, rain +3h, valid] in mm."""
    return ipd.get_rain_data_and_validity_ndarray(l, r).astype(np.float32)


RAIN_CHANNEL_NAMES = _paired_names(["rain_mm@+1h", "rain_mm@+3h"])
