"""Prepare model-ready inputs from Mehul's supervised.npz. No training happens here.

Reads data/processed/supervised.npz (or $WEATHER550_NPZ) and writes one file with
the numerical-model input, the GOES-model input and the rain targets, all in the
(N, channels, 32, 32) layout the models use, plus a name for every channel.

Optional extras:
  --time            hour-of-day sin/cos channels, NJ local time (+4 channels each input)
  --doy             with --time, also day-of-year sin/cos (+4 more)
  --obs-age         age of the newest station reading at t-2h, t-1h, t (+6 numerical channels)
  --max-obs-age M   drop samples whose newest station reading at t is older than M minutes
  --stats-range L R compute normalization mean/std on samples [L, R) (the TRAINING range)
                    and save them; the data itself is NOT normalized
  --log-rain        compute the rain statistics on log1p(rain)

With no flags the inputs match what the current models expect:
numerical 30 channels, GOES 6 channels, targets 4 channels.

Example:
  python scripts/prepare_inputs.py --out data/processed/model_inputs.npz --time --stats-range 0 1500
"""
import argparse
import json

import numpy as np

import feature_processing as fp
import inspect_processed_data as ipd

parser = argparse.ArgumentParser("prepare_inputs")
parser.add_argument("--out", default="data/processed/model_inputs.npz", help="output file")
parser.add_argument("--time", action="store_true", help="add hour-of-day sin/cos channels")
parser.add_argument("--doy", action="store_true", help="with --time, also add day-of-year sin/cos channels")
parser.add_argument("--obs-age", action="store_true", help="add station-reading age channels to the numerical input")
parser.add_argument("--max-obs-age", type=float, default=None,
                    help="drop samples whose newest station reading at t is older than this (minutes)")
parser.add_argument("--stats-range", type=int, nargs=2, metavar=("L", "R"), default=None,
                    help="training sample range [L, R) for the normalization statistics")
parser.add_argument("--log-rain", action="store_true", help="rain statistics on log1p(rain)")
args = parser.parse_args()
if args.doy and not args.time:
    parser.error("--doy needs --time")

with np.load(ipd.DATA_PATH, allow_pickle=False) as data:
    n = len(data["issuance_times_utc"])
    times = np.asarray(data["issuance_times_utc"])
    episodes = np.asarray(data["precip_episode_ids"]) if "precip_episode_ids" in data else None

cfg = {"time": args.time, "doy": args.doy, "obs_age": args.obs_age}
x_num, num_pairs, num_names = fp.build_numerical_input(0, n, cfg)
x_goes, goes_pairs, goes_names = fp.build_goes_input(0, n, {"time": args.time, "doy": args.doy})
y = fp.rain_targets(0, n)

# sample filter (indices refer to the ORIGINAL supervised.npz)
keep = fp.keep_by_obs_age(0, n, args.max_obs_age)
kept_index = np.flatnonzero(keep)
if args.max_obs_age is not None:
    print(f"--max-obs-age {args.max_obs_age:g}: keeping {keep.sum()}/{n} samples")

payload = {
    "X_numerical_model": x_num[keep], "numerical_channel_names": np.array(num_names),
    "X_goes_model": x_goes[keep], "goes_channel_names": np.array(goes_names),
    "Y_rain_model": y[keep], "rain_channel_names": np.array(fp.RAIN_CHANNEL_NAMES),
    "issuance_times_utc": times[keep], "source_index": kept_index,
}
if episodes is not None:
    payload["precip_episode_ids"] = episodes[keep]

config = {"source": ipd.DATA_PATH, "time": args.time, "doy": args.doy, "obs_age": args.obs_age,
          "max_obs_age_minutes": args.max_obs_age, "stats_range": args.stats_range,
          "log_rain": args.log_rain, "normalized": False}

if args.stats_range:
    l, r = args.stats_range
    train = (kept_index >= l) & (kept_index < r)   # training samples after any filtering
    if not train.any():
        parser.error(f"no samples left in --stats-range {l} {r}")
    for key, x, pairs in [("numerical", x_num[keep], num_pairs), ("goes", x_goes[keep], goes_pairs)]:
        mean, std = fp.masked_stats(x[train], pairs)
        payload[f"{key}_mean"], payload[f"{key}_std"] = mean, std
    log_ch = [0, 2] if args.log_rain else []
    payload["rain_mean"], payload["rain_std"] = fp.masked_stats(y[keep][train], fp.interleaved_pairs(4), log_ch)
    config["stats_samples"] = int(train.sum())

payload["config_json"] = np.array(json.dumps(config))
np.savez_compressed(args.out, **payload)

print(f"wrote {args.out}")
print(f"  X_numerical_model {payload['X_numerical_model'].shape}")
print(f"  X_goes_model      {payload['X_goes_model'].shape}")
print(f"  Y_rain_model      {payload['Y_rain_model'].shape}")
if args.stats_range:
    print(f"  normalization stats from {config['stats_samples']} training samples (data left unnormalized)")
