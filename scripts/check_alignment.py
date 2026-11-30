import argparse

import numpy as np

import feature_processing as fp
import inspect_processed_data as ipd

parser = argparse.ArgumentParser("check_alignment")
parser.add_argument("--plot", default=None, help="save a histogram PNG here")
parser.add_argument("--max-age", type=float, default=60.0,
                    help="report how many samples a --max-obs-age cutoff of this many minutes would drop")
args = parser.parse_args()

with np.load(ipd.DATA_PATH, allow_pickle=False) as data:
    n = len(data["issuance_times_utc"])
ages = fp.observation_age_ndarray(0, n)
labels = ["t-2h", "t-1h", "t"]

print(f"{n} samples from {ipd.DATA_PATH}")
print(f"{'step':>5} {'missing':>8} {'min':>6} {'median':>7} {'p95':>6} {'max':>6}   (minutes)")
for j, label in enumerate(labels):
    a = ages[:, j]
    ok = a[np.isfinite(a)]
    if ok.size == 0:
        print(f"{label:>5} {a.size:>8}  (no readings)")
        continue
    print(f"{label:>5} {a.size - ok.size:>8} {ok.min():6.0f} {np.median(ok):7.0f} "
          f"{np.percentile(ok, 95):6.0f} {ok.max():6.0f}")
negative = int(np.sum(ages < 0))
if negative:
    print(f"WARNING: {negative} readings are newer than their history step (would be a leak)")
keep = fp.keep_by_obs_age(0, n, args.max_age)
print(f"--max-obs-age {args.max_age:g} would keep {int(keep.sum())}/{n} samples")

if args.plot:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.5))
    bins = np.arange(0, 100, 5)
    for j, label in enumerate(labels):
        ax.hist(ages[np.isfinite(ages[:, j]), j], bins=bins, histtype="step", label=label, linewidth=1.5)
    ax.set_xlabel("age of newest station reading (minutes)")
    ax.set_ylabel("samples")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.plot, dpi=150)
    print("saved", args.plot)
