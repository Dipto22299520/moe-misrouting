"""Check how far the measurement path drifts from an ordinary forward pass.

Usage:
    python -m misroute.diagnose --runs runs/measure

Every token's standard route is forced through the same "virtual token" path as
the alternatives, so p_std should equal p_clean (the ordinary forward pass). In
half precision it will not match exactly. This prints how large the mismatch is,
token by token, next to the size of the effect being measured, and repeats the
headline numbers with the mismatched tokens left out.

Needs only numpy and the .npz files written by misroute.measure. No GPU.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

QS = [50, 90, 99, 99.9, 100]
BINS = [("Confident", 0.9, 1.01), ("Ambiguous", 0.5, 0.9), ("Fragile", -0.01, 0.5)]


def quantiles(x):
    return "  ".join(f"p{q:g}={v:.4f}" for q, v in zip(QS, np.percentile(x, QS)))


def main(run_dir=None):
    if run_dir is None:
        ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
        ap.add_argument("--runs", required=True, help="directory written by misroute.measure")
        run_dir = ap.parse_args().runs
    files = sorted(Path(run_dir).glob("*.npz"))
    if not files:
        raise SystemExit(f"no .npz files in {run_dir}")

    p_clean, p_std, p_alt, margin, overlap, per_traj = [], [], [], [], [], []
    for f in files:
        d = np.load(f)
        p_clean.append(d["p_clean"]), p_std.append(d["p_std"]), p_alt.append(d["p_alt"]), margin.append(d["margin"])
        # Experts each alternative shares with the standard route, [S, L, G].
        shared = (d["alt_route"][..., :, None] == d["std_route"][:, :, None, None, :]).any(-1).sum(-1)
        overlap.append(shared.astype(np.int8))
        per_traj.append((f.stem, float(d["selfcheck_max_abs_diff"]), float(d["std_path_max_abs_diff"])))
    layers = d["layers"].tolist()
    k = d["std_route"].shape[-1]
    p_clean, p_std, p_alt = np.concatenate(p_clean), np.concatenate(p_std), np.concatenate(p_alt)
    margin, overlap = np.concatenate(margin), np.concatenate(overlap)
    dev = np.abs(p_std - p_clean[:, None])  # [S, L]
    alt_mean, alt_best = p_alt.mean(-1), p_alt.max(-1)
    spread = p_alt.std(-1)

    print(f"{len(files)} trajectories, {len(p_clean)} tokens, {len(layers)} layers\n")

    print("1. Per-trajectory self-checks (largest deviation in each trajectory)")
    for name, col in (("no-intervention", 1), ("forced-standard", 2)):
        v = np.array([t[col] for t in per_traj])
        print(f"   {name}: {quantiles(v)}   trajectories above 0.05: {(v > 0.05).sum()}/{len(v)}")

    print("\n2. |p_std - p_clean| over every token and layer")
    print(f"   all:       {quantiles(dev)}")
    for thr in (0.005, 0.02, 0.05, 0.10):
        print(f"   share above {thr:.3f}: {100 * (dev > thr).mean():.3f}%")
    print(f"   mean p_clean {p_clean.mean():.4f}   mean p_std {p_std.mean():.4f}   mean signed difference {(p_std - p_clean[:, None]).mean():+.5f}")

    print("\n3. The same, by bin, next to the size of the effect being measured")
    print(f"   {'bin':<10}{'median dev':>11}{'p99 dev':>9}{'dev>0.02':>10}{'alt spread':>12}{'gap':>8}")
    for name, lo, hi in BINS:
        m = (alt_mean > lo) & (alt_mean <= hi)
        if not m.any():
            continue
        gap = np.maximum(alt_best, p_std) - p_std
        print(
            f"   {name:<10}{np.median(dev[m]):>11.4f}{np.percentile(dev[m], 99):>9.4f}"
            f"{100 * (dev[m] > 0.02).mean():>9.2f}%{spread[m].mean():>12.4f}{gap[m].mean():>8.4f}"
        )
    print("   'alt spread' is the std of the 32 alternatives' probabilities; the deviation should be well below it.")

    print("\n4. By layer of the forced route (a real fault usually depends on the layer; rounding does not)")
    print("   layer  median dev   p99 dev   dev>0.02")
    for li, layer in enumerate(layers):
        print(f"   {layer:>5}{np.median(dev[:, li]):>12.4f}{np.percentile(dev[:, li], 99):>10.4f}{100 * (dev[:, li] > 0.02).mean():>10.2f}%")

    print("\n5. Does the deviation go with near-ties in the router? (smallest top-k margin over layers, per token)")
    tok_dev, tok_margin = dev.max(1), margin.min(1)
    edges = np.percentile(tok_margin, [0, 25, 50, 75, 100])
    for a, b in zip(edges[:-1], edges[1:]):
        m = (tok_margin >= a) & (tok_margin <= b)
        print(f"   margin {a:7.4f} to {b:7.4f}: median dev {np.median(tok_dev[m]):.4f}   share above 0.02: {100 * (tok_dev[m] > 0.02).mean():.2f}%")

    print("\n6. Headline numbers with mismatched tokens left out (Fragile bin)")
    better = (p_alt > p_std[..., None]).sum(-1)
    worse = (p_alt < p_std[..., None]).sum(-1)
    n_alt = p_alt.shape[-1]
    fragile = alt_mean <= 0.5
    print(f"   {'kept tokens':<22}{'layer':>6}{'tokens':>8}{'p_std':>8}{'gap':>8}{'top1':>8}{'bottom1':>9}")
    for label, keep in (("all", np.ones_like(dev, bool)), ("dev <= 0.02", dev <= 0.02), ("dev <= 0.005", dev <= 0.005)):
        for li in sorted({0, len(layers) // 2, len(layers) - 1}):
            m = fragile[:, li] & keep[:, li]
            if not m.any():
                continue
            gap = np.maximum(alt_best[m, li], p_std[m, li]) - p_std[m, li]
            print(
                f"   {label:<22}{layers[li]:>6}{m.sum():>8}{100 * p_std[m, li].mean():>8.1f}{100 * gap.mean():>8.1f}"
                f"{100 * (better[m, li] == 0).mean():>8.1f}{100 * (worse[m, li] == 0).mean():>9.1f}"
            )
    print(f"   chance for top1 and bottom1 is {100 / (n_alt + 1):.1f}")

    print(f"\n7. Experts an alternative route shares with the standard route (out of {k})")
    print(f"   mean {overlap.mean():.2f}   " + "  ".join(f"{n} shared: {100 * (overlap == n).mean():.1f}%" for n in range(k + 1)))


if __name__ == "__main__":
    main()
