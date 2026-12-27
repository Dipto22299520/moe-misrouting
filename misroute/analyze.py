"""Summarise counterfactual routing measurements into per-layer, per-bin tables.

Usage:
    python -m misroute.analyze --runs runs/measure [--csv runs/summary.csv]

Bins follow Yoon et al. (arXiv 2605.07260): a token is Confident, Ambiguous or
Fragile according to the mean probability the alternative routes give the
realised next token (> 0.9, 0.5-0.9, <= 0.5).

Three controls are reported next to the headline numbers, because the headline
"the standard route is rarely the best of N" can arise for reasons other than a
bad router:

  chance      what top-1 / top-5 / top-10 would be if the standard route were
              exchangeable with the alternatives.
  bottom-1    how often the standard route is the WORST candidate. The
              alternatives are perturbations around the standard route, so it
              may be rarely best simply because it is central; if so it will be
              rarely worst too.
  split-half  bins are defined on one half of the alternatives and the
              standard route is ranked against the other half, so binning and
              ranking do not use the same samples.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

BINS = [("Confident", 0.9, 1.01), ("Ambiguous", 0.5, 0.9), ("Fragile", -0.01, 0.5)]


def load_runs(run_dir: Path):
    files = sorted(run_dir.glob("*.npz"))
    if not files:
        raise SystemExit(f"no .npz files in {run_dir}")
    p_std, p_alt, dup, margin, layers = [], [], [], [], None
    worst_check = 0.0
    for f in files:
        d = np.load(f)
        if layers is None:
            layers = d["layers"]
        elif not np.array_equal(layers, d["layers"]):
            raise SystemExit(f"{f.name} was measured on different layers")
        p_std.append(d["p_std"]), p_alt.append(d["p_alt"]), dup.append(d["alt_dup"]), margin.append(d["margin"])
        worst_check = max(worst_check, float(d["selfcheck_max_abs_diff"]), float(d["std_path_max_abs_diff"]))
    return (
        len(files),
        layers,
        np.concatenate(p_std),
        np.concatenate(p_alt),
        np.concatenate(dup),
        np.concatenate(margin),
        worst_check,
    )


def rank_stats(p_std: np.ndarray, p_alt: np.ndarray, valid: np.ndarray):
    """Rank of the standard route among the valid candidates (1 = best).

    Ties count in the standard route's favour, so the reported rates are upper
    bounds on how often it is best. Returns rank, number of candidates, and
    whether the standard route is strictly the worst.
    """
    better = ((p_alt > p_std[:, None]) & valid).sum(1)
    worse = ((p_alt < p_std[:, None]) & valid).sum(1)
    n_cand = valid.sum(1) + 1
    return better + 1, n_cand, (worse == 0) & (better == n_cand - 1) & (n_cand > 1)


def summarise(p_std, p_alt, dup):
    """Rows of summary statistics for one layer. p_std [N], p_alt [N, G], dup [N, G]."""
    valid = ~dup
    keep = valid.sum(1) >= 2
    p_std, p_alt, valid = p_std[keep], p_alt[keep], valid[keep]
    n_valid = valid.sum(1)
    alt_mean = np.where(valid, p_alt, 0).sum(1) / n_valid
    alt_best = np.where(valid, p_alt, -1).max(1)
    p_best = np.maximum(alt_best, p_std)
    rank, n_cand, is_worst = rank_stats(p_std, p_alt, valid)

    # Split-half: alternate valid alternatives into a binning half and a ranking half.
    order = np.cumsum(valid, axis=1) * valid  # 1-based index among valid alternatives
    half_a = valid & (order % 2 == 1)
    half_b = valid & (order % 2 == 0)
    mean_a = np.where(half_a, p_alt, 0).sum(1) / np.maximum(half_a.sum(1), 1)
    rank_b, n_b, _ = rank_stats(p_std, p_alt, half_b)

    rows = []
    for name, lo, hi in BINS:
        m = (alt_mean > lo) & (alt_mean <= hi)
        mb = (mean_a > lo) & (mean_a <= hi) & (half_b.sum(1) > 0)
        row = {"bin": name, "tokens": int(m.sum()), "share": m.mean() if len(m) else float("nan")}
        if m.any():
            row.update(
                p_std=p_std[m].mean(),
                p_alt_mean=alt_mean[m].mean(),
                p_best=p_best[m].mean(),
                gap=(p_best[m] - p_std[m]).mean(),
                top1=(rank[m] <= 1).mean(),
                top5=(rank[m] <= 5).mean(),
                top10=(rank[m] <= 10).mean(),
                chance_top1=(1 / n_cand[m]).mean(),
                chance_top5=np.minimum(5 / n_cand[m], 1).mean(),
                chance_top10=np.minimum(10 / n_cand[m], 1).mean(),
                bottom1=is_worst[m].mean(),
                mean_rank_pct=((rank[m] - 1) / (n_cand[m] - 1)).mean(),
                std_beats_alt_mean=(p_std[m] > alt_mean[m]).mean(),
            )
        if mb.any():
            row.update(split_top1=(rank_b[mb] <= 1).mean(), split_chance_top1=(1 / n_b[mb]).mean())
        rows.append(row)
    return rows


def pct(x):
    return "   -  " if x is None or np.isnan(x) else f"{100 * x:6.1f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, help="directory written by misroute.measure")
    ap.add_argument("--csv", default=None, help="also write the full table here")
    args = ap.parse_args()

    n_traj, layers, p_std, p_alt, dup, margin, worst_check = load_runs(Path(args.runs))
    print(f"{n_traj} trajectories, {p_std.shape[0]} tokens, layers {layers.tolist()}, {p_alt.shape[2]} alternatives each")
    print(f"largest self-check deviation across runs: {worst_check:.4f} (probability units)")
    print(f"alternatives that could not be made distinct: {100 * dup.mean():.2f}%\n")
    print("All columns after 'tokens' are percentages; 'gap' is in percentage points.")
    cols = ["share", "p_std", "p_best", "gap", "top1", "chance_top1", "bottom1", "top5", "top10", "split_top1", "split_chance_top1"]
    header = f"{'layer':>5} {'bin':<10}{'tokens':>8} " + " ".join(f"{c[:11]:>11}" for c in cols)
    print(header)
    all_rows = []
    for li, layer in enumerate(layers):
        for row in summarise(p_std[:, li], p_alt[:, li], dup[:, li]):
            row = {"layer": int(layer), **row}
            all_rows.append(row)
            print(
                f"{layer:>5} {row['bin']:<10}{row['tokens']:>8} "
                + " ".join(f"{pct(row.get(c)):>11}" for c in cols)
            )
        print()

    if args.csv:
        keys = sorted({k for r in all_rows for k in r}, key=lambda k: (k not in ("layer", "bin", "tokens"), k))
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(all_rows)
        print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()
