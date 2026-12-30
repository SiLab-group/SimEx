"""Plot the SimEx approximations of VSL and NOVSL and where VSL has lower TTS.

Reads two simex_output CSV files (one polynomial per interval), joins the pieces with the sigmoid
smoothener SimEx uses for its total_function plot, and shades the demand ranges where VSL is better.
The upper panel also draws each fitted polynomial on its own interval (thin lines) and, when the
logger pickles are given, the simulated runs as points. The lower panel shows the difference
TTS(VSL) - TTS(NOVSL) of the smoothed curves; below zero means VSL is better.

Usage:
    python examples/simple_vsl/plot_vsl_vs_novsl.py NOVSL.csv VSL.csv \
        [--novsl-points logger-...-fitted_intervals-....pkl --vsl-points logger-...-fitted_intervals-....pkl] \
        [--tolerance 0] [--out figures/vsl_vs_novsl.png]
"""
import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

NOVSL_COLOR = "#C62828"
VSL_COLOR = "#1F5FBF"
BETTER_COLOR = "#2E7D32"


def load_pieces(csv_path):
    """Fitted intervals as (start, end, poly1d) and unfit intervals (all-zero rows) as (start, end), sorted by start."""
    df = pd.read_csv(csv_path).sort_values("interval_start")
    coeff_cols = [c for c in df.columns if c.startswith("exponent_max_degree")]
    fitted, unfit = [], []
    for _, row in df.iterrows():
        # Columns run from the highest degree to degree 0, the order np.poly1d expects
        coeffs = row[coeff_cols].to_numpy(dtype=float)
        if np.all(coeffs == 0):
            unfit.append((row["interval_start"], row["interval_end"]))
        else:
            fitted.append((row["interval_start"], row["interval_end"], np.poly1d(coeffs)))
    if not fitted:
        raise ValueError(f"{csv_path} has no fitted intervals")
    return fitted, unfit


def smooth(fitted, x, width):
    """Join the interval polynomials with the sigmoid transition from Logger._plot_results_tailing."""
    y = fitted[0][2](x)
    with np.errstate(over="ignore"):
        for (_, prev_end, _), (_, _, poly) in zip(fitted, fitted[1:]):
            t = 1.0 / (1.0 + np.exp(-2 / width * (x - prev_end)))
            y = (1 - t) * y + t * poly(x)
    return y


def load_points(pkl_path):
    """Simulated (x, y) runs from the fit_points in SimEx's logger-*-fitted_intervals-*.pkl, or None."""
    if pkl_path is None:
        return None
    with open(pkl_path, "rb") as f:
        intervals = pickle.load(f)
    pts = [p for element in intervals for p in element["fit_points"]]
    return np.array([p[0] for p in pts], dtype=float), np.array([p[1] for p in pts], dtype=float)


def ranges(x, mask):
    """Contiguous x ranges where mask is True."""
    out = []
    start = None
    for i, m in enumerate(mask):
        if m and start is None:
            start = x[i]
        elif not m and start is not None:
            out.append((start, x[i - 1]))
            start = None
    if start is not None:
        out.append((start, x[-1]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("novsl_csv")
    ap.add_argument("vsl_csv")
    ap.add_argument("--novsl-points", help="logger-*-fitted_intervals-*.pkl of the NOVSL run, to draw its runs")
    ap.add_argument("--vsl-points", help="logger-*-fitted_intervals-*.pkl of the VSL run, to draw its runs")
    ap.add_argument("--tolerance", type=float, default=0.0,
                    help="TTS difference [veh·h] below which VSL and NOVSL count as equal")
    ap.add_argument("--sigmoid-width", type=float, default=15, help="SimEx ops_sigmoid_width")
    ap.add_argument("--points", type=int, default=3001, help="number of x samples")
    ap.add_argument("--out", default="figures/vsl_vs_novsl.png")
    args = ap.parse_args()

    novsl_fit, novsl_unfit = load_pieces(args.novsl_csv)
    vsl_fit, vsl_unfit = load_pieces(args.vsl_csv)
    lo = max(novsl_fit[0][0], vsl_fit[0][0])
    hi = min(novsl_fit[-1][1], vsl_fit[-1][1])
    x = np.linspace(lo, hi, args.points)
    y_novsl = smooth(novsl_fit, x, args.sigmoid_width)
    y_vsl = smooth(vsl_fit, x, args.sigmoid_width)
    delta = y_vsl - y_novsl
    better = ranges(x, delta < -args.tolerance)
    worse = ranges(x, delta > args.tolerance)

    plt.rcParams.update({"font.size": 13})
    fig, (ax, ax_d) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]})

    for a, b in better:
        ax.axvspan(a, b, color=BETTER_COLOR, alpha=0.12, lw=0)
    for a, b in novsl_unfit + vsl_unfit:
        ax.axvspan(a, b, color="grey", alpha=0.25, lw=0)
    ax.plot(x, y_novsl, color=NOVSL_COLOR, lw=2.5, label="NOVSL (no control), smoothed")
    ax.plot(x, y_vsl, color=VSL_COLOR, lw=2.5, ls="--", label="VSL, smoothed")
    # Each fitted polynomial on its own interval, as SimEx found it
    for fitted, color, ls in ((novsl_fit, NOVSL_COLOR, "-"), (vsl_fit, VSL_COLOR, "--")):
        for start, end, poly in fitted:
            xs = np.linspace(start, end, 200)
            ax.plot(xs, poly(xs), color=color, lw=1, ls=ls, alpha=0.45)
    handles, _ = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], color="grey", lw=1, alpha=0.6, label="fitted pieces"))
    for pts, color, label in ((load_points(args.novsl_points), NOVSL_COLOR, "NOVSL runs"),
                              (load_points(args.vsl_points), VSL_COLOR, "VSL runs")):
        if pts is not None:
            ax.scatter(pts[0], pts[1], s=28, color=color, edgecolor="white", lw=0.6, zorder=3)
            handles.append(Line2D([], [], ls="", marker="o", color=color, label=label))
    handles.append(Patch(color=BETTER_COLOR, alpha=0.3, label="VSL better"))
    if novsl_unfit or vsl_unfit:
        handles.append(Patch(color="grey", alpha=0.4, label="unfit interval"))
    ax.legend(handles=handles, loc="upper left", frameon=False)
    ax.set_ylabel("TTS [veh·h]")

    ax_d.axhline(0, color="black", lw=1)
    if args.tolerance > 0:
        ax_d.axhspan(-args.tolerance, args.tolerance, color="grey", alpha=0.15, lw=0)
    ax_d.fill_between(x, delta, 0, where=delta < -args.tolerance, color=BETTER_COLOR, alpha=0.5, interpolate=True)
    ax_d.fill_between(x, delta, 0, where=delta > args.tolerance, color=NOVSL_COLOR, alpha=0.3, interpolate=True)
    ax_d.plot(x, delta, color="black", lw=1.2)
    ax_d.set_ylabel("VSL − NOVSL\n[veh·h]")
    ax_d.set_xlabel("Traffic volume [veh/h]")

    for a in (ax, ax_d):
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    fig.savefig(out.with_suffix(".pdf"))
    print(f"Saved {out} and {out.with_suffix('.pdf')}")

    print(f"VSL better (difference < -{args.tolerance:g} veh·h):")
    for a, b in better:
        mask = (x >= a) & (x <= b)
        print(f"  {a:7.0f} – {b:7.0f} veh/h   mean difference {delta[mask].mean():7.1f} veh·h")
    print(f"VSL worse (difference > {args.tolerance:g} veh·h):")
    for a, b in worse:
        mask = (x >= a) & (x <= b)
        print(f"  {a:7.0f} – {b:7.0f} veh/h   mean difference {delta[mask].mean():7.1f} veh·h")


if __name__ == "__main__":
    main()
