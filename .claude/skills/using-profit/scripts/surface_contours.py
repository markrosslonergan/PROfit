#!/usr/bin/env python3
"""Read a PROfit surface text file and report/plot Delta-chi2 contours.

Usage:
  surface_contours.py FILE [--levels 2.30 5.99] [--raster] [--raster-levels 2.71]
                           [--png out.png] [--xlabel X] [--ylabel Y] [--linear]

FILE is either
  <tag>_<out>_surface.txt      dense grid: header, then "xval yval chi2 p0 p1 ...",
                               chi2 already Delta-chi2 from the global minimum;
  <tag>_<out>_surface_amr.txt  AMR mesh points: "x y delta_chi2 chi2_abs".
x/y are in scan space (log10 on log axes); printed values are converted back with
10**v unless --linear is given.

Per y row (e.g. each dmsq), prints the x interval(s) where Delta-chi2 crosses each level
(global-scan contour, 2 dof levels by default). --raster also prints the raster-scan
limit: Delta-chi2 relative to that row's own minimum, crossed at the 1-dof level(s).
AMR files are irregular: rows are the distinct y values present; contours from them are
approximate - prefer the PDF/ROOT products or a dense file for publication.
Needs numpy only for --png (matplotlib); the rest is pure Python.
"""
import argparse
import math
import sys
from collections import defaultdict


def read_surface(path):
    pts = []
    meta = {}
    with open(path) as f:
        lines = f.read().splitlines()
    data_started = False
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if s.startswith("#"):
            if "baseline" in s:
                meta["baseline"] = s.lstrip("# ")
            continue
        if s.startswith("Dimensions:"):
            meta["dims"] = s.split(":", 1)[1].split()
            continue
        if s.startswith("Fixed indices:"):
            meta["fixed"] = s.split(":", 1)[1].split()
            continue
        if s.startswith("Parameters:"):
            meta["params"] = []
            continue
        if s.startswith("xval"):
            data_started = True
            continue
        tok = s.split()
        try:
            vals = [float(t) for t in tok[:3]]
        except ValueError:
            if "params" in meta and not data_started:
                meta["params"].append(s)
            continue
        if len(vals) == 3:
            pts.append(tuple(vals))
    return pts, meta


def crossings(xs, ds, level):
    """x positions where piecewise-linear d(x) crosses level, with direction."""
    out = []
    for i in range(len(xs) - 1):
        a, b = ds[i] - level, ds[i + 1] - level
        if a == 0:
            out.append((xs[i], "touch"))
        elif a * b < 0:
            t = a / (a - b)
            out.append((xs[i] + t * (xs[i + 1] - xs[i]), "up" if b > 0 else "down"))
    return out


def fmt(v, linear):
    return f"{v:.4g}" if linear else f"{10 ** v:.4g}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--levels", type=float, nargs="+", default=[2.30, 5.99])
    ap.add_argument("--raster", action="store_true")
    ap.add_argument("--raster-levels", type=float, nargs="+", default=[2.71])
    ap.add_argument("--png")
    ap.add_argument("--xlabel", default="x")
    ap.add_argument("--ylabel", default="y")
    ap.add_argument("--linear", action="store_true", help="axes are linear (values not log10)")
    args = ap.parse_args()

    pts, meta = read_surface(args.file)
    if not pts:
        sys.exit(f"no data points read from {args.file}")
    rows = defaultdict(list)
    for x, y, d in pts:
        rows[y].append((x, d))
    gmin = min(d for _, _, d in pts)
    print(f"# {args.file}: {len(pts)} points, {len(rows)} y-rows, min Delta-chi2 in file = {gmin:.4g}")
    if "params" in meta and meta["params"]:
        print(f"# parameters: {' '.join(meta['params'][:6])}{' ...' if len(meta['params']) > 6 else ''}")
    if "baseline" in meta:
        print(f"# {meta['baseline']}")
    if abs(gmin) > 1e-3:
        print("# note: minimum is not 0 - Delta-chi2 is measured from the global fit, which lies off the grid")

    print("\n## Global-scan contours (Delta-chi2 from the global minimum)")
    for y in sorted(rows):
        r = sorted(rows[y])
        xs, ds = [p[0] for p in r], [p[1] for p in r]
        parts = []
        for lv in args.levels:
            cs = crossings(xs, ds, lv)
            inside = [x for x, d in r if d < lv]
            desc = ", ".join(f"{fmt(c, args.linear)}({k})" for c, k in cs) or ("all inside" if len(inside) == len(r) else "none")
            parts.append(f"{lv:g}: {desc}")
        print(f"y={fmt(y, args.linear)}  " + " | ".join(parts))

    if args.raster:
        print("\n## Raster scan (per-row minimum, 1-dof levels) - a set of 1D limits, not a 2D region")
        for y in sorted(rows):
            r = sorted(rows[y])
            xs = [p[0] for p in r]
            rmin = min(p[1] for p in r)
            ds = [p[1] - rmin for p in r]
            parts = []
            for lv in args.raster_levels:
                cs = [c for c, k in crossings(xs, ds, lv) if k == "up"]
                parts.append(f"{lv:g}: x < {fmt(cs[0], args.linear)}" if cs else f"{lv:g}: no upper limit in range")
            print(f"y={fmt(y, args.linear)}  row-min={rmin:.3g}  " + " | ".join(parts))

    if args.png:
        try:
            import numpy as np
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            from matplotlib.tri import Triangulation
        except ImportError:
            sys.exit("--png needs numpy and matplotlib")
        x = np.array([p[0] for p in pts])
        y = np.array([p[1] for p in pts])
        d = np.array([p[2] for p in pts])
        fig, ax = plt.subplots(figsize=(6, 5))
        tri = Triangulation(x, y)
        cf = ax.tricontourf(tri, np.clip(d, 0, max(args.levels) * 3), levels=30, cmap="viridis")
        cs = ax.tricontour(tri, d, levels=sorted(args.levels), colors=["w", "r", "k", "m"][: len(args.levels)])
        ax.clabel(cs, fmt={lv: f"{lv:g}" for lv in args.levels})
        fig.colorbar(cf, label="Δχ²")
        ax.set_xlabel(args.xlabel + ("" if args.linear else " (log10)"))
        ax.set_ylabel(args.ylabel + ("" if args.linear else " (log10)"))
        ax.set_title(args.file.split("/")[-1], fontsize=8)
        fig.tight_layout()
        fig.savefig(args.png, dpi=130)
        print(f"\nwrote {args.png}")


if __name__ == "__main__":
    main()
