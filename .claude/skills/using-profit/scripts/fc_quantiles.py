#!/usr/bin/env python3
"""Feldman-Cousins critical values from PROfit FC CSV files (no ROOT needed).

Usage:
  fc_quantiles.py <tag>_<out>_FC.csv [more.csv ...] [--observed DCHI2] [--gof] [--dof N]

Each CSV row is one toy universe: chi2_osc (free fit) and chi2_syst (fit with physics
pinned at the tested point). The FC statistic is dchi2 = chi2_syst - chi2_osc. Files
from `fc --gof` (every chi2_osc = -999, PROfit's "not fitted" value) are detected
automatically, or forced with --gof: the statistic is then chi2_syst itself. Negative
chi2 values (--lndet) are kept; like PROfit, every toy counts, only -999 and NaN are
skipped. Several CSVs (e.g. from grid jobs with DISTINCT seeds) are pooled. Prints
critical values at common CLs with order-statistic uncertainties, the matching Wilks
values, and with --observed the empirical p-value (fraction of toys >= observed) with
its binomial error.
Pure Python.
"""
import argparse
import csv
import math
import sys

WILKS = {  # dof -> {CL: critical value}
    1: {0.6827: 1.00, 0.90: 2.71, 0.9545: 4.00, 0.95: 3.84, 0.99: 6.63, 0.9973: 9.00},
    2: {0.6827: 2.30, 0.90: 4.61, 0.9545: 6.18, 0.95: 5.99, 0.99: 9.21, 0.9973: 11.83},
    3: {0.6827: 3.53, 0.90: 6.25, 0.9545: 8.02, 0.95: 7.81, 0.99: 11.34, 0.9973: 14.16},
}
CLS = [0.6827, 0.90, 0.95, 0.9545, 0.99, 0.9973]


NOT_FITTED = -999.0  # chi2_osc of every `fc --gof` toy (no free fit is run)


def read(paths):
    rows = []
    for p in paths:
        with open(p, newline="") as f:
            rd = csv.reader(f)
            head = [h.strip() for h in next(rd)]
            io, isy = head.index("chi2_osc"), head.index("chi2_syst")
            for row in rd:
                if not row or len(row) <= max(io, isy):
                    continue
                try:
                    rows.append((float(row[io]), float(row[isy])))
                except ValueError:
                    continue
    return rows


def statistic(rows, gof):
    """Toy statistics; skipped = rows without a usable value (-999 or NaN)."""
    vals = []
    for co, cs in rows:
        x = cs if gof else cs - co
        if cs == NOT_FITTED or (not gof and co == NOT_FITTED) or math.isnan(x):
            continue
        vals.append(x)
    return vals, len(rows) - len(vals)


def quantile(sorted_v, q):
    n = len(sorted_v)
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    return sorted_v[lo] + (pos - lo) * (sorted_v[hi] - sorted_v[lo])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--observed", type=float)
    ap.add_argument("--gof", action="store_true",
                    help="statistic = chi2_syst (auto-detected when every chi2_osc is -999)")
    ap.add_argument("--dof", type=int, default=2, help="Wilks dof to compare with (default 2)")
    args = ap.parse_args()

    rows = read(args.csv)
    gof = args.gof or (bool(rows) and all(co == NOT_FITTED for co, _ in rows))
    v, skipped = statistic(rows, gof)
    v.sort()
    n = len(v)
    if n == 0:
        sys.exit("no valid toys read")
    neg = 0 if gof else sum(1 for x in v if x < -1e-3)
    print(f"# {n} toys from {len(args.csv)} file(s); statistic = {'chi2_syst (GOF)' if gof else 'chi2_syst - chi2_osc'}"
          f"{' (auto-detected: every chi2_osc = -999)' if gof and not args.gof else ''}")
    if skipped:
        print(f"# skipped {skipped} rows with no value (chi2 = -999 or NaN)"
              f"{' - mixing --gof and FC files?' if not gof else ''}")
    if neg:
        print(f"# WARNING: {neg} toys with dchi2 < -1e-3: the free fit did worse than the pinned one "
              f"(weak global preset or multimodal fits) - consider a deeper -p")
    print(f"# mean {sum(v)/n:.3f}, median {quantile(v, 0.5):.3f}, max {v[-1]:.3f}")
    if not gof:
        print(f"{'CL':>7} {'critical':>9} {'±(68%)':>8} {'PROfit-log':>10} {'toys beyond':>11} {'Wilks ' + str(args.dof) + 'dof':>11}")
        for cl in CLS:
            beyond = n * (1 - cl)
            if beyond < 3:
                continue
            c = quantile(v, cl)
            # order-statistic interval: index cl*n ± sqrt(n cl (1-cl))
            s = math.sqrt(n * cl * (1 - cl))
            lo = quantile(v, max(0.0, cl - s / n))
            hi = quantile(v, min(1.0, cl + s / n))
            w = WILKS.get(args.dof, {}).get(cl, float("nan"))
            plog = v[min(int(cl * n), n - 1)]  # PROfit's log convention: sorted[int(q*n)]
            print(f"{cl:7.4f} {c:9.3f} {max(c - lo, hi - c):8.3f} {plog:10.3f} {beyond:11.0f} {w:11.2f}")
        print("# critical = interpolated quantile; PROfit-log = sorted[int(CL*N)] as printed in the fc log")
        print("# rule of thumb: ~100 toys beyond the critical value -> N ~ 100/(1-CL)")
    if args.observed is not None:
        k = sum(1 for x in v if x >= args.observed)
        p = k / n
        err = math.sqrt(max(p * (1 - p), 1.0 / n) / n)
        print(f"observed {args.observed:g}: p = {p:.4g} ± {err:.2g} ({k}/{n} toys >= observed)")


if __name__ == "__main__":
    main()
