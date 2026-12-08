#!/usr/bin/env python3
"""Summarise a PROfit log file: version, configuration, results, warnings.

Usage: summarize_log.py LOG [--all-warnings]

Works on terminal captures and --log files (any verbosity; INFO lines need -v/-w >= 3).
Pure Python, no dependencies.
"""
import re
import sys
from collections import Counter

PATTERNS = [
    ("version", re.compile(r"PROfit version (v\S+)")),
    ("command", re.compile(r"PROfit commandline input arguments\. (.*)")),
    ("metric", re.compile(r"PROfit chi2 metric: (.*)")),
    ("covariance", re.compile(r"Covariance M: (.*)")),
    ("fit region", re.compile(r"Metric fit region: (.*)")),
    ("global chi2", re.compile(r"Global Best Fit chi\^2: (\S+)")),
    ("post-fit", re.compile(r"(Post-fit chi2 = .*)")),
    ("pull pages", re.compile(r"computePostfitPulls \|\|\s+(.*whitened chi2/ndf.*)")),
    ("FC quantiles", re.compile(r"delta chi2 quantiles: (.*)")),
    ("FC data dchi2", re.compile(r"Delta chi bkg-min: (\S+)")),
    ("GOF data chi2", re.compile(r"chi \(data, physics pinned at the tested point\): (\S+)")),
    ("FC p-value", re.compile(r"((?:FC Corrected|GOF) pval after throwing .*)")),
    ("fit summary", re.compile(r"Fit summary: (.*)")),
    ("AMR", re.compile(r"(AMR done: .*)")),
    ("lower minimum", re.compile(r"(A lower global best fit was found during PROfile.*)")),
]

NOISE = re.compile(r"TCling::LoadPCM|In-memory ROOT PCM candidate")
NUM = re.compile(r"(?<![A-Za-z_])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
BANNER = re.compile(r"^[#\s=*-]*$")
NOT_WARNINGS = ("PROfit version", "commandline input arguments")
# results PROfit prints at ERROR level on purpose (so they show at -v 1)
RESULTS_AT_ERROR_LEVEL = ("AMR done", "pval after throwing", "Delta chi bkg-min", "Finished throws",
                          "All Delta Chis", "All: [", "physics pinned at the tested point")


def strip_prefix(line):
    # "<level> <func> || message"  ->  message
    return line.split("|| ", 1)[1] if "|| " in line else line


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    path = sys.argv[1]
    show_all = "--all-warnings" in sys.argv
    found = {}
    warnings, errors = Counter(), Counter()
    pcm_noise = 0
    with open(path, errors="replace") as f:
        for raw in f:
            line = raw.rstrip("\n")
            if NOISE.search(line):
                pcm_noise += 1
                continue
            msg = strip_prefix(line).strip()
            if "|| " not in line and line[:2].strip().isdigit() and not line[2:].strip():
                continue  # bare level marker (blank log line)
            for key, rx in PATTERNS:
                m = rx.search(line)
                if m:
                    vals = found.setdefault(key, [])
                    if not vals or vals[-1] != m.group(1).strip():
                        vals.append(m.group(1).strip())
            low = line.lower()
            # PROfit log lines start with the numeric level: 1 error, 2 warning, 3 info, 4 debug.
            # Lines without one (ROOT, shell) fall back to keywords.
            lvl = line[:2].strip()
            if BANNER.match(msg) or any(k in line for k in NOT_WARNINGS):
                continue
            if not lvl.isdigit():
                lvl = "1" if ("error" in low[:30] or "fatal" in low) else ("2" if "warning" in low[:30] else "")
            if lvl == "1":
                if not any(k in line for k in RESULTS_AT_ERROR_LEVEL):
                    errors[NUM.sub("#", msg)[:160]] += 1
            elif lvl == "2":
                warnings[NUM.sub("#", msg)[:160]] += 1

    print(f"== {path}")
    for key, _ in PATTERNS:
        vals = found.get(key)
        if not vals:
            continue
        if key in ("fit summary",) and len(vals) > 3:
            print(f"{key:>14}: {len(vals)} fits; last: {vals[-1][:150]}")
        elif len(vals) > 3:
            print(f"{key:>14}: {len(vals)} occurrences; first: {vals[0][:120]}; last: {vals[-1][:120]}")
        else:
            for v in vals:
                print(f"{key:>14}: {v[:200]}")
    if "global chi2" not in found:
        print("   global chi2: not found (INFO lines missing? use -v 3 or --log with -w 3)")
    print(f"== errors: {sum(errors.values())} lines ({len(errors)} distinct)")
    for msg, n in errors.most_common(None if show_all else 10):
        print(f"  [{n}x] {msg}")
    print(f"== warnings: {sum(warnings.values())} lines ({len(warnings)} distinct)")
    for msg, n in warnings.most_common(None if show_all else 12):
        print(f"  [{n}x] {msg}")
    if pcm_noise:
        print(f"(ignored {pcm_noise} TCling::LoadPCM lines: binary run without its PROfit_dict_rdict.pcm - harmless)")


if __name__ == "__main__":
    main()
