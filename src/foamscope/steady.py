"""
steady.py -- check that a finished case reached a steady state.

A transient solver such as pimpleFoam stops at its end time whether or not the
flow has stopped changing. This check reads the newest run of each function
object in postProcessing/ (solverInfo files excepted) and compares the last
part of the run with the final values:

    python -m foamscope.steady cases/<name>
    python -m foamscope.steady cases/<name> --tol 1e-5 --window 0.2 --series bobTorque/moment

For each column, the change is the range (largest minus smallest value) over
the last `window` fraction of the run, divided by the largest final value in
the same file. The case is steady when every change is at most `tol`. Columns
that are only numerical noise next to the largest one in their file are left
out, as in the monitor. For a steady solver, the window counts iterations.

Exit status: 0 steady, 1 not steady, 2 nothing to check.
"""

import argparse
import sys

from foamscope.monitor import NOISE_RATIO, find_series, read_dat

TOL = 1e-4
WINDOW = 0.1


def changes(columns, window=WINDOW):
    """Return {column: relative change over the last `window` of the run}.

    Returns {} when the file has fewer than two rows in the window.
    """
    columns = dict(columns)
    time = columns.pop("Time", None)
    if not time or not columns:
        return {}
    t_end = time[-1]
    t_from = t_end - window * (t_end - time[0])
    first = next(i for i, t in enumerate(time) if t >= t_from)
    if len(time) - first < 2:
        return {}

    peak = {n: max(abs(x) for x in v) for n, v in columns.items()}
    top = max(peak.values())
    if top == 0.0:
        return {n: 0.0 for n in columns}
    kept = {n: v for n, v in columns.items() if peak[n] >= NOISE_RATIO * top}
    scale = max(abs(v[-1]) for v in kept.values()) or top
    return {n: (max(v[first:]) - min(v[first:])) / scale for n, v in kept.items()}


def check(case, tol=TOL, window=WINDOW, series=None):
    """Check every function object of a case.

    Returns a list of (series, worst column, change, steady), one per series
    checked. `series` limits the check to the named ones ('object/file').
    """
    results = []
    for key, paths in sorted(find_series(case).items()):
        if series and key not in series:
            continue
        columns = read_dat(paths)
        if any(n.endswith("_initial") for n in columns):  # solverInfo
            continue
        change = changes(columns, window)
        if not change:
            continue
        worst = max(change, key=change.get)
        results.append((key, worst, change[worst], change[worst] <= tol))
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("case", help="case folder")
    parser.add_argument("--tol", type=float, default=TOL,
                        help=f"largest relative change allowed (default {TOL:g})")
    parser.add_argument("--window", type=float, default=WINDOW,
                        help=f"fraction of the run, at its end, to compare (default {WINDOW:g})")
    parser.add_argument("--series", nargs="+", metavar="OBJECT/FILE",
                        help="check only these, e.g. bobTorque/moment (default: all)")
    args = parser.parse_args(argv)

    results = check(args.case, args.tol, args.window, args.series)
    if not results:
        print(f"{args.case}: no function object output to check", file=sys.stderr)
        return 2
    for key, column, change, steady in results:
        verdict = "steady" if steady else "NOT STEADY"
        print(f"{args.case}: {key} {column} changed by {change:.2e} over the last "
              f"{args.window:.0%} of the run (tolerance {args.tol:g}): {verdict}")
    return 0 if all(r[3] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
