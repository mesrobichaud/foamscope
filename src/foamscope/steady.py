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
the same file. The case is steady when every change is at most `tol`.

Columns that are only numerical noise are left out, such as the force on a
concentric cylinder, which is zero up to round-off and solver tolerance. A
column is noise when, over the window, it is below a millionth of the largest
value in the whole case, or it changes sign and is below a thousandth of that
value. Columns below a millionth of the largest column in their own file are
left out too, as in the monitor. For a steady solver, the window counts
iterations.

Exit status: 0 steady, 1 not steady, 2 nothing to check.
"""

import argparse
import sys

from foamscope.monitor import NOISE_RATIO, find_series, read_dat

TOL = 1e-4
WINDOW = 0.1
# A column that changes sign over the window and stays below this fraction of
# the largest value in the case is noise around zero.
ZERO_RATIO = 1e-3


def _window_start(time, window):
    """Index of the first row in the last `window` fraction of the run."""
    t_from = time[-1] - window * (time[-1] - time[0])
    return next(i for i, t in enumerate(time) if t >= t_from)


def window_peak(columns, window=WINDOW):
    """Largest magnitude of any column (Time excepted) over the window; 0 if none."""
    time = columns.get("Time")
    if not time:
        return 0.0
    first = _window_start(time, window)
    return max((abs(x) for n, v in columns.items() if n != "Time" for x in v[first:]), default=0.0)


def _is_noise(values, case_peak):
    """True if `values` (one column over the window) are noise next to `case_peak`."""
    peak = max(abs(x) for x in values)
    if peak < NOISE_RATIO * case_peak:
        return True
    return min(values) < 0.0 < max(values) and peak < ZERO_RATIO * case_peak


def changes(columns, window=WINDOW, case_peak=0.0):
    """Return {column: relative change over the last `window` of the run}.

    Columns that are noise next to `case_peak` (the largest value in the case
    over the window) are left out. Returns {} when the file has fewer than two
    rows in the window, or no column is left.
    """
    columns = dict(columns)
    time = columns.pop("Time", None)
    if not time or not columns:
        return {}
    first = _window_start(time, window)
    if len(time) - first < 2:
        return {}

    peak = {n: max(abs(x) for x in v) for n, v in columns.items()}
    top = max(peak.values())
    kept = {n: v for n, v in columns.items()
            if peak[n] >= NOISE_RATIO * top and not _is_noise(v[first:], case_peak)}
    if not kept:
        return {}
    scale = max(abs(v[-1]) for v in kept.values()) or max(peak[n] for n in kept)
    if scale == 0.0:
        return {n: 0.0 for n in kept}
    return {n: (max(v[first:]) - min(v[first:])) / scale for n, v in kept.items()}


def check(case, tol=TOL, window=WINDOW, series=None):
    """Check every function object of a case.

    Returns a list of (series, worst column, change, steady), one per series
    checked. `series` limits the check to the named ones ('object/file').
    """
    data = {}
    for key, paths in sorted(find_series(case).items()):
        if series and key not in series:
            continue
        columns = read_dat(paths)
        if any(n.endswith("_initial") for n in columns):  # solverInfo
            continue
        data[key] = columns
    case_peak = max((window_peak(c, window) for c in data.values()), default=0.0)

    results = []
    for key, columns in data.items():
        change = changes(columns, window, case_peak)
        if not change:
            continue
        worst = max(change, key=change.get)
        results.append((key, worst, change[worst], change[worst] <= tol))
    return results


def report(case, results, tol=TOL, window=WINDOW):
    """One line per result of check(), as printed by the command line."""
    return [f"{case}: {key} {column} changed by {change:.2e} over the last {window:.0%} of the run "
            f"(tolerance {tol:g}): {'steady' if steady else 'NOT STEADY'}"
            for key, column, change, steady in results]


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
    print("\n".join(report(args.case, results, args.tol, args.window)))
    return 0 if all(r[3] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
