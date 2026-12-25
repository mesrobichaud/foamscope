"""
stats.py -- print one number per case: a statistic of a field over the domain,
a wall or a line, or the last value of a function object output.

    foam-stat cases/smoke U --stat max                             # largest |U| in the domain
    foam-stat . p --stat mean                                      # every case under ./cases
    foam-stat cases/rpm_sweep wallShearStress --patch rotorSide --stat max
    foam-stat cases/rpm_sweep U:r --line 0.006,0,0.003 0.006,0,0.010 --stat crossings
    foam-stat cases/rpm_sweep --dat rotorSideTorque/moment:total_z

Each case is printed on its own line as "<case><tab><value>".

FIELD is any field the case has written, optionally with a component after a
colon: x, y, z, mag, a number (index into the field's values), or the
cylindrical r, theta and axial, which are taken about --axis through the
origin. A vector or tensor without a component is reduced to its magnitude.

Means are weighted by cell volume (domain), face area (--patch) or length
(--line). crossings counts the sign changes along a line. For u_r along the
gap of a Taylor-Couette cell, it is the number of vortex boundaries between
the ends of the line. Use --zero to skip round-off around zero.
"""

import argparse
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

STATS = ("min", "max", "absmax", "mean", "crossings")
CYLINDRICAL = ("r", "theta", "axial")
COMPONENTS = ("x", "y", "z", "mag") + CYLINDRICAL


# ---------------------------------------------------------------------------
# Finding cases
# ---------------------------------------------------------------------------
def _is_case(path):
    return (path / "system" / "controlDict").is_file()


def _natural_key(path):
    """Sort 'rpm446' before 'rpm1000'."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", path.as_posix())]


def find_cases(path):
    """Cases at or below `path`, sorted by name with numbers in numeric order.

    A case is returned as is. A folder that holds a cases/ folder (a base case)
    is searched from cases/. Folders inside a case are not searched.
    """
    path = Path(path)
    if _is_case(path):
        return [path]
    root = path / "cases" if (path / "cases").is_dir() else path
    found = []
    for folder, subfolders, _ in os.walk(root):
        if _is_case(Path(folder)):
            found.append(Path(folder))
            subfolders.clear()
        else:
            subfolders.sort()
    return sorted(found, key=_natural_key)


def case_label(case, path):
    """Name to print: the case's path below the cases/ folder (or below `path`)."""
    case, path = Path(case), Path(path)
    if case == path:
        return case.resolve().name
    root = path / "cases" if (path / "cases").is_dir() else path
    return case.relative_to(root).as_posix()


# ---------------------------------------------------------------------------
# Components and statistics
# ---------------------------------------------------------------------------
def parse_field(text):
    """'U:r' -> ('U', 'r'); 'p' -> ('p', None); 'grad(U):4' -> ('grad(U)', 4)."""
    name, sep, comp = text.rpartition(":")
    if not sep:
        return text, None
    if comp.isdigit():
        return name, int(comp)
    if comp not in COMPONENTS:
        raise ValueError(f"unknown component {comp!r} in {text!r}; use one of "
                         f"{', '.join(COMPONENTS)} or an index")
    return name, comp


def parse_axis(text):
    """'y' -> (0, 1, 0); '0,0,1' -> (0, 0, 1), normalised."""
    named = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}
    axis = np.array(named[text] if text in named else [float(v) for v in text.split(",")], dtype=float)
    if axis.shape != (3,) or not np.linalg.norm(axis):
        raise ValueError(f"axis must be x, y, z or three numbers, not {text!r}")
    return axis / np.linalg.norm(axis)


def parse_point(text):
    point = [float(v) for v in text.split(",")]
    if len(point) != 3:
        raise ValueError(f"a point is three numbers separated by commas, not {text!r}")
    return point


def component(values, points, which, axis=(0, 0, 1)):
    """One value per row of `values`.

    which : None or 'mag' (magnitude), 'x'/'y'/'z' or an index, or the
        cylindrical 'r', 'theta', 'axial' about `axis` through the origin,
        which need the position of each value in `points` (shape (n, 3)).
    Scalars are returned unchanged.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        if which not in (None, "mag"):
            raise ValueError(f"component {which!r} of a scalar field")
        return values
    if which in (None, "mag"):
        return np.linalg.norm(values, axis=1)
    if which in CYLINDRICAL:
        if values.shape[1] != 3:
            raise ValueError(f"component {which!r} needs a vector field")
        axis = np.asarray(axis, dtype=float)
        axis = axis / np.linalg.norm(axis)
        if which == "axial":
            return values @ axis
        radial = np.asarray(points, dtype=float)
        radial = radial - np.outer(radial @ axis, axis)
        length = np.linalg.norm(radial, axis=1)
        if np.any(length == 0.0):
            raise ValueError("a point lies on the axis, where r and theta are undefined")
        e_r = radial / length[:, None]
        if which == "r":
            return np.einsum("ij,ij->i", values, e_r)
        return np.einsum("ij,ij->i", values, np.cross(axis, e_r))
    index = {"x": 0, "y": 1, "z": 2}.get(which, which)
    return values[:, int(index)]


def crossings(values, zero=0.0):
    """Number of sign changes in a sequence. Values with |v| <= zero are skipped."""
    values = np.asarray(values, dtype=float)
    signs = np.sign(values[np.abs(values) > zero])
    return int(np.count_nonzero(signs[1:] != signs[:-1]))


def reduce(values, stat, weights=None, distance=None, zero=0.0):
    """One statistic of `values`.

    mean uses `weights` (cell volumes, face areas) or, for a line, the trapezoid
    rule over `distance`. crossings needs values in order along a line.
    """
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        raise ValueError("no values")
    if stat == "min":
        return float(values.min())
    if stat == "max":
        return float(values.max())
    if stat == "absmax":
        return float(np.abs(values).max())
    if stat == "crossings":
        if distance is None:
            raise ValueError("crossings needs --line")
        return crossings(values, zero)
    if stat == "mean":
        if distance is not None:
            length = distance[-1] - distance[0]
            if length <= 0.0:
                return float(values.mean())
            area = np.sum(0.5 * (values[1:] + values[:-1]) * np.diff(distance))
            return float(area / length)
        return float(np.average(values, weights=weights))
    raise ValueError(f"unknown statistic {stat!r}; use one of {', '.join(STATS)}")


# ---------------------------------------------------------------------------
# Values from a mesh, a patch or a line
# ---------------------------------------------------------------------------
def _cell_field(mesh, field):
    if field not in mesh.cell_data:
        raise KeyError(f"no field {field!r}; fields: {', '.join(sorted(mesh.cell_data.keys()))}")
    return mesh.cell_data[field]


def mesh_stat(mesh, field, stat, which=None, axis=(0, 0, 1), zero=0.0):
    """Statistic of a cell field over a mesh: the internal mesh (means weighted
    by cell volume) or a patch (means weighted by face area)."""
    values = _cell_field(mesh, field)
    points = mesh.cell_centers().points if which in CYLINDRICAL else None
    values = component(values, points, which, axis)
    weights = None
    if stat == "mean":
        sizes = mesh.compute_cell_sizes(length=False, area=True, volume=True)
        volume = np.abs(sizes.cell_data["Volume"])
        weights = volume if volume.sum() > 0.0 else np.abs(sizes.cell_data["Area"])
    return reduce(values, stat, weights=weights, zero=zero)


def line_stat(mesh, start, end, field, stat, which=None, axis=(0, 0, 1), n=200, zero=0.0):
    """Statistic of a field sampled at n + 1 points along a straight line.
    Cell values are interpolated to the points; points outside the mesh are
    dropped."""
    _cell_field(mesh, field)
    line = mesh.cell_data_to_point_data().sample_over_line(start, end, resolution=n)
    valid = line.point_data["vtkValidPointMask"].astype(bool)
    if not valid.any():
        raise ValueError(f"the line {start} to {end} is outside the mesh")
    points = line.points[valid]
    distance = np.linalg.norm(points - np.asarray(start, dtype=float), axis=1)
    values = component(line.point_data[field][valid], points, which, axis)
    return reduce(values, stat, distance=distance, zero=zero)


def dat_value(case, key, column):
    """Last value of one column of a function object output, e.g.
    dat_value(case, 'rotorSideTorque/moment', 'total_z')."""
    from foamscope.monitor import find_series, read_dat

    series = find_series(case)
    if key not in series:
        raise KeyError(f"no output {key!r}; outputs: {', '.join(sorted(series)) or 'none'}")
    columns = read_dat(series[key])
    if column not in columns:
        names = [n for n in columns if n != "Time"]
        raise KeyError(f"no column {column!r} in {key}; columns: {', '.join(names)}")
    return columns[column][-1]


def case_value(case, field=None, stat="max", patch=None, line=None, axis=(0, 0, 1),
               time="latest", n=200, zero=0.0, dat=None):
    """The number foam-stat prints for one case."""
    from foamscope import post

    if dat:
        key, sep, column = dat.rpartition(":")
        if not sep:
            raise ValueError(f"--dat needs OBJECT/FILE:COLUMN, not {dat!r}")
        return dat_value(case, key, column)
    name, which = parse_field(field)
    if patch:
        mesh, _ = post.read_patch(case, patch, time)
        return mesh_stat(mesh, name, stat, which, axis, zero)
    mesh, _ = post.read_case(case, time)
    if line:
        return line_stat(mesh, line[0], line[1], name, stat, which, axis, n, zero)
    return mesh_stat(mesh, name, stat, which, axis, zero)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def _format(value):
    if isinstance(value, int):
        return str(value)
    return f"{value:.8g}" if math.isfinite(value) else str(value)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="foam-stat",
        description="Print one number per case: a statistic of a field over the domain, "
                    "a wall or a line, or the last value of a function object output.",
        epilog=__doc__.split("\n\n", 1)[1],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", help="a case, a folder of cases, or a base case folder (searched from its cases/)")
    parser.add_argument("field", nargs="?", help="field and optional component, e.g. U, U:r, p, wallShearStress:mag")
    parser.add_argument("--stat", choices=STATS, default="max", help="statistic (default max)")
    where = parser.add_mutually_exclusive_group()
    where.add_argument("--patch", help="a boundary patch, e.g. rotorSide (default: the whole domain)")
    where.add_argument("--line", nargs=2, metavar=("X0,Y0,Z0", "X1,Y1,Z1"),
                       help="a straight line between two points, in mesh units")
    where.add_argument("--dat", metavar="OBJECT/FILE:COLUMN",
                       help="last value of a function object output instead of a field, "
                            "e.g. rotorSideTorque/moment:total_z")
    parser.add_argument("--axis", default="z",
                        help="axis through the origin for r, theta and axial: x, y, z or three numbers (default z)")
    parser.add_argument("--time", default="latest", help="saved time to read (default: the latest of each case)")
    parser.add_argument("-n", type=int, default=200, help="number of segments along --line (default 200)")
    parser.add_argument("--zero", type=float, default=0.0,
                        help="for crossings, skip values with magnitude at most this (default 0)")
    parser.add_argument("--delay", type=float, default=0.75, metavar="SECONDS",
                        help="pause between printed lines (default 0.75; 0 for none)")
    args = parser.parse_args(argv)

    if bool(args.field) == bool(args.dat):
        parser.error("give a FIELD or --dat, not both")
    try:
        axis = parse_axis(args.axis)
        line = [parse_point(p) for p in args.line] if args.line else None
        if args.field:
            parse_field(args.field)
    except ValueError as err:
        parser.error(str(err))

    cases = find_cases(args.path)
    if not cases:
        print(f"no cases in {args.path}", file=sys.stderr)
        return 2

    failed = 0
    for i, case in enumerate(cases):
        if i and args.delay > 0:
            time.sleep(args.delay)
        label = case_label(case, args.path)
        try:
            value = case_value(case, args.field, args.stat, args.patch, line, axis,
                               args.time, args.n, args.zero, args.dat)
        except (KeyError, ValueError, OSError) as err:
            failed += 1
            print(f"{label}\tnan")
            print(f"{label}: {err.args[0] if err.args else err}", file=sys.stderr)
            continue
        print(f"{label}\t{_format(value)}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
