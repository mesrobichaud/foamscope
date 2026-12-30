"""
sweep.py -- build and run every case of a study, one after the other.

Run from a base case folder, in the OpenFOAM shell with the Python
environment active:

    foam-sweep STUDY [--start rest|previous|FOLDER|CASE] [--base TEMPLATE] [--no-steady-check]
                     [--build-only] [--dry-run]

Input:
  studies/STUDY.cases       table, one case per row. The first row is the
                            header: "name", then the parameters to vary.
  studies/STUDY.parameters  settings shared by every case (optional)
Output:
  cases/STUDY/<name>

The solver is the `application` in the template's controlDict. It runs in
serial. A case is finished when a SIMPLE solver (simpleFoam, SRFSimpleFoam)
reports convergence, or when any other solver reaches its end time ("End" in
the log).

Each finished case is then checked with foamscope.steady. A case that fails
the check gets a warning and a NOT_STEADY file with the report, and is listed
at the end; the study goes on.

A finished case is skipped, so running the command again continues the study.
It stops at the first case that fails, does not finish, or already exists with
other settings. The settings of each case are kept in its sweep.inputs file:
the value of every parameter, after the template's default.parameters, the
files it includes (#include "file") and the study parameters.

The start and finish of the study and of each solver run are added to the
project's .foamscope/run-history.jsonl (foamscope.history).
"""

import argparse
import ast
import re
import shutil
import subprocess
import sys
from pathlib import Path

from foamscope import history, steady

NUMBER = re.compile(r"^[-+]?([0-9]+\.?[0-9]*|\.[0-9]+)([eE][-+]?[0-9]+)?$")
INPUTS_NAME = "sweep.inputs"
NOT_STEADY_NAME = "NOT_STEADY"
NOT_FINISHED = "did not converge or reach the end time"


class SweepError(Exception):
    """A study that cannot be built or run. The message says why."""


def strip_comments(text):
    """The lines of `text` without // comments, trailing spaces and blank lines."""
    lines = (re.sub(r"//.*", "", line).rstrip() for line in text.splitlines())
    return [line for line in lines if line]


INCLUDE = re.compile(r'#include\s+"([^"]+)"')
CLOSE = {"(": ")", "{": "}", "[": "]"}


def entries(text, source="parameters"):
    """(name, value) of each top-level entry of a parameter file, in order. `#include "file"` gives
    ("#include", "file"). A value keeps its text with each run of white space made one space, without the
    final ';'. Raises SweepError for another # directive or an unclosed entry."""
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = "\n".join(re.sub(r"//.*", "", line) for line in text.splitlines())
    found, i, n = [], 0, len(text)
    while True:
        while i < n and text[i].isspace():
            i += 1
        if i >= n:
            return found
        if text[i] == "#":
            end = text.find("\n", i)
            line = text[i:end if end >= 0 else n].strip()
            match = INCLUDE.fullmatch(line)
            if not match:
                raise SweepError(f"{source}: '{line}' is not supported (only #include \"file\")")
            found.append(("#include", match.group(1)))
            i = end if end >= 0 else n
            continue
        start = i
        while i < n and not text[i].isspace() and text[i] not in ";{":
            i += 1
        name = text[start:i]
        while i < n and text[i].isspace():
            i += 1
        start, stack, quoted = i, [], False
        subdict = i < n and text[i] == "{"            # a sub-dictionary ends at its '}', not at a ';'
        while i < n:
            c = text[i]
            if c == '"':
                quoted = not quoted
            elif quoted:
                pass
            elif c in CLOSE:
                stack.append(CLOSE[c])
            elif stack and c == stack[-1]:
                stack.pop()
                if subdict and not stack:
                    i += 1
                    break
            elif c == ";" and not stack:
                break
            i += 1
        else:
            raise SweepError(f"{source}: the entry {name} is not closed")
        found.append((name, " ".join(text[start:i].split())))
        if i < n and text[i] == ";":
            i += 1


def resolve(path, _seen=()):
    """{name: value} of a parameter file, with its #include files read in place (a path relative to the
    including file, as PyFoam reads it). An entry overrides an earlier one of the same name, as in OpenFOAM."""
    path = Path(path)
    if path.resolve() in _seen:
        raise SweepError(f"{path} includes itself")
    values = {}
    for name, value in entries(path.read_text(), path):
        if name != "#include":
            values[name] = value
            continue
        included = path.parent / value
        if not included.is_file():
            raise SweepError(f"{path}: the included file {included} does not exist")
        values.update(resolve(included, _seen + (path.resolve(),)))
    return values


def read_table(table, defaults):
    """(columns, rows) of a .cases file, checked against the parameter names in `defaults`.

    columns is the header ("name" first); each row is a list of words of the
    same length. Raises SweepError for a wrong header, an unknown parameter, a
    row of the wrong length, a name used twice, or no cases.
    """
    lines = [line.split() for line in strip_comments(Path(table).read_text())]
    if not lines or lines[0][0] != "name":
        raise SweepError(f"{table}: the first row must be a header that starts with 'name'")
    columns, rows = lines[0], lines[1:]
    known = resolve(defaults)
    for column in columns[1:]:
        # A misspelled parameter would otherwise be ignored without a message.
        if column not in known:
            raise SweepError(f"{table}: {column} is not in {defaults} or the files it includes")
    names = set()
    for row in rows:
        if len(row) != len(columns):
            raise SweepError(f"{table}: row '{' '.join(row)}' has {len(row)} values, "
                             f"the header has {len(columns)}")
        if row[0] in names:
            raise SweepError(f"{table}: the name {row[0]} is used twice")
        names.add(row[0])
    if not rows:
        raise SweepError(f"{table}: no cases")
    return columns, rows


def values_string(columns, row):
    """Python dictionary for pyFoamPrepareCase.py --values-string. Words are quoted, numbers are not."""
    items = (f"'{c}':{v if NUMBER.match(v) else repr(v)}" for c, v in zip(columns[1:], row[1:]))
    return "{" + ", ".join(items) + "}"


def find_template(base=None):
    """The case template: `base`, or the only folder in base/."""
    if base:
        return Path(base)
    templates = sorted(p for p in Path("base").iterdir() if p.is_dir())
    if not templates:
        raise SweepError("base/ holds no template")
    if len(templates) > 1:
        raise SweepError("base/ holds more than one template: choose one with --base")
    return templates[0]


APPLICATION = re.compile(r"^application\s+(\S+?)\s*;", re.M)


def solver_name(template):
    """The `application` of the template's system/controlDict(.template), or None if a parameter sets it
    (for example `application |-solver-|;`), in which case each built case gives its own (case_solver)."""
    control = Path(template) / "system" / "controlDict.template"
    if not control.is_file():
        control = control.with_suffix("")
    if not control.is_file():
        raise SweepError(f"{control} not found")
    match = APPLICATION.search(control.read_text())
    if not match:
        raise SweepError(f"no application found in {control}")
    name = match.group(1)
    return name if re.fullmatch(r"[A-Za-z]+", name) else None


def case_solver(case, solver):
    """`solver`, or if the template leaves it to a parameter (None), the application of the built case."""
    if solver:
        return solver
    control = Path(case) / "system" / "controlDict"
    match = APPLICATION.search(control.read_text()) if control.is_file() else None
    if not match:
        raise SweepError(f"{case}: no application found in {control}")
    return match.group(1)


def finished(case, solver):
    """True if the solver log of `case` shows convergence (simpleFoam, SRFSimpleFoam) or the end time."""
    log = Path(case) / f"log.{solver}"
    if not log.is_file():
        return False
    text = log.read_text(errors="replace")
    if solver in ("simpleFoam", "SRFSimpleFoam"):
        return "SIMPLE solution converged" in text
    return "End" in text.splitlines()


def case_inputs(values, parameters, defaults):
    """Everything that sets the parameters of a case, as kept in its sweep.inputs: the values string, then
    one 'name value;' line per parameter, sorted, with the value the case gets from `defaults` (and the
    files it includes) and the study `parameters`."""
    resolved = resolve(defaults)
    if Path(parameters).is_file():
        resolved.update(resolve(parameters))
    return "\n".join([values] + [f"{name} {value};" for name, value in sorted(resolved.items())])


def same_inputs(kept, inputs):
    """True if the text of a sweep.inputs file sets the same values as `inputs` (from case_inputs).

    The first line (the values string) must match, and every parameter of the kept file must have the
    same value in `inputs`, in any order. A parameter that only `inputs` has was added to the template
    after the case was built, and is not counted as a change. A parameter that the values string sets is
    not compared either: the values string overrides it, and the values strings are equal. Files written
    before the parameters were resolved list the study parameters, then default.parameters, so the first
    entry of a name wins.
    """
    def read(text):
        first, _, rest = text.strip("\n").partition("\n")
        values = {}
        for name, value in entries(rest):
            values.setdefault(name, value)
        return first.strip(), values
    try:
        (kept_first, kept_values), (first, values) = read(kept), read(inputs)
    except SweepError:
        return False
    if kept_first != first:
        return False
    try:
        overridden = set(ast.literal_eval(first))
    except (ValueError, SyntaxError, TypeError):
        overridden = set()
    return all(values.get(name) == value for name, value in kept_values.items() if name not in overridden)


def last_time(case, solver):
    """The last 'Time = ...' line of the solver log, or ''."""
    times = [line for line in (Path(case) / f"log.{solver}").read_text(errors="replace").splitlines()
             if line.startswith("Time = ")]
    return times[-1] if times else ""


def check_steady(case):
    """Run foamscope.steady on a finished case. Writes or removes NOT_STEADY; True if steady."""
    results = steady.check(case)
    flag = Path(case) / NOT_STEADY_NAME
    if results and all(r[3] for r in results):
        flag.unlink(missing_ok=True)
        return True
    lines = steady.report(case, results) or [f"{case}: no function object output to check"]
    flag.write_text("\n".join(lines) + "\n")
    print(f"WARNING: {case} did not reach a steady state:", file=sys.stderr)
    for line in lines:
        if not line.endswith(": steady"):
            print(f"    {line}", file=sys.stderr)
    return False


def _require(programs, which):
    for program, hint in programs:
        if not which(program):
            raise SweepError(f"{program} not found: {hint}")


def _run_to_log(command, log, runner):
    """Run a command with its output in the file `log`; return its exit status."""
    with open(log, "w") as f:
        return runner(command, stdout=f, stderr=subprocess.STDOUT).returncode


def run_study(study, start="rest", base=None, steady_check=True, build_only=False, dry_run=False,
              args="", runner=subprocess.run, which=shutil.which):
    """Build and run the cases of studies/<study>.cases from the current folder. Returns the exit status."""
    table = Path("studies") / f"{study}.cases"
    parameters = Path("studies") / f"{study}.parameters"
    out = Path("cases") / study

    if not Path("base").is_dir():
        raise SweepError("no base/ folder here: run from a base case folder")
    if not table.is_file():
        raise SweepError(f"{table} not found")
    if start not in ("rest", "previous") and not Path(start).is_dir():
        raise SweepError(f"--start {start}: no such folder")
    if build_only and start == "previous":
        raise SweepError("--build-only cannot be used with --start previous: the case above is not run")
    template = find_template(base)
    defaults = template / "default.parameters"
    if not defaults.is_file():
        raise SweepError(f"{defaults} not found")
    solver = solver_name(template)
    columns, rows = read_table(table, defaults)

    if not dry_run:
        _require([("mapFields", "run inside the OpenFOAM shell"),
                  ("pyFoamPrepareCase.py", "activate the Python environment that has PyFoam")], which)
        if solver and not build_only:
            _require([(solver, "run inside the OpenFOAM shell")], which)
        out.mkdir(parents=True, exist_ok=True)
    source = start
    if start not in ("rest", "previous"):
        source = f"the case {start}" if is_case(start) else f"the case of the same name in {start}"
    print(f"Study {study}: template {template}, solver {solver or 'set by a parameter'}, start from {source}"
          f"{', build only' if build_only else ''}")
    if dry_run:
        for row in rows:
            print(f"{out / row[0]}: {values_string(columns, row)}")
        return 0

    log = not build_only
    if log:
        history.log_event("sweep-start", study=study, solver=solver, args=args)
    status = 1
    try:
        status = _run_cases(study, columns, rows, out, template, defaults, parameters, solver, start,
                            steady_check, build_only, runner, which)
        return status
    except KeyboardInterrupt:
        status = 130
        raise
    finally:
        if log:
            history.log_event("sweep-finish", study=study, solver=solver, status=status)


def is_case(folder):
    """True if `folder` is an OpenFOAM case (it has system/controlDict), not a folder of cases."""
    return (Path(folder) / "system" / "controlDict").is_file()


def _source_finished(source, solver):
    try:
        return finished(source, case_solver(source, solver))
    except SweepError:
        return False


def _run_cases(study, columns, rows, out, template, defaults, parameters, template_solver, start, steady_check,
               build_only, runner, which):
    not_steady = []
    previous = None
    for row in rows:
        name = row[0]
        case = out / name
        values = values_string(columns, row)
        inputs = case_inputs(values, parameters, defaults)

        if case.is_dir() and build_only:
            print(f"{case}: exists, skipping")
            continue
        if case.is_dir():
            solver = case_solver(case, template_solver)
            if not finished(case, solver):
                raise SweepError(f"{case} exists but did not finish. Move it to the Trash and run again.")
            kept = case / INPUTS_NAME
            if not kept.is_file() or not same_inputs(kept.read_text(), inputs):
                raise SweepError(f"{case} was built with other settings (compare {kept}). "
                                 "Move it to the Trash and run again.")
            print(f"{case}: already finished, skipping")
            if steady_check and not check_steady(case):
                not_steady.append(case)
            previous = case
            continue

        print(f"{case}: building with {values}")
        # The template's default.parameters, not the case's copy: an #include path in it is relative to its
        # own folder, and the case is one folder deeper (cases/STUDY/name).
        command = ["pyFoamPrepareCase.py", str(case), f"--clone-case={template}", "--no-default-parameter-file",
                   f"--parameter-file={defaults}"]
        if parameters.is_file():
            command.append(f"--parameter-file={parameters}")
        command.append(f"--values-string={values}")
        built = runner(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if not (case / "constant" / "polyMesh" / "boundary").is_file():
            print(built.stdout or "")
            raise SweepError(f"{case}: case or mesh not created")
        (case / "log.prepareCase").write_text(built.stdout or "")
        (case / INPUTS_NAME).write_text(inputs + "\n")
        solver = case_solver(case, template_solver)

        source = None
        if start == "previous":
            source = previous
        elif start != "rest":
            source = Path(start) if is_case(start) else Path(start) / name
            if not _source_finished(source, template_solver):
                print(f"{case}: no finished {source}, starting from rest")
                source = None
        if source:
            print(f"{case}: mapping fields from {source}")
            # mapNearest copies the value of the nearest cell, which is exact between
            # identical meshes. interpolate crashed mapFields (v2606) when mapping
            # between two meshes of a mesh study.
            mapped = _run_to_log(["mapFields", str(Path(source).resolve()), "-case", str(case), "-consistent",
                                  "-sourceTime", "latestTime", "-mapMethod", "mapNearest"],
                                 case / "log.mapFields", runner)
            if mapped != 0:
                raise SweepError(f"{case}: mapFields failed, see {case}/log.mapFields")

        if build_only:
            print(f"{case}: built, not run")
            continue

        if not template_solver:
            _require([(solver, "run inside the OpenFOAM shell")], which)
        print(f"{case}: running {solver}")
        history.log_event("case-start", study=study, case=name, solver=solver)
        try:
            code = _run_to_log([solver, "-case", str(case)], case / f"log.{solver}", runner)
        except KeyboardInterrupt:
            history.log_event("case-finish", study=study, case=name, solver=solver, status=130,
                              note="interrupted")
            raise
        done = finished(case, solver)
        history.log_event("case-finish", study=study, case=name, solver=solver, status=code,
                          note=None if done else NOT_FINISHED)
        if code != 0:
            raise SweepError(f"{case}: {solver} failed, see {case}/log.{solver}")
        if not done:
            raise SweepError(f"{case}: {NOT_FINISHED}, see {case}/log.{solver}")
        print(f"{case}: finished at {last_time(case, solver)}")
        if steady_check and not check_steady(case):
            not_steady.append(case)
        previous = case

    if build_only:
        print(f"Study built, not run: {out}")
        return 0
    print(f"Study complete: {out}")
    if not_steady:
        print(f"WARNING: {len(not_steady)} case(s) did not reach a steady state (see {NOT_STEADY_NAME} in each):",
              file=sys.stderr)
        for case in not_steady:
            print(f"    {case}", file=sys.stderr)
        return 1
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(prog="foam-sweep", description=__doc__.split("\n\n")[1],
                                 epilog="Input: studies/STUDY.cases and studies/STUDY.parameters (optional). "
                                        "Output: cases/STUDY/<name>.")
    ap.add_argument("study", help="name of the study, studies/STUDY.cases")
    ap.add_argument("--start", default="rest", metavar="rest|previous|FOLDER",
                    help="where each case starts from: the template's initial fields (rest, default); "
                         "the solution of the case above it in the table (previous, same geometry only); "
                         "the case with the same name in another study, e.g. cases/rpm_sweep; "
                         "or one case for every row, e.g. cases/spinup/medium "
                         "(from rest if the source has not finished)")
    ap.add_argument("--base", metavar="TEMPLATE", help="the case template; not needed when base/ holds only one")
    ap.add_argument("--no-steady-check", action="store_true",
                    help="skip the steady-state check, for a flow that is meant to keep changing")
    ap.add_argument("--build-only", action="store_true",
                    help="build the cases (and map the --start fields) but run no solver, for cases run "
                         "elsewhere, e.g. with foam-remote. A case folder that exists already is skipped")
    ap.add_argument("--dry-run", action="store_true", help="print the cases and their parameters, and run nothing")
    args = ap.parse_args(argv)
    try:
        return run_study(args.study, start=args.start.rstrip("/") or args.start, base=args.base,
                         steady_check=not args.no_steady_check, build_only=args.build_only,
                         dry_run=args.dry_run, args=" ".join(argv))
    except SweepError as e:
        print(f"foam-sweep: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("foam-sweep: interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
