"""
history.py -- keep a log of every study and case run in a project.

One file, .foamscope/run-history.jsonl at the project root, holds the runs of
every base case in the project. The project root is the git repository root
above the base case folder, or the base case folder itself if it is not in a
repository. A run-history.jsonl at the project root itself (where it was kept
before) is used if .foamscope/ has none.
Each line is one JSON record: a study sweep starting or finishing, or a case
starting or finishing.

    foam-history                                  # every record of the project around the current folder
    foam-history simulations --study rpm_sweep --last 20
    foam-history --base-case ref_wedge
    python -m foamscope.history log --event case-start --study rpm_sweep --case r100 --solver pimpleFoam

`log` is for scripts; foam-sweep writes its records directly. It is run from the base case
folder (or given --base-case) and never fails: if the record cannot be
written, it prints a warning and exits with status 0.
"""

import argparse
import json
import socket
import subprocess
import sys
from datetime import datetime
from pathlib import Path

PROJECT_DIR = ".foamscope"              # at the project root: the run history and the foam-remote settings
LOG_NAME = "run-history.jsonl"
EVENTS = ("sweep-start", "sweep-finish", "case-start", "case-finish")
FIELDS = ("time", "event", "base_case", "study", "case", "solver", "status", "wall_time_s",
          "args", "note", "host", "commit", "dirty")


def project_root(folder="."):
    """The git repository root that holds `folder`, or `folder` itself if there is none."""
    folder = Path(folder).resolve()
    for parent in (folder, *folder.parents):
        if (parent / ".git").exists():
            return parent
    return folder


def project_file(folder, name, old_name=None):
    """<project root>/.foamscope/<name>, or <project root>/<old_name> if only that one exists."""
    root = project_root(folder)
    path, old = root / PROJECT_DIR / name, root / (old_name or name)
    return old if old.exists() and not path.exists() else path


def log_path(folder=".", log=None):
    """The history file of the project that holds `folder`, or `log` if given."""
    return Path(log) if log else project_file(folder, LOG_NAME)


def base_case_name(base_case=".", root=None):
    """Path of the base case folder relative to the project root, e.g. 'simulations/ref_wedge'.

    The folder name if the base case is the project root or lies outside it.
    """
    base = Path(base_case).resolve()
    root = Path(root).resolve() if root else project_root(base)
    try:
        rel = base.relative_to(root)
    except ValueError:
        return base.name
    return rel.as_posix() if rel.parts else base.name


def _git(root, *args):
    """Output of a git command in `root`, or None if it fails."""
    try:
        out = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout if out.returncode == 0 else None


def git_state(base_case="."):
    """(short commit hash, dirty) of the repository that holds the base case; (None, None) outside git.

    Dirty means a tracked file anywhere in the repository has uncommitted
    changes, or the base case folder holds untracked files. Cases are
    gitignored, so they do not count. The history file and .foamscope/ do not count.
    """
    base = Path(base_case).resolve()
    root = project_root(base)
    commit = _git(root, "rev-parse", "--short", "HEAD")
    if commit is None:
        return None, None
    status = _git(root, "status", "--porcelain", "--untracked-files=normal")
    if status is None:
        return commit.strip(), None
    rel = base.relative_to(root)
    prefix = rel.as_posix() + "/" if rel.parts else ""
    dirty = False
    for line in status.splitlines():
        code, path = line[:2], line[3:].split(" -> ")[-1].strip('"')
        if path.rstrip("/").endswith(LOG_NAME) or path.startswith(PROJECT_DIR + "/"):
            continue
        if code != "??" or path.startswith(prefix) or prefix.startswith(path):
            dirty = True
            break
    return commit.strip(), dirty


def now():
    """Local time with its UTC offset, e.g. 2026-12-24T10:15:03-05:00."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read_history(path):
    """Every record in a history file, oldest first. Lines that are not JSON are skipped with a warning."""
    records = []
    with open(path) as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"WARNING: {path}, line {number}: not a JSON record, skipped", file=sys.stderr)
    return records


def _start_time(records, record):
    """Time of the start event that a finish event closes, or None."""
    kind = record["event"].split("-")[0]
    key = [record.get(k) for k in ("base_case", "study", "case")]
    for r in reversed(records):
        if [r.get(k) for k in ("base_case", "study", "case")] != key:
            continue
        if r.get("event") == f"{kind}-start":
            return r.get("time")
        if r.get("event") == f"{kind}-finish":
            return None
    return None


def wall_time(start, finish):
    """Seconds between two ISO-8601 times."""
    return (datetime.fromisoformat(finish) - datetime.fromisoformat(start)).total_seconds()


def log_event(event, base_case=".", log=None, study=None, case=None, solver=None, status=None,
              args=None, note=None, time=None, host=None):
    """Append one record to the project's history file and return it.

    For a finish event, the wall time is measured from the matching start
    event in the file. `host` is the computer that ran it (default: this
    one). Never raises: on any error, prints a warning and returns None.
    """
    try:
        path = log_path(base_case, log)
        commit, dirty = git_state(base_case)
        record = {
            "time": time or now(),
            "event": event,
            "base_case": base_case_name(base_case),
            "study": study,
            "case": case,
            "solver": solver,
            "status": status,
            "wall_time_s": None,
            "args": args,
            "note": note or None,
            "host": host or socket.gethostname(),
            "commit": commit,
            "dirty": dirty,
        }
        if event.endswith("-finish") and path.exists():
            start = _start_time(read_history(path), record)
            if start:
                record["wall_time_s"] = round(wall_time(start, record["time"]), 1)
        path.parent.mkdir(exist_ok=True)
        with open(path, "a") as f:
            f.write(json.dumps(record) + "\n")
        return record
    except Exception as e:  # logging must never stop a run
        print(f"WARNING: could not write to the run history: {e}", file=sys.stderr)
        return None


def select(records, base_case=None, study=None, case=None, last=None):
    """Records that match every filter given, then only the last `last` of them.

    `base_case` matches the full relative path or its final folders, so
    'ref_wedge' matches 'simulations/ref_wedge'.
    """
    def keep(r):
        b = r.get("base_case") or ""
        if base_case and not (b == base_case.rstrip("/") or b.endswith("/" + base_case.rstrip("/"))):
            return False
        return (study is None or r.get("study") == study) and (case is None or r.get("case") == case)

    out = [r for r in records if keep(r)]
    return out[-last:] if last else out


def _duration(seconds):
    if seconds is None:
        return ""
    s = int(round(seconds))
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}"


def _status(r):
    if not r.get("event", "").endswith("-finish") or r.get("status") is None:
        return ""
    return "ok" if r["status"] == 0 else f"exit {r['status']}"


def _commit(r):
    if not r.get("commit"):
        return ""
    return r["commit"] + ("*" if r.get("dirty") else "")


def format_table(records):
    """A readable table of records: one row each, with aligned columns."""
    header = ("time", "base case", "study", "case", "event", "status", "wall", "commit", "details")
    rows = []
    for r in records:
        details = r.get("note") or ""
        if r.get("event") == "sweep-start":
            details = " ".join(x for x in (r.get("solver"), r.get("args"), details) if x)
        rows.append((
            (r.get("time") or "")[:19].replace("T", " "),
            r.get("base_case") or "",
            r.get("study") or "",
            r.get("case") or "",
            r.get("event") or "",
            _status(r),
            _duration(r.get("wall_time_s")),
            _commit(r),
            details,
        ))
    widths = [max(len(row[i]) for row in [header, *rows]) for i in range(len(header))]
    lines = ["  ".join(c.ljust(w) for c, w in zip(row, widths)).rstrip() for row in [header, *rows]]
    return "\n".join(lines)


def _log_main(argv):
    ap = argparse.ArgumentParser(prog="foam-history log",
                                 description="Append one record to the project's run history.")
    ap.add_argument("--event", required=True, choices=EVENTS)
    ap.add_argument("--base-case", default=".", help="base case folder (default: .)")
    ap.add_argument("--log", metavar="PATH",
                    help=f"history file (default: {PROJECT_DIR}/{LOG_NAME} at the project root)")
    ap.add_argument("--study")
    ap.add_argument("--case")
    ap.add_argument("--solver")
    ap.add_argument("--status", type=int, help="exit status, for a finish event")
    ap.add_argument("--args", help="the options the study was run with")
    ap.add_argument("--note", help="free text")
    args = ap.parse_args(argv)
    log_event(args.event, args.base_case, args.log, study=args.study, case=args.case,
              solver=args.solver, status=args.status, args=args.args, note=args.note)
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["log"]:
        return _log_main(argv[1:])

    ap = argparse.ArgumentParser(prog="foam-history", description=__doc__.split("\n\n")[1],
                                 epilog="To write a record: foam-history log --help")
    ap.add_argument("folder", nargs="?", default=".",
                    help="any folder in the project (default: .)")
    ap.add_argument("--log", metavar="PATH",
                    help=f"history file (default: {PROJECT_DIR}/{LOG_NAME} at the project root)")
    ap.add_argument("--base-case", help="only this base case, e.g. ref_wedge")
    ap.add_argument("--study", help="only this study")
    ap.add_argument("--case", help="only this case")
    ap.add_argument("--last", type=int, metavar="N", help="only the last N records shown")
    args = ap.parse_args(argv)

    path = log_path(args.folder, args.log)
    if not path.exists():
        print(f"no run history: {path} does not exist", file=sys.stderr)
        return 1
    records = select(read_history(path), args.base_case, args.study, args.case, args.last)
    print(format_table(records))
    return 0


if __name__ == "__main__":
    sys.exit(main())
