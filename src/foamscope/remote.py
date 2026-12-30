"""
remote.py -- run cases on another computer over SSH.

A case is prepared on this computer as usual (pyFoamPrepareCase.py, the mesh,
and decomposePar or a decomposeParDict), copied to a server, run there in a
tmux session, and copied back:

    foam-remote push cases/tilt3d              # copy the case to the server
    foam-remote run cases/tilt3d -np 20        # start it in a tmux session; pushes first if it is not there
    foam-remote run cases/tilt2 -np 20 --after cases/tilt3d    # start when the run of cases/tilt3d has ended
    foam-remote status                        # every run started from this project
    foam-remote pull cases/tilt3d --outputs    # copy postProcessing/ and the logs back, for foam-monitor
    foam-remote pull cases/tilt3d              # reconstruct on the server, then copy the case back

The server and its OpenFOAM set-up come from .foamscope/remote.toml at the
project root (the git repository root above the case), or from the options.
A foamscope-remote.toml at the project root itself (where it was kept before)
is used if .foamscope/ has none.
Everything goes through the system's ssh and rsync, with BatchMode so that ssh
never asks for a password: the SSH set-up (keys, ~/.ssh/config, the server's
firewall) decides who can connect. This module stores no passwords or keys,
never deletes files on the server, and stops no runs.
"""

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path, PurePosixPath

from foamscope import history

CONFIG_NAME = "remote.toml"             # in .foamscope/ at the project root; machine-specific, keep it out of git
OLD_CONFIG_NAME = "foamscope-remote.toml"   # at the project root itself, where it was kept before
CONFIG_PLACE = f"{history.PROJECT_DIR}/{CONFIG_NAME}"
STATE_NAME = ".foamscope-remote.json"   # in the local case: where and how it was started
SCRIPT_NAME = "foamscope-run.sh"        # in the server's copy of the case: the run script
EXIT_NAME = "foamscope-run.exit"        # in the server's copy of the case: "<exit status> <end> <start>" at the end
WAIT_NAME = "foamscope-run.wait"        # in the server's copy of the case while it waits for another run (--after)
WAIT_SECONDS = 30                       # how often a waiting run checks whether the other run has ended
BUILD_NAME = "dynamicCode"              # coded code compiled for one machine; never copied, each one builds its own
LOG_MARK = "@@foamscope-log@@"          # separates the status lines from the log in the status reply
TAIL_LINES = 2000                       # log lines read for the progress estimate

DEFAULTS = {
    "host": None,                       # an ssh host, best an alias in ~/.ssh/config
    "run_dir": "foamscope-runs",        # folder on the server, relative to the home folder
    "env": "",                          # bash lines that set up OpenFOAM, e.g. "source .../etc/bashrc"
    "mpirun": "mpirun --bind-to core",  # parallel launcher; the solver and -np are added
    "np": 1,                            # processes
}
SSH_OPTIONS = ["-o", "BatchMode=yes"]   # fail instead of asking for a password
SAFE_PATH = re.compile(r"^[A-Za-z0-9._/+-]+$")      # server paths: no spaces or shell characters
SAFE_WORD = re.compile(r"^[A-Za-z0-9._+-]+$")
NOT_CASES = re.compile(r"^(processor\d+|[0-9][0-9.eE+-]*|constant|system|postProcessing|0\.org|dynamicCode|\..*)$")


class RemoteError(Exception):
    """A problem that stops the command; the message says what to do."""


_step_shown = False


def step(text):
    """Say what a command is doing. In a terminal each step replaces the one before; otherwise one line each."""
    global _step_shown
    if sys.stdout.isatty():
        sys.stdout.write("\r\033[K" + text)
        sys.stdout.flush()
        _step_shown = True
    else:
        print(text, flush=True)


def clear_step():
    """Remove the last step line from the terminal, before the final message or an error."""
    global _step_shown
    if _step_shown:
        sys.stdout.write("\r\033[K")
        sys.stdout.flush()
        _step_shown = False


# --- Configuration -------------------------------------------------------------------------------------------------

def load_config(folder=".", overrides=None):
    """Settings from CONFIG_PLACE at the project root of `folder`, then the overrides that are not None."""
    cfg = dict(DEFAULTS)
    path = history.project_file(folder, CONFIG_NAME, OLD_CONFIG_NAME)
    if path.exists():
        try:
            import tomllib
        except ModuleNotFoundError:     # Python 3.10
            import tomli as tomllib
        with open(path, "rb") as f:
            loaded = tomllib.load(f)
        unknown = set(loaded) - set(DEFAULTS)
        if unknown:
            raise RemoteError(f"{path}: unknown settings {sorted(unknown)}; known: {sorted(DEFAULTS)}")
        cfg.update(loaded)
    cfg.update({k: v for k, v in (overrides or {}).items() if v is not None})
    check_config(cfg)
    return cfg


def check_config(cfg):
    host = cfg["host"]
    if not host:
        raise RemoteError(f"no server: set host in {CONFIG_PLACE} at the project root, or give --host")
    if not SAFE_WORD.match(str(host).replace("@", "")) or str(host).startswith("-"):
        raise RemoteError(f"host {host!r}: use an ssh host name or alias (letters, digits, . _ + - @)")
    if not SAFE_PATH.match(str(cfg["run_dir"])):
        raise RemoteError(f"run_dir {cfg['run_dir']!r}: use letters, digits and . _ / + - only")
    if not isinstance(cfg["np"], int) or cfg["np"] < 1:
        raise RemoteError(f"np must be a whole number of at least 1; got {cfg['np']!r}")


# --- Paths and case details ----------------------------------------------------------------------------------------

def remote_path(case, cfg):
    """The case's folder on the server: run_dir/<project folder name>/<case path relative to the project root>."""
    case = Path(case).resolve()
    root = history.project_root(case)
    try:
        rel = case.relative_to(root).parts
    except ValueError:
        rel = (case.name,)
    path = PurePosixPath(cfg["run_dir"], root.name, *rel)
    if not SAFE_PATH.match(str(path)):
        raise RemoteError(f"server path {path} has spaces or shell characters; rename the folders or the case")
    return path


def session_name(path):
    """tmux session name for a server path (tmux does not allow . or : in names)."""
    return "foam-" + re.sub(r"[^A-Za-z0-9_-]+", "_", str(path))


def case_identity(case):
    """(base case folder, study or None, case name), from <base case>/cases/[<study>/]<name>."""
    case = Path(case).resolve()
    parts = case.parts
    for i in range(len(parts) - 2, -1, -1):
        if parts[i] == "cases":
            return Path(*parts[:i]), "/".join(parts[i + 1:-1]) or None, parts[-1]
    return case.parent, None, case.name


def short_name(case):
    """<base case name>/[<study>/]<name>, or the path as given if it is not in a cases/ folder."""
    resolved = Path(case).resolve()
    if "cases" not in resolved.parts[:-1]:
        return str(case)
    base, study, name = case_identity(case)
    return "/".join([base.name, *([study] if study else []), name])


def _dict_entry(path, key):
    match = re.search(rf"^\s*{key}\s+([^;\s]+)\s*;", Path(path).read_text(), re.M)
    return match.group(1) if match else None


def solver_name(case):
    """The `application` of system/controlDict."""
    solver = _dict_entry(Path(case) / "system" / "controlDict", "application")
    if not solver or not SAFE_WORD.match(solver):
        raise RemoteError(f"{case}: no usable application entry in system/controlDict")
    return solver


def end_time(case):
    """`endTime` of system/controlDict, or None."""
    try:
        return float(_dict_entry(Path(case) / "system" / "controlDict", "endTime"))
    except (OSError, TypeError, ValueError):
        return None


def subdomains(case):
    """Number of processor folders in the case, or else numberOfSubdomains of system/decomposeParDict, or None."""
    case = Path(case)
    folders = [p for p in case.glob("processor*") if p.is_dir() and p.name[9:].isdigit()]
    if folders:
        return len(folders)
    path = case / "system" / "decomposeParDict"
    value = _dict_entry(path, "numberOfSubdomains") if path.exists() else None
    return int(value) if value and value.isdigit() else None


def run_script(solver, np, env="", mpirun=DEFAULTS["mpirun"], after_session=None):
    """The bash script that runs the case on the server and writes '<exit status> <end> <start>' to EXIT_NAME.

    With after_session, it first waits, with WAIT_NAME in the case folder, until that tmux session has ended.
    """
    lines = [
        "#!/bin/bash",
        f"# Written by foamscope.remote. Runs the case in this folder; writes the exit status to {EXIT_NAME}.",
        'cd "$(dirname "$0")" || exit 1',
        f"rm -f {EXIT_NAME} {WAIT_NAME}",
    ]
    if after_session:
        target = shlex.quote("=" + after_session)
        lines += [f"echo {shlex.quote(after_session)} > {WAIT_NAME}",
                  f"while tmux has-session -t {target} 2>/dev/null; do sleep {WAIT_SECONDS}; done",
                  f"rm -f {WAIT_NAME}"]
    lines += [
        "START=$(date -Iseconds)",
        f'finish() {{ echo "$1 $(date -Iseconds) $START" > {EXIT_NAME}; exit "$1"; }}',
    ]
    if env:
        lines.append(env.strip())
    lines.append(f"command -v {solver} > /dev/null || "
                 f"{{ echo '{solver} not found: check env in {CONFIG_PLACE}' > log.{solver}; finish 127; }}")
    if np > 1:
        lines.append("[ -d processor0 ] || decomposePar > log.decomposePar 2>&1 || finish $?")
        lines.append(f"{mpirun} -np {np} {solver} -parallel > log.{solver} 2>&1")
    else:
        lines.append(f"{solver} > log.{solver} 2>&1")
    lines.append("finish $?")
    return "\n".join(lines) + "\n"


# --- Progress from a solver log ------------------------------------------------------------------------------------

def log_progress(text):
    """(simulated time, clock time in s) pairs from solver log text: each `Time =` with the next `ClockTime =`."""
    pairs, current = [], None
    for line in text.splitlines():
        if line.startswith("Time = "):
            try:
                current = float(line.split("=", 1)[1].split()[0])
            except (IndexError, ValueError):
                current = None
        elif "ClockTime = " in line and current is not None:
            match = re.search(r"ClockTime = ([0-9.eE+-]+)", line)
            if match:
                pairs.append((current, float(match.group(1))))
                current = None
    return pairs


def progress(pairs, end):
    """(latest simulated time, fraction of end, seconds left or None) from log_progress pairs, or None."""
    if not pairs:
        return None
    t, clock = pairs[-1]
    fraction = t / end if end else None
    left = None
    t0, clock0 = pairs[0]
    if end and clock > clock0 and t > t0:
        left = max(end - t, 0.0) * (clock - clock0) / (t - t0)
    return t, fraction, left


def _duration(seconds):
    if seconds is None:
        return ""
    s = int(round(seconds))
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}"


# --- ssh and rsync -------------------------------------------------------------------------------------------------

def ssh(host, command, runner=subprocess.run, input=None, check=True):
    """Run one shell command on the server."""
    result = runner(["ssh", *SSH_OPTIONS, host, command], capture_output=True, text=True, input=input)
    if check and result.returncode != 0:
        raise RemoteError(f"on {host}: {command}\n{(result.stderr or '').strip()}")
    return result


def rsync(source, target, runner=subprocess.run, options=()):
    """Copy with rsync over ssh (no --delete: nothing is removed at the target)."""
    command = ["rsync", "-a", "-e", "ssh " + " ".join(SSH_OPTIONS), *options, source, target]
    result = runner(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RemoteError(f"rsync {source} -> {target} failed:\n{(result.stderr or '').strip()}")
    return result


def _exists(host, path, runner):
    return ssh(host, f"test -e {shlex.quote(str(path))}", runner, check=False).returncode == 0


# --- State of a started case ---------------------------------------------------------------------------------------

def read_state(case):
    path = Path(case) / STATE_NAME
    return json.loads(path.read_text()) if path.exists() else None


def write_state(case, state):
    (Path(case) / STATE_NAME).write_text(json.dumps(state, indent=2) + "\n")


def _start_time(case):
    """When the case was started or queued, in seconds, for sorting; cases without a readable time come first."""
    try:
        return datetime.fromisoformat(read_state(case)["started"]).timestamp()
    except (OSError, ValueError, TypeError, KeyError):
        return float("-inf")


def started_cases(root):
    """Local case folders under `root` that hold a STATE_NAME file, in the order they were started or queued.

    A queue of runs (--after) is then listed in the order it runs.
    """
    found = []
    for folder, subfolders, files in os.walk(root):
        if STATE_NAME in files:
            found.append(Path(folder))
            subfolders[:] = []
        else:
            subfolders[:] = sorted(d for d in subfolders if not NOT_CASES.match(d))
    return sorted(found, key=_start_time)


# --- Commands ------------------------------------------------------------------------------------------------------

def push(case, cfg, force=False, runner=subprocess.run):
    """Copy the case to the server; returns its server path. Refuses an existing folder unless force."""
    case = Path(case)
    if not (case / "system" / "controlDict").exists():
        raise RemoteError(f"{case} is not an OpenFOAM case (no system/controlDict)")
    host, path = cfg["host"], remote_path(case, cfg)
    step(f"checking {host}...")
    if _exists(host, path, runner) and not force:
        raise RemoteError(f"{host}:{path} exists already. Give --force to copy over it; files there that are "
                          "not in the local case are kept.")
    ssh(host, f"mkdir -p {shlex.quote(str(path))}", runner)
    step(f"copying {short_name(case)} to {host}...")
    # dynamicCode/ holds the coded code with its SHA1 and the library built here. OpenFOAM takes source with a
    # matching SHA1 as built and skips the build, so a copy would leave the server without its own library.
    rsync(f"{case}/", f"{host}:{path}/", runner, options=["--exclude", STATE_NAME, "--exclude", f"/{BUILD_NAME}/"])
    return path


def remote_status(case, state, runner=subprocess.run):
    """dict(running, waiting, exit status, finish time, start time, log text) of a started case, from one ssh call.

    running is True while its tmux session exists, also while it waits for another run (then waiting is True too).
    The exit status and the times are None until the run has ended.
    """
    path, solver = shlex.quote(state["remote"]), state["solver"]
    command = (f"cd {path} && {{ tmux has-session -t {shlex.quote('=' + state['session'])} 2>/dev/null "
               f"&& {{ test -e {WAIT_NAME} && echo waiting || echo running; }} || echo stopped; "
               f"cat {EXIT_NAME} 2>/dev/null || echo none; echo {LOG_MARK}; "
               f"tail -n {TAIL_LINES} log.{solver} 2>/dev/null; true; }}")
    out = ssh(state["host"], command, runner).stdout
    head, _, log = out.partition(LOG_MARK + "\n")
    lines = head.splitlines() + ["", ""]
    exit_status, finished, started = None, None, None
    if lines[1] and lines[1] != "none":
        fields = lines[1].split() + [None, None]
        exit_status = int(fields[0]) if fields[0].lstrip("-").isdigit() else None
        finished, started = fields[1], fields[2]
    return dict(running=lines[0] in ("running", "waiting"), waiting=lines[0] == "waiting",
                exit_status=exit_status, finished=finished, started=started, log=log)


def _record_finish(case, state, info):
    """Write the case-finish record once, when the run has ended with an exit status.

    A run started with --after gets its case-start record here, at the time the solver started after the wait,
    so that the wall time of the finish record leaves out the wait.
    """
    if state.get("finish_logged") or info["running"] or info["exit_status"] is None:
        return
    base, study, name = case_identity(case)
    if state.get("start_logged") is False:
        history.log_event("case-start", base, study=study, case=name, solver=state["solver"],
                          time=info["started"] or state["started"], host=state["host"],
                          note=f"foam-remote, {state['np']} process{'es' if state['np'] > 1 else ''}, "
                               f"after {state.get('after')}")
        state["start_logged"] = True
    history.log_event("case-finish", base, study=study, case=name, solver=state["solver"],
                      status=info["exit_status"], time=info["finished"], host=state["host"], note="foam-remote")
    state["finish_logged"] = True
    write_state(case, state)


def run(case, cfg, after=None, runner=subprocess.run):
    """Start the case on the server in a tmux session; pushes it first if it is not there. Returns the state.

    after: a local case started with foam-remote on the same server. The run waits until that case's tmux
    session has ended (finished, failed or stopped), then starts.
    """
    case = Path(case)
    state = read_state(case)
    if state and remote_status(case, state, runner)["running"]:
        raise RemoteError(f"{case} is already running on {state['host']} (tmux session {state['session']})")
    after_state = None
    if after is not None:
        after_state = read_state(after)
        if not after_state:
            raise RemoteError(f"--after {after}: not started with foam-remote (no {STATE_NAME})")
        if after_state["host"] != cfg["host"]:
            raise RemoteError(f"--after {after} runs on {after_state['host']}, not on {cfg['host']}")
        if Path(after).resolve() == case.resolve():
            raise RemoteError("--after names the case itself")
    solver, np = solver_name(case), cfg["np"]
    if np > 1:
        n = subdomains(case)
        if n is None:
            raise RemoteError(f"{case}: -np {np} needs system/decomposeParDict (e.g. pyFoamDecompose.py . {np})")
        if n != np:
            raise RemoteError(f"{case} is set up for {n} processes (processor folders or numberOfSubdomains); "
                              f"give -np {n} or decompose it again")
    host, path = cfg["host"], remote_path(case, cfg)
    if not _exists(host, path, runner):
        push(case, cfg, runner=runner)
    step(f"{'queuing' if after_state else 'starting'} {solver} on {host}...")
    script = path / SCRIPT_NAME
    ssh(host, f"cat > {shlex.quote(str(script))}", runner,
        input=run_script(solver, np, cfg["env"], cfg["mpirun"],
                         after_session=after_state["session"] if after_state else None))
    session = session_name(path)
    started = ssh(host, f'tmux new-session -d -s {shlex.quote(session)} -c "$HOME" '
                        f"bash {shlex.quote(str(script))}", runner, check=False)
    if started.returncode != 0:
        raise RemoteError(f"could not start tmux on {host} (is it installed? sudo dnf install tmux):\n"
                          f"{(started.stderr or '').strip()}")
    state = dict(host=host, remote=str(path), session=session, solver=solver, np=np,
                 started=history.now(), finish_logged=False, start_logged=after_state is None)
    if after_state:
        state["after"] = short_name(after)
    write_state(case, state)
    if after_state is None:     # a queued run gets its start record when it ends, with the real start time
        base, study, name = case_identity(case)
        history.log_event("case-start", base, study=study, case=name, solver=solver, time=state["started"],
                          host=host, note=f"foam-remote, {np} process{'es' if np > 1 else ''}")
    return state


def status(cases, runner=subprocess.run):
    """One row per started case: (case, host, state, simulated time, progress, time left)."""
    rows = []
    for case in cases:
        label = short_name(case)
        state = read_state(case)
        if not state:
            rows.append((label, "", "not started with foam-remote", "", "", ""))
            continue
        try:
            info = remote_status(case, state, runner)
        except RemoteError as e:
            rows.append((label, state["host"], f"unreachable: {str(e).splitlines()[-1]}", "", "", ""))
            continue
        _record_finish(case, state, info)
        if info["waiting"]:
            rows.append((label, state["host"], f"waiting for {state.get('after', 'another run')}", "", "", ""))
            continue
        if info["running"]:
            text = "running"
        elif info["exit_status"] is None:
            text = "stopped, no exit status"
        else:
            text = "finished" if info["exit_status"] == 0 else f"failed, exit {info['exit_status']}"
        p = progress(log_progress(info["log"]), end_time(case))
        t, fraction, left = p if p else ("", None, None)
        rows.append((label, state["host"], text, f"{t:g}" if t != "" else "",
                     f"{100 * fraction:.0f} %" if fraction is not None else "",
                     _duration(left) if info["running"] else ""))
    return rows


def pull(case, cfg, outputs=False, force=False, runner=subprocess.run):
    """Copy results back. outputs: postProcessing/ and the logs only. Otherwise reconstruct and copy the case."""
    case = Path(case)
    state = read_state(case) or dict(host=cfg["host"], remote=str(remote_path(case, cfg)),
                                     session=session_name(remote_path(case, cfg)), solver=solver_name(case),
                                     np=cfg["np"], finish_logged=True)
    host, path = state["host"], PurePosixPath(state["remote"])
    step(f"checking {host}...")
    if not _exists(host, path, runner):
        raise RemoteError(f"{host}:{path} does not exist")
    source = f"{host}:{path}/"
    if outputs:
        step(f"copying the logs and postProcessing/ from {host}...")
        rsync(source, f"{case}/", runner, options=["--include", "log.*", "--exclude", "*"])
        if _exists(host, path / "postProcessing", runner):
            rsync(f"{host}:{path / 'postProcessing'}/", f"{case / 'postProcessing'}/", runner)
        return
    info = remote_status(case, state, runner)
    if info["running"] and not force:
        raise RemoteError(f"{case} is still running on {host}; use --outputs, or --force to copy it anyway")
    if _exists(host, path / "processor0", runner):
        step(f"reconstructing on {host} (reconstructPar -newTimes)...")
        script = f"{cfg['env'].strip()}\nreconstructPar -newTimes > log.reconstructPar 2>&1"
        done = ssh(host, f"cd {shlex.quote(str(path))} && bash -c {shlex.quote(script)}", runner, check=False)
        if done.returncode != 0:
            raise RemoteError(f"reconstructPar failed on {host}; see {path}/log.reconstructPar")
    step(f"copying {short_name(case)} from {host}...")
    rsync(source, f"{case}/", runner,
          options=["--exclude", "processor*", "--exclude", SCRIPT_NAME, "--exclude", EXIT_NAME,
                   "--exclude", WAIT_NAME, "--exclude", f"/{BUILD_NAME}/"])     # dynamicCode/: as in push
    _record_finish(case, state, info)


# --- Command line --------------------------------------------------------------------------------------------------

def _table(rows):
    header = ("case", "host", "state", "time", "done", "left")
    widths = [max(len(r[i]) for r in [header, *rows]) for i in range(len(header))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in [header, *rows])


def main(argv=None):
    ap = argparse.ArgumentParser(prog="foam-remote", description="Run OpenFOAM cases on another computer over SSH.",
                                 epilog=f"Settings: {CONFIG_PLACE} at the project root; the options override it.")
    sub = ap.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--host", help="ssh host or alias of the server")
    common.add_argument("--run-dir", help="folder on the server, relative to the home folder")
    common.add_argument("--env", help="bash lines that set up OpenFOAM on the server")
    common.add_argument("--mpirun", help="parallel launcher (default: mpirun --bind-to core)")

    p = sub.add_parser("push", parents=[common], help="copy a case to the server")
    p.add_argument("case")
    p.add_argument("--force", action="store_true", help="copy over an existing folder on the server")
    p = sub.add_parser("run", parents=[common], help="start a case on the server in a tmux session")
    p.add_argument("case")
    p.add_argument("-np", type=int, help="processes (default: np in the settings, or 1)")
    p.add_argument("--after", metavar="CASE",
                   help="start when the run of this case (started with foam-remote, same server) has ended")
    p = sub.add_parser("status", parents=[common], help="state and progress of runs started with foam-remote")
    p.add_argument("cases", nargs="*", help="cases (default: every started case in the project)")
    p = sub.add_parser("pull", parents=[common], help="copy results back from the server")
    p.add_argument("case")
    p.add_argument("--outputs", action="store_true", help="only postProcessing/ and the logs, while it runs")
    p.add_argument("--force", action="store_true", help="copy the case even though it is still running")
    args = ap.parse_args(argv)

    overrides = dict(host=args.host, run_dir=args.run_dir, env=args.env, mpirun=args.mpirun,
                     np=getattr(args, "np", None))
    try:
        if args.command == "status":
            cases = [Path(c) for c in args.cases] or started_cases(history.project_root("."))
            if not cases:
                print("no cases started with foam-remote in this project")
                return 0
            print(_table(status(cases)))
            return 0
        cfg = load_config(args.case, overrides)
        if args.command == "push":
            path = push(args.case, cfg, force=args.force)
            clear_step()
            print(f"copied {args.case} to {cfg['host']}:{path}")
        elif args.command == "run":
            state = run(args.case, cfg, after=args.after)
            clear_step()
            print(f"{'queued' if args.after else 'started'} {state['solver']} on {state['host']} ({state['np']} "
                  f"process{'es' if state['np'] > 1 else ''}), tmux session {state['session']}")
            if args.after:
                print(f"it starts when the run of {state['after']} has ended (finished, failed or stopped)")
            #print(f"watch: ssh {state['host']} tail -f {state['remote']}/log.{state['solver']}")
        elif args.command == "pull":
            pull(args.case, cfg, outputs=args.outputs, force=args.force)
            clear_step()
            print(f"copied {'the outputs of ' if args.outputs else ''}{args.case} back from {cfg['host']}")
    except RemoteError as e:
        clear_step()
        print(f"foam-remote: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
