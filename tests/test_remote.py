"""foamscope.remote with a fake ssh and rsync (no server, no OpenFOAM)."""

import json
import subprocess

import pytest

from foamscope import history, remote
from foamscope.remote import RemoteError

CONTROL_DICT = """FoamFile { version 2.0; format ascii; class dictionary; object controlDict; }
application     pimpleFoam;
startTime       0;
endTime         2;
"""

LOG = """Time = 0.5

Courant Number mean: 0.1 max: 0.9
ExecutionTime = 5 s  ClockTime = 10 s

Time = 1

ExecutionTime = 10 s  ClockTime = 20 s
"""


class FakeRunner:
    """Records every command. `replies` maps a text found in the command to (exit status, stdout)."""

    def __init__(self, replies=None):
        self.calls, self.replies = [], replies or {}

    def __call__(self, command, input=None, **kwargs):
        self.calls.append((command, input))
        text = " ".join(command)
        for key, (code, out) in self.replies.items():
            if key in text:
                return subprocess.CompletedProcess(command, code, out, "")
        return subprocess.CompletedProcess(command, 0, "", "")

    def commands(self, program):
        return [c for c, _ in self.calls if c[0] == program]


def make_case(tmp_path, subdomains=None):
    """Project (marked by .git) > simulations/annulus (base case) > cases/sweep/c1 (case)."""
    (tmp_path / ".git").mkdir(parents=True)
    case = tmp_path / "simulations" / "annulus" / "cases" / "sweep" / "c1"
    (case / "system").mkdir(parents=True)
    (case / "system" / "controlDict").write_text(CONTROL_DICT)
    if subdomains:
        (case / "system" / "decomposeParDict").write_text(f"numberOfSubdomains {subdomains};\n")
    return case


def config(**kw):
    cfg = dict(remote.DEFAULTS, host="xeon", env="source /opt/openfoam/etc/bashrc")
    cfg.update(kw)
    return cfg


def test_paths_and_identity(tmp_path):
    case = make_case(tmp_path)
    path = remote.remote_path(case, config())
    assert str(path) == f"foamscope-runs/{tmp_path.name}/simulations/annulus/cases/sweep/c1"
    assert "." not in remote.session_name(path) and remote.session_name(path).startswith("foam-")
    base, study, name = remote.case_identity(case)
    assert (base, study, name) == ((tmp_path / "simulations" / "annulus").resolve(), "sweep", "c1")
    assert remote.solver_name(case) == "pimpleFoam"
    assert remote.end_time(case) == 2.0


def test_config_file_and_checks(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / remote.OLD_CONFIG_NAME).write_text('host = "old"\n')     # read while .foamscope/ has none
    assert remote.load_config(tmp_path)["host"] == "old"
    path = tmp_path / ".foamscope" / remote.CONFIG_NAME
    path.parent.mkdir()
    path.write_text('host = "xeon"\nnp = 20\nenv = """\nsource a/etc/bashrc\n"""\n')
    cfg = remote.load_config(tmp_path, dict(np=4, host=None))
    assert cfg["host"] == "xeon" and cfg["np"] == 4 and "bashrc" in cfg["env"]
    for bad in (dict(host=None), dict(host="-oProxyCommand=x"), dict(host="a b"), dict(run_dir="a b"),
                dict(np=0)):
        with pytest.raises(RemoteError):
            remote.check_config(config(**bad))
    path.write_text('host = "xeon"\nhots = 1\n')
    with pytest.raises(RemoteError, match="unknown"):
        remote.load_config(tmp_path)


def test_run_script():
    script = remote.run_script("pimpleFoam", 4, "source x/etc/bashrc")
    assert "source x/etc/bashrc" in script
    assert "decomposePar" in script
    assert "mpirun --bind-to core -np 4 pimpleFoam -parallel > log.pimpleFoam" in script
    assert script.rstrip().endswith("finish $?")
    serial = remote.run_script("simpleFoam", 1)
    assert "mpirun" not in serial and "decomposePar" not in serial
    assert "simpleFoam > log.simpleFoam 2>&1" in serial
    assert "has-session" not in serial


def test_log_progress():
    pairs = remote.log_progress(LOG)
    assert pairs == [(0.5, 10.0), (1.0, 20.0)]
    t, fraction, left = remote.progress(pairs, 2.0)
    assert (t, fraction, left) == (1.0, 0.5, 20.0)        # 1 s of simulated time per 20 s; 1 s left
    assert remote.progress([], 2.0) is None


def test_push_refuses_existing_folder(tmp_path):
    case = make_case(tmp_path)
    fake = FakeRunner({"test -e": (0, "")})               # the folder exists on the server
    with pytest.raises(RemoteError, match="exists already"):
        remote.push(case, config(), runner=fake)
    assert not fake.commands("rsync")
    remote.push(case, config(), force=True, runner=fake)
    rsync = fake.commands("rsync")[0]
    assert "--delete" not in rsync and "BatchMode=yes" in " ".join(rsync)
    assert rsync[-1].startswith("xeon:foamscope-runs/") and rsync[-2] == f"{case}/"
    assert all(c[1:3] == ["-o", "BatchMode=yes"] for c in fake.commands("ssh"))
    assert "/dynamicCode/" in rsync                       # the server builds its own coded code


def test_run_starts_tmux_and_logs(tmp_path):
    case = make_case(tmp_path, subdomains=4)
    fake = FakeRunner({"test -e": (1, "")})               # not on the server yet: run pushes first
    state = remote.run(case, config(np=4), runner=fake)
    ssh = [c[-1] for c in fake.commands("ssh")]
    assert any(c.startswith("mkdir -p ") for c in ssh)
    assert any(c.startswith("tmux new-session -d -s foam-") for c in ssh)
    script = next(i for c, i in fake.calls if c[0] == "ssh" and c[-1].startswith("cat > "))
    assert "-np 4 pimpleFoam -parallel" in script
    assert json.loads((case / remote.STATE_NAME).read_text())["session"] == state["session"]
    records = history.read_history(tmp_path / ".foamscope" / "run-history.jsonl")
    assert records[-1]["event"] == "case-start" and records[-1]["host"] == "xeon"
    assert records[-1]["study"] == "sweep" and records[-1]["case"] == "c1"


def test_run_checks_processes(tmp_path):
    case = make_case(tmp_path, subdomains=8)
    with pytest.raises(RemoteError, match="give -np 8"):
        remote.run(case, config(np=4), runner=FakeRunner())
    with pytest.raises(RemoteError, match="decomposeParDict"):
        remote.run(make_case(tmp_path / "other"), config(np=4), runner=FakeRunner())


def test_status_and_finish_record(tmp_path):
    case = make_case(tmp_path)
    remote.run(case, config(), runner=FakeRunner({"test -e": (1, "")}))
    reply = f"stopped\n0 2026-12-24T11:00:00-05:00\n{remote.LOG_MARK}\n{LOG}"
    fake = FakeRunner({"has-session": (0, reply)})
    rows = remote.status([case], runner=fake)
    assert rows[0][2:5] == ("finished", "1", "50 %")
    remote.status([case], runner=fake)                    # a second look writes no second record
    finishes = [r for r in history.read_history(tmp_path / ".foamscope" / "run-history.jsonl")
                if r["event"] == "case-finish"]
    assert len(finishes) == 1 and finishes[0]["status"] == 0 and finishes[0]["host"] == "xeon"
    assert remote.started_cases(tmp_path) == [case]


def test_started_cases_in_start_order(tmp_path):
    """Listed by start time, not by name; the label leaves out cases/."""
    make_case(tmp_path)
    cases = tmp_path / "simulations" / "annulus" / "cases"
    times = {"sweep/e050": "2026-12-30T13:28:35-05:00", "sweep/r050": "2026-12-30T13:29:14-05:00",
             "sweep/e0065": "2026-12-30T13:29:52-05:00", "other/a": "2026-12-30T14:00:00-04:00"}
    for name, started in times.items():
        (cases / name).mkdir(parents=True)
        remote.write_state(cases / name, dict(started=started))
    (cases / "broken").mkdir()
    (cases / "broken" / remote.STATE_NAME).write_text("not json")
    found = remote.started_cases(tmp_path)
    assert [remote.short_name(c) for c in found] == ["annulus/broken", "annulus/other/a", "annulus/sweep/e050",
                                                     "annulus/sweep/r050", "annulus/sweep/e0065"]


def test_status_running_shows_time_left(tmp_path):
    case = make_case(tmp_path)
    remote.run(case, config(), runner=FakeRunner({"test -e": (1, "")}))
    fake = FakeRunner({"has-session": (0, f"running\nnone\n{remote.LOG_MARK}\n{LOG}")})
    assert remote.status([case], runner=fake)[0][2:] == ("running", "1", "50 %", "0:00:20")


def test_run_after_waits_then_logs_real_start(tmp_path):
    first = make_case(tmp_path)
    second = first.parent / "c2"
    (second / "system").mkdir(parents=True)
    (second / "system" / "controlDict").write_text(CONTROL_DICT)
    with pytest.raises(RemoteError, match="not started"):
        remote.run(second, config(), after=first, runner=FakeRunner())
    first_state = remote.run(first, config(), runner=FakeRunner({"test -e": (1, "")}))
    with pytest.raises(RemoteError, match="not on other"):
        remote.run(second, config(host="other"), after=first, runner=FakeRunner())

    fake = FakeRunner({"test -e": (1, "")})
    state = remote.run(second, config(), after=first, runner=fake)
    script = next(i for c, i in fake.calls if c[0] == "ssh" and c[-1].startswith("cat > "))
    assert f"while tmux has-session -t ={first_state['session']} " in script
    assert script.index("has-session") < script.index("pimpleFoam >")
    assert state["after"] == "annulus/sweep/c1" and state["start_logged"] is False
    path = tmp_path / ".foamscope" / "run-history.jsonl"
    assert [r["case"] for r in history.read_history(path)] == ["c1"]      # no start record while queued

    waiting = FakeRunner({"has-session": (0, f"waiting\nnone\n{remote.LOG_MARK}\n")})
    assert remote.status([second], runner=waiting)[0][2] == "waiting for annulus/sweep/c1"
    with pytest.raises(RemoteError, match="already running"):
        remote.run(second, config(), runner=waiting)

    reply = f"stopped\n0 2026-12-24T12:00:00-05:00 2026-12-24T11:00:00-05:00\n{remote.LOG_MARK}\n{LOG}"
    remote.status([second], runner=FakeRunner({"has-session": (0, reply)}))
    records = [r for r in history.read_history(path) if r["case"] == "c2"]
    assert [r["event"] for r in records] == ["case-start", "case-finish"]
    assert records[0]["time"] == "2026-12-24T11:00:00-05:00" and records[1]["wall_time_s"] == 3600


def test_pull(tmp_path):
    case = make_case(tmp_path)
    remote.run(case, config(), runner=FakeRunner({"test -e": (1, "")}))
    running = FakeRunner({"has-session": (0, f"running\nnone\n{remote.LOG_MARK}\n")})
    with pytest.raises(RemoteError, match="still running"):
        remote.pull(case, config(), runner=running)
    remote.pull(case, config(), outputs=True, runner=running)
    sources = [c[-2] for c in running.commands("rsync")]
    assert any(s.endswith("/postProcessing/") for s in sources)
    assert all("--delete" not in c for c in running.commands("rsync"))

    done = FakeRunner({"has-session": (0, f"stopped\n0 2026-12-24T11:00:00-05:00\n{remote.LOG_MARK}\n"),
                       "processor0": (0, "")})
    remote.pull(case, config(), runner=done)
    assert any("reconstructPar" in c[-1] for c in done.commands("ssh"))
    copy = done.commands("rsync")[-1]
    assert "processor*" in copy and copy[-1] == f"{case}/"
    assert "/dynamicCode/" in copy                        # nor is the server's build copied back
