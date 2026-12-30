"""foamscope.sweep with a fake runner (no OpenFOAM, no PyFoam)."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from foamscope import sweep
from foamscope.sweep import SweepError

DEFAULTS = """// lab units
speed_rpm     200;     // bob speed
viscosity_model newtonian;
end_time_s    1;
"""
CONTROL_DICT = "application     pimpleFoam;\nendTime |-end_time_s-|;\n"
MOMENT_HEADER = "# Moment\n# Time\ttotal_x\ttotal_y\ttotal_z\n"


class FakeRunner:
    """Acts as pyFoamPrepareCase.py, mapFields and the solver. `fail` names programs that exit 1."""

    def __init__(self, fail=(), steady=True, end=True):
        self.calls, self.fail, self.steady, self.end = [], set(fail), steady, end

    def __call__(self, command, stdout=None, **kwargs):
        self.calls.append(command)
        program = command[0]
        code = 1 if program in self.fail else 0
        if program == "pyFoamPrepareCase.py":
            if not code:
                mesh = Path(command[1]) / "constant" / "polyMesh"
                mesh.mkdir(parents=True)
                (mesh / "boundary").write_text("boundary\n")
                # The rendered controlDict, for a template that sets the solver from a parameter
                solver = "simpleFoam" if "'solver':'simpleFoam'" in command[-1] else "pimpleFoam"
                (Path(command[1]) / "system").mkdir()
                (Path(command[1]) / "system" / "controlDict").write_text(f"application     {solver};\n")
            return subprocess.CompletedProcess(command, code, "prepared\n", None)
        if program == "simpleFoam":
            stdout.write("SIMPLE solution converged in 10 iterations\n")
            return subprocess.CompletedProcess(command, code, None, None)
        if program == "pimpleFoam":
            case = Path(command[command.index("-case") + 1])
            stdout.write("Time = 0.5\n\nTime = 1\n\n" + ("End\n" if self.end else ""))
            values = [1.0] * 20 if self.steady else [i / 20 for i in range(20)]
            dat = case / "postProcessing" / "torque" / "0" / "moment.dat"
            dat.parent.mkdir(parents=True)
            dat.write_text(MOMENT_HEADER + "".join(f"{i + 1}\t0\t0\t{v}\n" for i, v in enumerate(values)))
        else:
            stdout.write(f"{program} output\n")
        return subprocess.CompletedProcess(command, code, None, None)

    def programs(self):
        return [c[0] for c in self.calls]


def which(program):
    return f"/opt/bin/{program}"


@pytest.fixture
def base_case(tmp_path, monkeypatch):
    """Project (marked by .git) > annulus (base case) with base/annulus-2D and studies/rpm.cases."""
    (tmp_path / ".git").mkdir()
    base = tmp_path / "annulus"
    template = base / "base" / "annulus-2D"
    (template / "system").mkdir(parents=True)
    (template / "default.parameters").write_text(DEFAULTS)
    (template / "system" / "controlDict.template").write_text(CONTROL_DICT)
    (base / "studies").mkdir()
    (base / "studies" / "rpm.cases").write_text("// a study\nname   speed_rpm  viscosity_model\n"
                                                "r100   100        newtonian   // slow\n"
                                                "r200   2e2        quemada\n")
    (base / "studies" / "rpm.parameters").write_text("end_time_s 2;  // longer\n")
    monkeypatch.chdir(base)
    return base


def events(base_case):
    path = base_case.parent / ".foamscope" / "run-history.jsonl"
    return [(r["event"], r["case"], r["status"]) for r in map(json.loads, path.read_text().splitlines())]


def test_strip_comments():
    assert sweep.strip_comments("a 1; // x\n\n   \n// only\nb 2;  \n") == ["a 1;", "b 2;"]


def test_values_string_quotes_words_only():
    columns = ["name", "speed_rpm", "model", "dt"]
    assert sweep.values_string(columns, ["c", "100", "quemada", "-1.5e-4"]) == \
        "{'speed_rpm':100, 'model':'quemada', 'dt':-1.5e-4}"


@pytest.mark.parametrize("table, message", [
    ("case speed_rpm\nc1 100\n", "header that starts with 'name'"),
    ("name speed\nc1 100\n", "speed is not in"),
    ("name speed_rpm\nc1 100 3\n", "has 3 values, the header has 2"),
    ("name speed_rpm\nc1 100\nc1 200\n", "c1 is used twice"),
    ("name speed_rpm\n// none\n", "no cases"),
])
def test_table_errors(base_case, table, message):
    (base_case / "studies" / "rpm.cases").write_text(table)
    with pytest.raises(SweepError, match=message):
        sweep.run_study("rpm", dry_run=True, which=which)


def test_dry_run_prints_cases_and_builds_nothing(base_case, capsys):
    assert sweep.run_study("rpm", dry_run=True, which=lambda p: None) == 0
    out = capsys.readouterr().out
    assert "template base/annulus-2D, solver pimpleFoam, start from rest" in out
    assert "cases/rpm/r200: {'speed_rpm':2e2, 'viscosity_model':'quemada'}" in out
    assert not (base_case / "cases").exists()


def test_missing_programs(base_case):
    with pytest.raises(SweepError, match="mapFields not found"):
        sweep.run_study("rpm", which=lambda p: None)
    with pytest.raises(SweepError, match="pimpleFoam not found"):
        sweep.run_study("rpm", which=lambda p: None if p == "pimpleFoam" else which(p))


def test_run_builds_runs_and_logs(base_case):
    runner = FakeRunner()
    assert sweep.run_study("rpm", args="rpm", runner=runner, which=which) == 0
    assert runner.programs() == ["pyFoamPrepareCase.py", "pimpleFoam"] * 2
    assert runner.calls[0] == ["pyFoamPrepareCase.py", "cases/rpm/r100", "--clone-case=base/annulus-2D",
                               "--no-default-parameter-file",
                               "--parameter-file=base/annulus-2D/default.parameters",
                               "--parameter-file=studies/rpm.parameters",
                               "--values-string={'speed_rpm':100, 'viscosity_model':'newtonian'}"]
    case = base_case / "cases" / "rpm" / "r100"
    assert (case / "log.prepareCase").read_text() == "prepared\n"
    assert (case / "sweep.inputs").read_text() == (
        "{'speed_rpm':100, 'viscosity_model':'newtonian'}\n"
        "end_time_s 2;\nspeed_rpm 200;\nviscosity_model newtonian;\n")
    assert not (case / "NOT_STEADY").exists()
    assert events(base_case) == [("sweep-start", None, None),
                                 ("case-start", "r100", None), ("case-finish", "r100", 0),
                                 ("case-start", "r200", None), ("case-finish", "r200", 0),
                                 ("sweep-finish", None, 0)]

    # A second run skips the finished cases.
    runner = FakeRunner()
    assert sweep.run_study("rpm", runner=runner, which=which) == 0
    assert runner.calls == []


def test_changed_settings_stop_the_study(base_case):
    sweep.run_study("rpm", runner=FakeRunner(), which=which)
    (base_case / "studies" / "rpm.parameters").write_text("end_time_s 3;\n")
    with pytest.raises(SweepError, match="built with other settings"):
        sweep.run_study("rpm", runner=FakeRunner(), which=which)
    assert events(base_case)[-1] == ("sweep-finish", None, 1)


def test_entries_parses_parameter_files():
    text = ('/* block\ncomment */ a 1; // x\nb  "two words" ;\n#include "../shared.parameters"\n'
            "c (1 2\n 3);\nd { e 1; f (2 3); }\ng;\n")
    assert sweep.entries(text) == [("a", "1"), ("b", '"two words"'), ("#include", "../shared.parameters"),
                                   ("c", "(1 2 3)"), ("d", "{ e 1; f (2 3); }"), ("g", "")]
    with pytest.raises(SweepError, match="not supported"):
        sweep.entries("#includeEtc \"x\"\n")
    with pytest.raises(SweepError, match="not closed"):
        sweep.entries("a 1")


def test_include_is_read_and_its_changes_count(base_case):
    shared = base_case.parent / "design.parameters"
    shared.write_text("Ri_mm 5.725;\nspeed_rpm 100;\n")
    defaults = base_case / "base" / "annulus-2D" / "default.parameters"
    defaults.write_text('#include "../../../design.parameters"\n' + DEFAULTS)     # speed_rpm 200 overrides
    (base_case / "studies" / "rpm.cases").write_text("name Ri_mm\nr1 5.8\n")      # a name from the include
    sweep.run_study("rpm", runner=FakeRunner(), which=which)
    case = base_case / "cases" / "rpm" / "r1"
    assert (case / "sweep.inputs").read_text() == (
        "{'Ri_mm':5.8}\nRi_mm 5.725;\nend_time_s 2;\nspeed_rpm 200;\nviscosity_model newtonian;\n")
    # Moving a value between files without changing it: the case still counts as built with these settings.
    shared.write_text("Ri_mm 5.725;\nspeed_rpm 200;\n")
    defaults.write_text('#include "../../../design.parameters"\nviscosity_model newtonian;\nend_time_s 1;\n')
    assert sweep.run_study("rpm", runner=FakeRunner(), which=which) == 0
    # Changing a value in the included file stops the study (Ri_mm is a column: speed_rpm).
    shared.write_text("Ri_mm 5.725;\nspeed_rpm 250;\n")
    with pytest.raises(SweepError, match="built with other settings"):
        sweep.run_study("rpm", runner=FakeRunner(), which=which)
    shared.unlink()
    with pytest.raises(SweepError, match="does not exist"):
        sweep.run_study("rpm", dry_run=True, which=which)


def test_added_parameter_is_not_a_change(base_case):
    sweep.run_study("rpm", runner=FakeRunner(), which=which)
    defaults = base_case / "base" / "annulus-2D" / "default.parameters"
    defaults.write_text(DEFAULTS + "fill_volume_uL 500;\n")
    runner = FakeRunner()
    assert sweep.run_study("rpm", runner=runner, which=which) == 0
    assert runner.calls == []
    # Rebuilt with fill_volume_uL in its sweep.inputs, then the template drops it again.
    for case in (base_case / "cases" / "rpm").iterdir():
        shutil.rmtree(case)
    sweep.run_study("rpm", runner=FakeRunner(), which=which)
    # A parameter the kept file has and the template no longer has is a change.
    defaults.write_text(DEFAULTS)
    with pytest.raises(SweepError, match="built with other settings"):
        sweep.run_study("rpm", runner=FakeRunner(), which=which)


def test_default_overridden_by_the_row_is_not_compared(base_case):
    """speed_rpm is a column of rpm.cases, so a new default speed does not change any case."""
    sweep.run_study("rpm", runner=FakeRunner(), which=which)
    defaults = base_case / "base" / "annulus-2D" / "default.parameters"
    defaults.write_text(DEFAULTS.replace("speed_rpm     200", "speed_rpm     300"))
    runner = FakeRunner()
    assert sweep.run_study("rpm", runner=runner, which=which) == 0
    assert runner.calls == []
    defaults.write_text(DEFAULTS.replace("newtonian", "quemada"))      # also a column: not compared
    assert sweep.run_study("rpm", runner=FakeRunner(), which=which) == 0


def test_old_inputs_files_still_match(base_case):
    """sweep.inputs written before the parameters were resolved: study parameters, then the defaults text."""
    sweep.run_study("rpm", runner=FakeRunner(), which=which)
    for name, values in (("r100", "{'speed_rpm':100, 'viscosity_model':'newtonian'}"),
                         ("r200", "{'speed_rpm':2e2, 'viscosity_model':'quemada'}")):
        (base_case / "cases" / "rpm" / name / "sweep.inputs").write_text(
            f"{values}\nend_time_s 2;\nspeed_rpm     200;\nviscosity_model newtonian;\nend_time_s    1;\n")
    runner = FakeRunner()
    assert sweep.run_study("rpm", runner=runner, which=which) == 0
    assert runner.calls == []


def test_unfinished_case_stops_the_study(base_case):
    with pytest.raises(SweepError, match="did not converge or reach the end time"):
        sweep.run_study("rpm", runner=FakeRunner(end=False), which=which)
    with pytest.raises(SweepError, match="exists but did not finish"):
        sweep.run_study("rpm", runner=FakeRunner(), which=which)


@pytest.mark.parametrize("solver", ["simpleFoam", "SRFSimpleFoam"])
def test_steady_solver_needs_convergence(tmp_path, solver):
    log = tmp_path / f"log.{solver}"
    log.write_text("Time = 5000\n\nEnd\n")
    assert not sweep.finished(tmp_path, solver)
    log.write_text("SIMPLE solution converged in 812 iterations\n\nEnd\n")
    assert sweep.finished(tmp_path, solver)


def test_solver_failure(base_case):
    with pytest.raises(SweepError, match="pimpleFoam failed"):
        sweep.run_study("rpm", runner=FakeRunner(fail={"pimpleFoam"}), which=which)
    assert ("case-finish", "r100", 1) in events(base_case)


def test_not_steady_is_flagged_and_the_study_goes_on(base_case, capsys):
    runner = FakeRunner(steady=False)
    assert sweep.run_study("rpm", runner=runner, which=which) == 1
    assert runner.programs().count("pimpleFoam") == 2
    flag = base_case / "cases" / "rpm" / "r100" / "NOT_STEADY"
    assert "NOT STEADY" in flag.read_text()
    assert "2 case(s) did not reach a steady state" in capsys.readouterr().err
    assert sweep.run_study("rpm", runner=FakeRunner(), steady_check=False, which=which) == 0


def test_start_previous_maps_from_the_case_above(base_case):
    runner = FakeRunner()
    sweep.run_study("rpm", start="previous", runner=runner, which=which)
    assert runner.programs() == ["pyFoamPrepareCase.py", "pimpleFoam",
                                 "pyFoamPrepareCase.py", "mapFields", "pimpleFoam"]
    mapped = runner.calls[3]
    assert mapped[1] == str((base_case / "cases" / "rpm" / "r100").resolve())
    assert mapped[2:4] == ["-case", "cases/rpm/r200"]


def test_start_folder_maps_from_the_same_name_or_rest(base_case, capsys):
    sweep.run_study("rpm", runner=FakeRunner(), which=which)
    (base_case / "studies" / "fast.cases").write_text("name speed_rpm\nr100 150\nr300 300\n")
    runner = FakeRunner()
    sweep.run_study("fast", start="cases/rpm", runner=runner, which=which)
    assert runner.programs() == ["pyFoamPrepareCase.py", "mapFields", "pimpleFoam",
                                 "pyFoamPrepareCase.py", "pimpleFoam"]
    assert "cases/fast/r300: no finished cases/rpm/r300, starting from rest" in capsys.readouterr().out


def test_start_case_maps_every_row_from_it(base_case, capsys):
    sweep.run_study("rpm", runner=FakeRunner(), which=which)
    (base_case / "studies" / "fast.cases").write_text("name speed_rpm\na 150\nb 300\n")
    runner = FakeRunner()
    sweep.run_study("fast", start="cases/rpm/r200", runner=runner, which=which)
    maps = [c for c in runner.calls if c[0] == "mapFields"]
    source = str((base_case / "cases" / "rpm" / "r200").resolve())
    assert [c[1] for c in maps] == [source, source]
    assert "start from the case cases/rpm/r200" in capsys.readouterr().out


def test_build_only(base_case, capsys):
    runner = FakeRunner()
    assert sweep.run_study("rpm", build_only=True, runner=runner,
                           which=lambda p: None if p == "pimpleFoam" else which(p)) == 0
    assert runner.programs() == ["pyFoamPrepareCase.py"] * 2
    assert not (base_case.parent / ".foamscope" / "run-history.jsonl").exists()
    assert sweep.run_study("rpm", build_only=True, runner=FakeRunner(), which=which) == 0
    assert "cases/rpm/r100: exists, skipping" in capsys.readouterr().out
    with pytest.raises(SweepError, match="cannot be used with --start previous"):
        sweep.run_study("rpm", build_only=True, start="previous", which=which)


def test_solver_set_by_a_parameter(base_case, capsys):
    template = base_case / "base" / "annulus-2D"
    (template / "system" / "controlDict.template").write_text("application     |-solver-|;\n")
    (template / "default.parameters").write_text(DEFAULTS + "solver simpleFoam;\n")
    (base_case / "studies" / "mixed.cases").write_text("name solver\nsteady simpleFoam\nspinup pimpleFoam\n")
    runner = FakeRunner()
    assert sweep.run_study("mixed", runner=runner, steady_check=False, which=which) == 0
    assert "solver set by a parameter" in capsys.readouterr().out
    assert runner.programs() == ["pyFoamPrepareCase.py", "simpleFoam", "pyFoamPrepareCase.py", "pimpleFoam"]
    assert ("case-finish", "spinup", 0) in events(base_case)
    # Finished cases are recognised with their own solver.
    runner = FakeRunner()
    assert sweep.run_study("mixed", runner=runner, steady_check=False, which=which) == 0
    assert runner.calls == []
    # The solver of each case is checked before it runs.
    (base_case / "studies" / "more.cases").write_text("name solver\ns2 pimpleFoam\n")
    with pytest.raises(SweepError, match="pimpleFoam not found"):
        sweep.run_study("more", runner=FakeRunner(), which=lambda p: None if p == "pimpleFoam" else which(p))


def test_template_choice(base_case):
    (base_case / "base" / "other").mkdir()
    with pytest.raises(SweepError, match="more than one template"):
        sweep.run_study("rpm", dry_run=True)
    assert sweep.run_study("rpm", base="base/annulus-2D", dry_run=True) == 0


def test_main_reports_errors(base_case, capsys):
    assert sweep.main(["nostudy"]) == 1
    assert "foam-sweep: studies/nostudy.cases not found" in capsys.readouterr().err
