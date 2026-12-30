"""foamscope.history on a small project folder (no OpenFOAM, no git)."""

import json

from foamscope import history
from foamscope.history import format_table, log_event, main, project_root, read_history, select


def make_project(tmp_path):
    """A project root (marked by .git) with one base case folder; returns (root, base case)."""
    (tmp_path / ".git").mkdir()
    base = tmp_path / "simulations" / "annulus"
    base.mkdir(parents=True)
    return tmp_path, base


def test_project_root_and_log_path(tmp_path):
    root, base = make_project(tmp_path)
    assert project_root(base) == root.resolve()
    assert history.log_path(base) == root.resolve() / ".foamscope" / "run-history.jsonl"
    assert history.log_path(base, tmp_path / "x.jsonl") == tmp_path / "x.jsonl"
    assert history.base_case_name(base) == "simulations/annulus"


def test_log_at_the_old_place(tmp_path):
    root, base = make_project(tmp_path)
    old = root / "run-history.jsonl"
    old.write_text("")
    assert history.log_path(base) == old.resolve()            # used while .foamscope/ has none
    log_event("case-start", base, study="s1", case="a")
    assert len(read_history(old)) == 1 and not (root / ".foamscope").exists()
    (root / ".foamscope").mkdir()
    (root / ".foamscope" / "run-history.jsonl").write_text("")
    assert history.log_path(base) == root.resolve() / ".foamscope" / "run-history.jsonl"


def test_project_root_without_git(tmp_path):
    assert project_root(tmp_path) == tmp_path.resolve()


def test_write_and_read(tmp_path):
    root, base = make_project(tmp_path)
    log_event("sweep-start", base, study="s1", solver="pimpleFoam", args="s1 --start previous",
              time="2026-12-24T10:00:00-05:00")
    log_event("case-start", base, study="s1", case="a", solver="pimpleFoam", time="2026-12-24T10:00:05-05:00")
    rec = log_event("case-finish", base, study="s1", case="a", solver="pimpleFoam", status=0,
                    time="2026-12-24T10:30:05-05:00")
    assert rec["wall_time_s"] == 1800
    assert rec["base_case"] == "simulations/annulus"
    assert set(rec) == set(history.FIELDS)

    lines = (root / ".foamscope" / "run-history.jsonl").read_text().splitlines()
    assert len(lines) == 3
    assert json.loads(lines[0])["args"] == "s1 --start previous"
    records = read_history(root / ".foamscope" / "run-history.jsonl")
    assert [r["event"] for r in records] == ["sweep-start", "case-start", "case-finish"]
    assert records[0]["wall_time_s"] is None


def test_finish_without_start_has_no_wall_time(tmp_path):
    _, base = make_project(tmp_path)
    log_event("case-start", base, study="s1", case="a", time="2026-12-24T10:00:00-05:00")
    log_event("case-finish", base, study="s1", case="a", status=1, time="2026-12-24T10:01:00-05:00")
    rec = log_event("case-finish", base, study="s1", case="a", status=0, time="2026-12-24T10:02:00-05:00")
    assert rec["wall_time_s"] is None


def test_select_and_table(tmp_path):
    root, base = make_project(tmp_path)
    other = root / "simulations" / "other"
    other.mkdir()
    log_event("case-start", base, study="s1", case="a", time="2026-12-24T10:00:00-05:00")
    log_event("case-finish", base, study="s1", case="a", status=0, time="2026-12-24T11:02:03-05:00")
    log_event("case-start", other, study="s2", case="b", time="2026-12-24T12:00:00-05:00")
    log_event("case-finish", other, study="s2", case="b", status=1, note="did not finish",
              time="2026-12-24T12:00:10-05:00")
    records = read_history(root / ".foamscope" / "run-history.jsonl")

    assert len(select(records, study="s1")) == 2
    assert len(select(records, base_case="other")) == 2
    assert len(select(records, base_case="simulations/annulus")) == 2
    assert len(select(records, base_case="nnulus")) == 0
    assert [r["case"] for r in select(records, last=1)] == ["b"]

    table = format_table(records).splitlines()
    assert table[0].split()[:3] == ["time", "base", "case"]
    assert "2026-12-24 11:02:03" in table[2] and "1:02:03" in table[2] and " ok " in table[2]
    assert "simulations/other" in table[4] and "exit 1" in table[4] and table[4].endswith("did not finish")


def test_cli(tmp_path, capsys):
    root, base = make_project(tmp_path)
    assert main(["log", "--event", "case-start", "--base-case", str(base), "--study", "s1", "--case", "a"]) == 0
    assert main(["log", "--event", "case-finish", "--base-case", str(base), "--study", "s1", "--case", "a",
                 "--status", "0"]) == 0
    capsys.readouterr()
    assert main([str(base), "--study", "s1"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 3 and "case-finish" in out[2]
    assert main([str(root), "--study", "none"]) == 0
    assert len(capsys.readouterr().out.splitlines()) == 1

    log = tmp_path / "elsewhere.jsonl"
    assert main(["log", "--event", "sweep-start", "--base-case", str(base), "--log", str(log),
                 "--args=--start previous s1", "--note", ""]) == 0
    (rec,) = read_history(log)
    assert rec["args"] == "--start previous s1" and rec["note"] is None
    assert main(["--log", str(tmp_path / "missing.jsonl")]) == 1


def test_failed_write_does_not_raise(tmp_path, capsys):
    _, base = make_project(tmp_path)
    blocked = tmp_path / "a_file"
    blocked.write_text("")
    assert log_event("case-start", base, log=blocked / "run-history.jsonl", study="s1") is None
    assert "WARNING" in capsys.readouterr().err
    assert main(["log", "--event", "case-start", "--base-case", str(base),
                 "--log", str(blocked / "run-history.jsonl")]) == 0


def test_bad_line_skipped(tmp_path, capsys):
    path = tmp_path / "run-history.jsonl"
    path.write_text('{"event": "case-start"}\nnot json\n\n{"event": "case-finish"}\n')
    assert [r["event"] for r in read_history(path)] == ["case-start", "case-finish"]
    assert "line 2" in capsys.readouterr().err
