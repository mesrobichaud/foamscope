"""foamscope.steady on small postProcessing trees."""

from foamscope.steady import changes, check, main

HEADER = "# Moment\n# CofR : (0 0 0)\n#\n# Time\ttotal_x\ttotal_y\ttotal_z\n"
SOLVER_INFO = "# Solver information\n# Time\tUx_initial\n1\t1\n2\t0.5\n3\t0.1\n"


def write_moment(case, values):
    """moment.dat with total_z = values at times 1, 2, ...; x is noise, y is zero."""
    path = case / "postProcessing/torque/0/moment.dat"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(HEADER + "".join(f"{i + 1}\t1e-20\t0\t{v}\n" for i, v in enumerate(values)))


def test_changes_over_window():
    columns = {"Time": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], "a": [0, 5, 8, 9, 9.5, 9.8, 9.9, 9.95, 9.98, 9.99, 10.0]}
    # window 0.2 covers t = 8, 9, 10: range 0.02 over final value 10
    assert abs(changes(columns, 0.2)["a"] - 0.002) < 1e-12


def test_too_few_rows_in_window():
    assert changes({"Time": [0, 10], "a": [1, 2]}, 0.1) == {}


def test_steady_and_not_steady(tmp_path):
    write_moment(tmp_path / "flat", [1.0] * 19 + [1.00001])  # window (last 10 %) holds t = 19 and 20
    write_moment(tmp_path / "rising", [i / 20 for i in range(20)])
    (key, column, change, steady), = check(tmp_path / "flat")
    assert (key, column, steady) == ("torque/moment", "total_z", True)
    assert abs(change - 1e-5 / 1.00001) < 1e-12
    assert check(tmp_path / "rising")[0][3] is False
    assert main([str(tmp_path / "flat")]) == 0
    assert main([str(tmp_path / "rising")]) == 1


def test_round_off_file_ignored(tmp_path):
    """A force that is zero up to round-off and solver tolerance (concentric cylinder) is not checked:
    x swings across zero at 1e-4 of the torque, y stays positive at round-off level."""
    write_moment(tmp_path, [1e-8] * 20)
    path = tmp_path / "postProcessing/torque/0/force.dat"
    path.write_text("# Force\n#\n# Time\ttotal_x\ttotal_y\ttotal_z\n"
                    + "".join(f"{i + 1}\t{(-1) ** i * 1e-12}\t{2e-15 * (i % 3)}\t0\n" for i in range(20)))
    assert [r[0] for r in check(tmp_path)] == ["torque/moment"]
    assert main([str(tmp_path)]) == 0


def test_converging_force_is_checked(tmp_path):
    """A small force that is still changing, without crossing zero, is checked."""
    write_moment(tmp_path, [1e-8] * 20)
    path = tmp_path / "postProcessing/torque/0/force.dat"
    path.write_text("# Force\n#\n# Time\ttotal_x\ttotal_y\ttotal_z\n"
                    + "".join(f"{i + 1}\t{1e-12 * (1 + i)}\t0\t0\n" for i in range(20)))
    assert check(tmp_path)[0][:2] == ("torque/force", "total_x")
    assert main([str(tmp_path)]) == 1


def test_solver_info_ignored_and_nothing_to_check(tmp_path):
    path = tmp_path / "postProcessing/residuals/0/solverInfo.dat"
    path.parent.mkdir(parents=True)
    path.write_text(SOLVER_INFO)
    assert check(tmp_path) == []
    assert main([str(tmp_path)]) == 2
