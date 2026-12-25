"""foamscope.stats: finding cases, components, statistics, and the one-line-per-case output."""

import numpy as np
import pytest
import pyvista as pv

from foamscope.stats import (case_label, component, crossings, dat_value, find_cases, line_stat,
                             main, mesh_stat, parse_field, reduce)


def make_case(path, moment_z=None):
    """A folder that counts as a case, optionally with a moment.dat whose last total_z is moment_z."""
    (path / "system").mkdir(parents=True)
    (path / "system" / "controlDict").write_text("")
    if moment_z is not None:
        out = path / "postProcessing" / "bobTorque" / "0"
        out.mkdir(parents=True)
        (out / "moment.dat").write_text(
            "# Moment\n# Time total_x total_y total_z\n"
            f"1 0 0 {moment_z / 2}\n2 0 0 {moment_z}\n")
    return path


def test_find_cases_sorts_numbers_and_searches_cases_folder(tmp_path):
    for name in ("rpm1000", "rpm446", "rpm50"):
        make_case(tmp_path / "cases" / "sweep" / name)
    make_case(tmp_path / "base" / "template")          # not under cases/: ignored
    (tmp_path / "cases" / "sweep" / "rpm446" / "constant").mkdir()

    cases = find_cases(tmp_path)
    assert [case_label(c, tmp_path) for c in cases] == ["sweep/rpm50", "sweep/rpm446", "sweep/rpm1000"]
    assert find_cases(tmp_path / "cases" / "sweep" / "rpm50") == [tmp_path / "cases" / "sweep" / "rpm50"]
    assert case_label(cases[0], cases[0]) == "rpm50"


def test_parse_field():
    assert parse_field("p") == ("p", None)
    assert parse_field("U:r") == ("U", "r")
    assert parse_field("grad(U):4") == ("grad(U)", 4)
    with pytest.raises(ValueError):
        parse_field("U:radial")


def test_cylindrical_components():
    # Points on the x and y axes, axis z. A velocity (1, 2, 3) at (2, 0, 0) is u_r 1, u_theta 2, u_axial 3.
    points = np.array([[2.0, 0, 5], [0, 3.0, -1]])
    values = np.array([[1.0, 2, 3], [-2.0, 1, 3]])
    assert component(values, points, "r") == pytest.approx([1.0, 1.0])
    assert component(values, points, "theta") == pytest.approx([2.0, 2.0])
    assert component(values, points, "axial") == pytest.approx([3.0, 3.0])
    assert component(values, points, "mag") == pytest.approx(np.linalg.norm(values, axis=1))
    # The same about the x axis: the point (0, 0, 2) has e_r = z and e_theta = x cross z = -y.
    assert component([[0, 5.0, 7]], [[1.0, 0, 2]], "theta", axis=(1, 0, 0)) == pytest.approx([-5.0])
    with pytest.raises(ValueError):
        component(values, [[0, 0, 1.0], [1.0, 0, 0]], "r")      # a point on the axis


def test_crossings_skips_values_near_zero():
    assert crossings([1, 2, -1, -3, 4]) == 2
    assert crossings([1e-9, -1e-9, 1e-9, 5, -5]) == 3
    assert crossings([1e-9, -1e-9, 1e-9, 5, -5], zero=1e-6) == 1


def test_reduce():
    values = np.array([1.0, -4.0, 3.0])
    assert reduce(values, "min") == -4.0
    assert reduce(values, "max") == 3.0
    assert reduce(values, "absmax") == 4.0
    assert reduce(values, "mean", weights=[1, 0, 1]) == pytest.approx(2.0)
    # Along a line, the mean is the trapezoid rule over distance: unevenly spaced points.
    assert reduce([0.0, 1.0, 3.0], "mean", distance=np.array([0.0, 1.0, 2.0])) == pytest.approx(1.25)
    with pytest.raises(ValueError):
        reduce(values, "crossings")


def box_mesh():
    """Unit-thick slab of 3 x 2 cells, 0 <= x <= 3 and 0 <= y <= 3: the row y < 1 has unit
    volumes, the row above volume 2. p and u_x are the x of each cell centre."""
    x = np.array([0.0, 1, 2, 3])
    y = np.array([0.0, 1, 3])
    grid = pv.RectilinearGrid(x, y, [0.0, 1]).cast_to_unstructured_grid()
    centres = grid.cell_centers().points
    grid.cell_data["p"] = centres[:, 0]
    grid.cell_data["U"] = np.column_stack([centres[:, 0], np.zeros(len(centres)), np.zeros(len(centres))])
    return grid


def test_mesh_stat_weights_the_mean_by_volume():
    mesh = box_mesh()
    keep = mesh.cell_centers().points[:, 1] < 1.0
    mesh.cell_data["p"] = np.where(keep, mesh.cell_data["p"], 10.0)
    # Volume 1 each with p = 0.5, 1.5, 2.5; volume 2 each with p = 10.
    assert mesh_stat(mesh, "p", "mean") == pytest.approx((0.5 + 1.5 + 2.5 + 2 * 30.0) / 9)
    assert mesh_stat(mesh, "U", "max", which="x") == pytest.approx(2.5)
    with pytest.raises(KeyError):
        mesh_stat(mesh, "T", "max")


def test_line_stat():
    mesh = box_mesh()
    # Point values are averages of the cells around each point. The profile along the
    # line is symmetric about x = 1.5, so its mean is the value there.
    mean = line_stat(mesh, (0.5, 0.5, 0.5), (2.5, 0.5, 0.5), "p", "mean")
    assert mean == pytest.approx(1.5)
    with pytest.raises(ValueError):
        line_stat(mesh, (5, 5, 5), (6, 6, 6), "p", "max")


def test_dat_value(tmp_path):
    case = make_case(tmp_path / "c", moment_z=-3.5e-8)
    assert dat_value(case, "bobTorque/moment", "total_z") == pytest.approx(-3.5e-8)
    with pytest.raises(KeyError):
        dat_value(case, "bobTorque/moment", "total_w")
    with pytest.raises(KeyError):
        dat_value(case, "other/force", "total_z")


def test_main_prints_one_line_per_case(tmp_path, capsys):
    make_case(tmp_path / "cases" / "a1", moment_z=1.0)
    make_case(tmp_path / "cases" / "a2", moment_z=2.5)
    make_case(tmp_path / "cases" / "a10")              # no output yet: nan, and exit status 1

    status = main([str(tmp_path), "--dat", "bobTorque/moment:total_z"])
    out, err = capsys.readouterr()
    assert out.splitlines() == ["a1\t1", "a2\t2.5", "a10\tnan"]
    assert "a10" in err
    assert status == 1
