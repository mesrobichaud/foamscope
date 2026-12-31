"""foamscope.section, post.cylindrical and the diverging colours: sections of a small annulus mesh built here."""

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402

from foamscope import post, section  # noqa: E402

pv = pytest.importorskip("pyvista")

RI, RO, H = 0.004, 0.006, 0.003
NR, NT, NZ = 4, 24, 3               # cells in r, theta (15 degrees each) and z
HALF = np.cos(np.pi / NT)           # a plane through a cell centre crosses each facet at R cos(7.5 deg)


def annulus(nz=NZ, h=H):
    """Hexahedral annulus RI < r < RO, 0 < z < h, with U = (0, 0, 1) and p = z at the cell centres."""
    r = np.linspace(RI, RO, NR + 1)
    t = np.linspace(0.0, 2 * np.pi, NT + 1)
    z = np.linspace(0.0, h, nz + 1)
    R, T, Z = np.meshgrid(r, t, z, indexing="ij")
    X, Y = R * np.cos(T), R * np.sin(T)
    X[:, -1], Y[:, -1] = X[:, 0], Y[:, 0]               # the same points at theta = 2 pi as at 0, so clean() merges them
    grid = pv.StructuredGrid(X, Y, Z).cast_to_unstructured_grid().clean()
    c = grid.cell_centers().points
    grid.cell_data["U"] = np.tile([0.0, 0.0, 1.0], (grid.n_cells, 1))
    grid.cell_data["p"] = c[:, 2]
    return grid


def test_horizontal_cut_snaps_to_a_cell_centre():
    s = section.cut(annulus(), z=0.0016)
    assert s.view == "r-theta" and s.theta is None
    assert s.z == pytest.approx(H / 2)                  # cell centres at H/6, H/2, 5H/6
    assert len(s.polygons) == NR * NT
    assert len(s.edges) == 2 * NT                       # the inner and outer walls
    assert s.area.sum() == pytest.approx(NT / 2 * np.sin(2 * np.pi / NT) * (RO**2 - RI**2))
    assert s["p"] == pytest.approx(np.full(NR * NT, H / 2))


def test_half_plane_cut_keeps_one_side():
    s = section.cut(annulus(), theta=100.0)
    assert s.view == "r-z" and s.z is None
    assert s.theta == pytest.approx(97.5)               # nearest cell-centre angle, (j + 1/2) 15 degrees
    assert len(s.polygons) == NR * NZ
    assert len(s.edges) == 2 * (NR + NZ)
    points = np.concatenate(s.polygons)
    assert points[:, 0].min() == pytest.approx(RI * HALF)
    assert points[:, 0].max() == pytest.approx(RO * HALF)
    assert (points[:, 1].min(), points[:, 1].max()) == pytest.approx((0.0, H))
    angles = np.degrees(np.arctan2(s.centres[:, 1], s.centres[:, 0]))
    assert angles == pytest.approx(np.full(NR * NZ, 97.5))
    assert s.area.sum() == pytest.approx((RO - RI) * HALF * H)


def test_points_faces_and_triangles():
    for s in (section.cut(annulus(), z=H / 2), section.cut(annulus(), theta=100.0)):
        assert len(s.faces) == len(s.polygons)
        for polygon, face in zip(s.polygons, s.faces):
            assert s.points[face] == pytest.approx(polygon)
        tri, owner = section.triangles(s)
        assert len(tri) == sum(len(f) - 2 for f in s.faces)
        a, b, c = (s.points[tri[:, i]] for i in range(3))
        area = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]))
        assert np.bincount(owner, weights=area) == pytest.approx(s.area)    # the triangles cover each polygon


def test_point_values():
    flat = section.cut(annulus(), z=H / 2)
    assert section.point_values(flat, np.full(len(flat.faces), 2.5)) == pytest.approx(np.full(len(flat.points), 2.5))
    radius = np.hypot(flat.centres[:, 0], flat.centres[:, 1])
    rings = np.linspace(RI, RO, NR + 1) * HALF               # radii of the points of the cut
    ring = np.searchsorted(rings, radius) - 1                # 0 next to the inner wall
    p = section.point_values(flat, ring.astype(float))
    r = np.hypot(flat.points[:, 0], flat.points[:, 1])
    a0, a1 = rings[1] ** 2 - rings[0] ** 2, rings[2] ** 2 - rings[1] ** 2      # area of a cell of ring 0 and 1, x NT/2
    assert p[np.isclose(r, rings[0])] == pytest.approx(0.0)                     # inner wall: ring 0 only
    assert p[np.isclose(r, rings[1])] == pytest.approx(a1 / (a0 + a1))          # area-weighted between rings 0 and 1
    assert p[np.isclose(r, rings[-1])] == pytest.approx(NR - 1.0)
    half = section.cut(annulus(), theta=100.0)
    p = section.point_values(half, np.ones(len(half.faces)))
    used = np.zeros(len(half.points), dtype=bool)
    used[np.concatenate(half.faces)] = True
    assert (p[used] == 1.0).all() and np.isnan(p[~used]).all() and (~used).any()   # the far half: no value


def test_contour_levels():
    v = np.array([-0.03, 0.4, 0.97])
    lines = section.contour_levels(v)
    assert 0.0 in lines and lines.min() >= -0.03 and lines.max() <= 0.97
    assert np.diff(lines) == pytest.approx(np.full(len(lines) - 1, 0.1))
    filled = section.contour_levels(v, filled=True)
    assert (filled[0], filled[-1]) == (-0.03, 0.97) and filled[1:-1] == pytest.approx(lines)
    assert section.contour_levels(v, 4)[1] - section.contour_levels(v, 4)[0] == pytest.approx(0.25)
    assert section.contour_levels([v, np.array([np.nan, 2.0])], filled=True)[-1] == 2.0
    assert section.contour_levels(v, vmin=-1.0, vmax=1.0, filled=True)[[0, -1]] == pytest.approx([-1.0, 1.0])
    assert section.contour_levels(v, [0.1, 0.2]) == pytest.approx([0.1, 0.2])


def test_one_cell_thick_mesh_is_cut_through_its_middle():
    s = section.cut(annulus(nz=1, h=1e-5))
    assert s.z == pytest.approx(5e-6)
    assert len(s.polygons) == NR * NT


def test_cut_errors():
    with pytest.raises(ValueError, match="not both"):
        section.cut(annulus(), z=0.001, theta=0.0)
    with pytest.raises(ValueError, match="does not cut"):
        section.cut(annulus(), z=1.0, snap=False)


def test_cylindrical_components():
    omega = 3.0
    points = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 5.0], [0.0, 0.0, 1.0]])
    vectors = np.column_stack([-omega * points[:, 1], omega * points[:, 0], [4.0, 4.0, 4.0]])   # rotation + axial
    radial, azimuthal, axial = post.cylindrical(points, vectors)
    assert radial[:2] == pytest.approx([0.0, 0.0])
    assert azimuthal[:2] == pytest.approx([omega, 2 * omega])
    assert axial == pytest.approx([4.0, 4.0, 4.0])
    assert np.isnan(radial[2]) and np.isnan(azimuthal[2])  # on the axis
    assert post.cylindrical(points, vectors, sign=-1.0)[1][:2] == pytest.approx([-omega, -2 * omega])


def test_magnify_and_in_view():
    assert section.magnify([[0.005, 0.0]], "r-theta", RO, 4.0) == pytest.approx(np.array([[0.002, 0.0]]))
    assert section.magnify([[0.0, 0.005]], "r-theta", RO, 4.0) == pytest.approx(np.array([[0.0, 0.002]]))
    assert section.magnify([[0.005, 0.001]], "r-z", RO, 4.0) == pytest.approx(np.array([[0.002, 0.001]]))
    K = 4.4                                             # drawn r' >= 0 for r >= RO (1 - 1/K) = 4.64 mm
    flat = section.cut(annulus(), z=H / 2)
    assert section.in_view(flat, RO, K).sum() == 2 * NT                # whole polygon: the two outer rings
    radial = section.cut(annulus(), theta=0.0)
    assert section.in_view(radial, RO, K).sum() == 3 * NZ             # polygon middle: three rings
    assert section.in_view(flat).all() and section.in_view(flat, RO, 1.0).all()


def test_diverging_norm_and_cmap():
    norm = post.diverging_norm(np.array([-1.0, 4.0]))
    assert (norm.vmin, norm.vcenter, norm.vmax) == (-1.0, 0.0, 4.0)
    assert post.diverging_norm(np.array([-0.01, 4.0])).vmin == pytest.approx(-0.2)   # 5 % of the longer arm
    shared = post.diverging_norm([np.array([-2.0]), np.array([np.nan, 1.0])])
    assert (shared.vmin, shared.vmax) == (-2.0, 1.0)
    assert post.diverging_norm(np.array([1.0, 2.0]), vmin=-3.0).vmin == -3.0
    zero = post.diverging_norm(np.zeros(3))
    assert (zero.vmin, zero.vmax) == pytest.approx((-0.05, 0.05))
    assert post.diverging_ticks(norm) == [-1.0, -0.5, 0.0, 2.0, 4.0]
    assert post.diverging_cmap()(0.0) == pytest.approx(to_rgba(post.DIVERGING[0]), abs=0.01)
    assert post.diverging_cmap(flip=True)(0.0) == pytest.approx(to_rgba(post.DIVERGING[-1]), abs=0.01)


def test_plot_section():
    K = 4.0
    fig, (ax_flat, ax_radial) = plt.subplots(1, 2)
    flat = section.cut(annulus(), z=H / 2)
    pc = section.plot_section(ax_flat, flat, flat["p"], R=RO, K=K)
    assert len(pc.get_paths()) == section.in_view(flat, RO, K).sum()
    assert not ax_flat.axison

    radial = section.cut(annulus(), theta=0.0)
    pc = section.plot_section(ax_radial, radial, radial["p"], R=RO, K=K)
    assert len(pc.get_paths()) == NR * NZ                # r-z draws every polygon and cuts the axes
    assert ax_radial.get_xlim()[0] >= 0.0
    ticks = ax_radial.get_xticks()
    true_r = [float(t.get_text()) for t in ax_radial.get_xticklabels()]
    assert ticks == pytest.approx([1e3 * RO - K * (1e3 * RO - r) for r in true_r])
    assert ax_radial.get_xlabel() == "r (mm)"
    plt.close(fig)


def test_plot_section_isoline_styles():
    flat = section.cut(annulus(), z=H / 2)
    x = flat.centres[:, 0] / RO                         # changes sign across the section
    fig, axes = plt.subplots(1, 4)
    labelled = section.plot_section(axes[0], flat, x, R=RO, K=4.0, style="labelled", levels=4)
    assert len(labelled.levels) > 0 and axes[0].texts   # the lines carry their values
    lines = section.plot_section(axes[1], flat, x, cmap=post.diverging_cmap(), norm=post.diverging_norm(x),
                                 style="lines")
    assert lines.get_cmap() is not None and lines.norm.vcenter == 0.0
    filled = section.plot_section(axes[2], flat, x, style="filled")
    assert filled.filled and (filled.levels[0], filled.levels[-1]) == (x.min(), x.max())
    assert filled.extend == "neither"
    clipped = section.plot_section(axes[3], flat, x, style="filled", levels=[-0.2, 0.0, 0.2], lines=False)
    assert clipped.extend == "both"
    with pytest.raises(ValueError, match="style"):
        section.plot_section(axes[0], flat, x, style="dots")
    plt.close(fig)
