"""
section.py -- plane sections of a mesh about the z axis, drawn cell by cell or as isolines.

    from foamscope import post, section

    mesh, t = post.read_case("cases/<name>")
    s = section.cut(mesh, z=7.5e-3)       # horizontal plane: an r-theta section
    s = section.cut(mesh, theta=180.0)    # half-plane from the z axis at 180 degrees: an r-z section
    s = section.cut(mesh)                 # a one-cell-thick mesh: through the middle of its z range

    u_r, u_theta, u_z = post.cylindrical(s.centres, s["U"])
    fig, ax = plt.subplots()
    pc = section.plot_section(ax, s, u_theta, cmap=post.diverging_cmap(),
                              norm=post.diverging_norm(u_theta), R=Ro, K=4)
    fig.colorbar(pc, ax=ax)
    section.plot_section(ax, s, u_theta, style="labelled", levels=8)    # isolines with their values

Each cut cell is one polygon with its own cell value, so the default figure
shows the real cells with no interpolation, as post.plot_field does for a 2D
mesh. The isoline styles average the cell values onto the points of the cut
(point_values) and split each polygon into triangles (triangles). R and K draw
the distance from the wall at radius R K times larger, so that a thin gap can
be seen.
"""

from dataclasses import dataclass

import numpy as np

from foamscope import post


@dataclass
class Section:
    """A plane section of a mesh: the cut cells as polygons, with their cell values.

    view "r-theta": a horizontal plane at height z, plane coordinates (x, y).
    view "r-z": a half-plane from the z axis at angle theta, plane coordinates (r, z).
    """
    view: str
    z: float | None             # height of an r-theta section (m)
    theta: float | None         # angle of an r-z section (degrees, 0 = +x, counter-clockwise seen from +z)
    polygons: list              # vertices of each polygon in plane coordinates, (n, 2) arrays (m)
    points: np.ndarray          # every point of the cut in plane coordinates, (p, 2) (m)
    faces: list                 # point indices of each polygon, in the order of polygons
    edges: np.ndarray           # outline of the section: edges of one polygon only, (m, 2, 2) (m)
    centres: np.ndarray         # polygon centres in the mesh coordinates, (n, 3) (m)
    area: np.ndarray            # polygon areas (m^2)
    data: dict                  # cell values of the cut cells, one row per polygon

    def __getitem__(self, name):
        return self.data[name]


def cut(mesh, z=None, theta=None, snap=True):
    """Section of a mesh by a horizontal plane or by a half-plane from the z axis.

    z : height of a horizontal plane (m), for an r-theta section
    theta : angle of a half-plane from the z axis (degrees, 0 = +x, counter-clockwise seen from +z), for an r-z
        section
    snap : move the plane to the nearest cell centre, so that it does not run along cell faces: to the height of a
        cell centre, or to the angle of a cell centre near the outer wall (radius within 1 % of the largest)

    With neither z nor theta, the mesh is cut by the horizontal plane through the middle of its z range, which is
    the section of a one-cell-thick r-theta mesh. For an r-z wedge centred on the x-z plane, give theta=0.
    """
    if z is not None and theta is not None:
        raise ValueError("give z or theta, not both")
    if theta is None:
        if z is None:
            z0 = 0.5 * (mesh.bounds[4] + mesh.bounds[5])
        else:
            z0 = float(z)
            if snap:
                c = post.cell_centres(mesh)
                z0 = float(c[np.argmin(np.abs(c[:, 2] - z0)), 2])
        plane_cut = mesh.slice(normal="z", origin=(0.0, 0.0, z0))
        d, angle = None, None
    else:
        a = np.radians(theta)
        if snap:
            c = post.cell_centres(mesh)
            r = np.hypot(c[:, 0], c[:, 1])
            outer = r > 0.99 * r.max()
            angles = np.arctan2(c[outer, 1], c[outer, 0])
            a = float(angles[np.argmin(np.abs(np.angle(np.exp(1j * (angles - a)))))])
        d = np.array([np.cos(a), np.sin(a), 0.0])
        plane_cut = mesh.slice(normal=(-np.sin(a), np.cos(a), 0.0), origin=(0.0, 0.0, 0.0))
        z0, angle = None, float(np.degrees(a))
    if plane_cut.n_cells == 0:
        raise ValueError(f"the plane does not cut the mesh (z = {z}, theta = {theta})")

    centres = np.asarray(plane_cut.cell_centers().points)
    # The plane through the axis cuts the mesh on both sides; keep the half on the side of angle theta.
    keep = np.arange(plane_cut.n_cells) if d is None else np.flatnonzero(centres @ d > 0.0)
    points = np.asarray(plane_cut.points)
    plane = points[:, :2] if d is None else np.column_stack([points @ d, points[:, 2]])
    all_faces = plane_cut.irregular_faces       # pyvista rebuilds this on every access, so read it once
    faces = [all_faces[i] for i in keep]
    sizes = plane_cut.compute_cell_sizes(length=False, area=True, volume=False)
    return Section(
        view="r-theta" if d is None else "r-z", z=z0, theta=angle,
        polygons=[plane[f] for f in faces], points=plane, faces=faces, edges=plane[_outline(faces)],
        centres=centres[keep],
        area=np.asarray(sizes.cell_data["Area"])[keep],
        data={k: np.asarray(plane_cut.cell_data[k])[keep] for k in plane_cut.cell_data.keys()})


def _outline(faces):
    """Point-index pairs of the edges that belong to one polygon only."""
    pairs = np.sort(np.concatenate([np.column_stack([f, np.roll(f, -1)]) for f in faces]), axis=1)
    unique, count = np.unique(pairs, axis=0, return_counts=True)
    return unique[count == 1]


def point_values(s, values):
    """Values given one per polygon of Section s, averaged onto its points, each polygon weighted by its area.

    Returns one value per point of s.points; NaN at points of no polygon (the far half of an r-z cut). A point on a
    wall gets the mean of the cells beside it, not the wall value."""
    values = np.asarray(values, dtype=float)
    owner = np.repeat(np.arange(len(s.faces)), [len(f) for f in s.faces])
    index = np.concatenate(s.faces)
    area = np.asarray(s.area, dtype=float)[owner]
    total = np.bincount(index, weights=area * values[owner], minlength=len(s.points))
    weight = np.bincount(index, weights=area, minlength=len(s.points))
    return np.divide(total, weight, out=np.full(len(s.points), np.nan), where=weight > 0.0)


def triangles(s):
    """Each polygon of Section s split into triangles from its first point: (t, 3) point indices into s.points, and
    the polygon of each triangle. The cut cells are convex, so the triangles cover each polygon exactly."""
    tri, owner = [], []
    for k, f in enumerate(s.faces):
        f = np.asarray(f)
        tri.append(np.column_stack([np.full(len(f) - 2, f[0]), f[1:-1], f[2:]]))
        owner.append(np.full(len(f) - 2, k))
    return np.concatenate(tri), np.concatenate(owner)


def _radius(xy, view):
    xy = np.asarray(xy, dtype=float)
    return np.hypot(xy[:, 0], xy[:, 1]) if view == "r-theta" else xy[:, 0]


def magnify(xy, view, R, K):
    """Drawn position of (n, 2) plane coordinates, with the distance from the wall at radius R drawn K times larger:
    r' = R - K (R - r). r-theta: each point moves along its radius. r-z: the first coordinate is r."""
    xy = np.asarray(xy, dtype=float)
    r = _radius(xy, view)
    r_new = R - K * (R - r)
    if view == "r-theta":
        return xy * np.divide(r_new, r, out=np.ones_like(r), where=r > 0.0)[:, None]
    return np.column_stack([r_new, xy[:, 1]])


def in_view(s, R=None, K=1.0):
    """The polygons of Section s that plot_section shows on the near side of the axis, with the same R and K.

    r-theta: the whole polygon must be drawn at r' >= 0; a polygon drawn past the axis would come out mirrored.
    r-z: the middle of the polygon must be drawn at r' >= 0, since the axes are cut at the drawn axis.
    """
    if R is None or K == 1.0:
        return np.ones(len(s.polygons), dtype=bool)
    if s.view == "r-theta":
        return np.array([(R - K * (R - _radius(p, s.view))).min() >= 0.0 for p in s.polygons])
    return np.array([(R - K * (R - _radius(p, s.view))).mean() >= 0.0 for p in s.polygons])


def contour_levels(values, levels=None, vmin=None, vmax=None, filled=False):
    """Contour levels for values, one array or a list of arrays (NaN is ignored).

    levels : a list of values, returned as it is; or the number of levels wanted (default 10): the round values
        within the range of values, about that many, so zero is a level wherever the values change sign. With
        filled, the smallest and largest value are added as the ends, so the first and last band end at the data
        and are coloured by the values in them
    vmin, vmax : replace the smallest and largest value, for example to give two figures the same levels
    """
    from matplotlib.ticker import MaxNLocator

    if levels is not None and np.ndim(levels) > 0:
        return np.asarray(levels, dtype=float)
    arrays = [np.asarray(values, dtype=float)] if np.ndim(values[0]) == 0 else values
    lo = min(np.nanmin(a) for a in arrays) if vmin is None else vmin
    hi = max(np.nanmax(a) for a in arrays) if vmax is None else vmax
    ticks = MaxNLocator(nbins=levels or 10, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi)
    ticks = np.round(ticks, 12) + 0.0           # no -0.0 or 1e-17 in place of zero
    if filled:
        return np.concatenate([[lo], ticks[(ticks > lo) & (ticks < hi)], [hi]])
    return ticks[(ticks >= lo) & (ticks <= hi)]


def _triangulation(s, values, shown, drawn):
    """matplotlib Triangulation of the shown polygons of Section s in drawn coordinates, and the point values on its
    points. Triangles with a point of no finite value are left out."""
    from matplotlib.tri import Triangulation

    tri, owner = triangles(s)
    z = point_values(s, values)
    tri = tri[shown[owner] & np.isfinite(z[tri]).all(axis=1)]
    used, local = np.unique(tri, return_inverse=True)     # only the points of these triangles
    xy = drawn(s.points[used])
    return Triangulation(xy[:, 0], xy[:, 1], np.reshape(local, tri.shape)), z[used]


def plot_section(ax, s, values, cmap=None, norm=None, R=None, K=1.0, unit="mm", rasterized=True, style="cells",
                 levels=None, lines=True, fmt="%g"):
    """Draw values, one per polygon, on Section s, with the outline of the section in black.

    cmap, norm : colormap (default post.sequential_cmap()) and colour normalisation (default the range of values)
    R, K : draw the distance from the wall at radius R (m) K times larger, r' = R - K (R - r); the wall keeps its
        true size. r-theta: polygons drawn past the axis are left out (see in_view), and the axes are turned off,
        since the drawn x and y are not true positions. r-z: the axes are cut at the drawn axis, and the r ticks
        are placed at round values of the true radius.
    unit : "mm" or "m", the unit of the drawn coordinates and axis labels
    rasterized : draw the cells as an image in a pdf (style "cells" only)
    style : "cells", each polygon filled with its own value; or isolines of the values averaged onto the points
        (point_values), at levels:
        "labelled" : dark lines with their values written on them (fmt), negative levels dashed; no colour bar
        "lines" : lines coloured by cmap and norm, the zero line dark grey
        "filled" : the bands between levels filled with the colour of their middle value, with the levels drawn as
            dark grey lines if lines is True. Values outside the levels are drawn in the end colours
    levels : a list of values, or the number of levels wanted (default 10); see contour_levels (the first and last
        band of style "filled" end at the data)
    fmt : format of the labels of style "labelled", as for matplotlib's clabel

    Returns the artist for fig.colorbar(...): the PolyCollection ("cells"), a ScalarMappable with cmap and norm
    ("lines"), the filled ContourSet ("filled": a colour bar with one step per band; give fig.colorbar
    spacing="proportional" so that the end bands are drawn to scale), or the ContourSet of the lines ("labelled",
    which needs no colour bar).
    """
    from matplotlib.cm import ScalarMappable
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.ticker import MaxNLocator

    scale = {"m": 1.0, "mm": 1e3}[unit]
    magnified = R is not None and K != 1.0

    def drawn(xy):
        return (magnify(xy, s.view, R, K) if magnified else np.asarray(xy, dtype=float)) * scale

    values = np.asarray(values, dtype=float)
    shown = in_view(s, R, K) if s.view == "r-theta" else np.ones(len(s.polygons), dtype=bool)
    cmap = cmap or post.sequential_cmap()
    if style == "cells":
        pc = PolyCollection([drawn(p) for p, k in zip(s.polygons, shown) if k], array=values[shown], cmap=cmap,
                            norm=norm, edgecolors="face", linewidths=0.2, rasterized=rasterized)
        ax.add_collection(pc)
    elif style in ("labelled", "lines", "filled"):
        tri, z = _triangulation(s, values, shown, drawn)
        lv = contour_levels(values[shown], levels, filled=style == "filled")
        if style == "labelled":
            pc = ax.tricontour(tri, z, levels=lv, colors=post.INK, linewidths=0.6, negative_linestyles="dashed")
            ax.clabel(pc, fmt=fmt, fontsize=6, inline_spacing=2)
        elif style == "lines":
            zero = (lv == 0.0).any() and np.nanmin(z) < 0.0 < np.nanmax(z)
            cs = ax.tricontour(tri, z, levels=lv[lv != 0.0] if zero else lv, cmap=cmap, norm=norm, linewidths=0.9)
            if zero:
                ax.tricontour(tri, z, levels=[0.0], colors=post.INK_SECONDARY, linewidths=0.9)
            pc = ScalarMappable(norm=cs.norm, cmap=cs.cmap)
        else:
            seen = z if s.view == "r-theta" else z[tri.x >= 0.0]    # r-z: not the points past the drawn axis
            below, above = np.nanmin(seen) < lv[0], np.nanmax(seen) > lv[-1]
            extend = {(False, False): "neither", (True, False): "min", (False, True): "max"}.get((below, above), "both")
            pc = ax.tricontourf(tri, z, levels=lv, cmap=cmap, norm=norm, extend=extend)
            if lines:
                ax.tricontour(tri, z, levels=lv, colors=post.INK_SECONDARY, linewidths=0.4,
                              negative_linestyles="solid")
    else:
        raise ValueError(f"style must be cells, labelled, lines or filled, not {style!r}")
    edges = [drawn(e) for e in s.edges
             if not magnified or s.view == "r-z" or (R - K * (R - _radius(e, s.view))).min() >= 0.0]
    # Round ends: the edges overlap at their joins, which leave no gaps or seams in a pdf.
    ax.add_collection(LineCollection(edges, colors=post.INK, linewidths=0.5, capstyle="round"))
    ax.set_aspect("equal")
    ax.autoscale_view()
    # 1 % more on each side, so that the outline at the limits is not cut in half by the axes edge. Not with
    # ax.margins: contour sets hold the limits at the data (sticky edges).
    for get, put in ((ax.get_xlim, ax.set_xlim), (ax.get_ylim, ax.set_ylim)):
        lo, hi = get()
        put(lo - 0.01 * (hi - lo), hi + 0.01 * (hi - lo))
    ax.grid(False)
    if s.view == "r-theta":
        if magnified:
            ax.set_axis_off()
        else:
            ax.set_xlabel(f"x ({unit})")
            ax.set_ylabel(f"y ({unit})")
        return pc
    lo, hi = ax.get_xlim()
    ax.set_xlim(max(lo, 0.0), hi)               # cut the axes at the drawn axis
    if magnified:
        # Ticks at round values of the true radius r = R - (R - r') / K.
        Rd = R * scale
        lo, hi = (Rd - (Rd - x) / K for x in ax.get_xlim())
        ticks = [t for t in MaxNLocator(5).tick_values(lo, hi) if lo - 1e-9 <= t <= hi + 1e-9]
        ax.set_xticks([Rd - K * (Rd - t) for t in ticks], [f"{t:g}" for t in ticks])
    ax.set_xlabel(f"r ({unit})")
    ax.set_ylabel(f"z ({unit})")
    return pc
