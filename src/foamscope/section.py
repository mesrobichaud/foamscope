"""
section.py -- plane sections of a mesh about the z axis, drawn cell by cell.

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

Each cut cell is one polygon with its own cell value, so the figure shows the
real cells with no interpolation, as post.plot_field does for a 2D mesh. R and
K draw the distance from the wall at radius R K times larger, so that a thin
gap can be seen.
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
        polygons=[plane[f] for f in faces], edges=plane[_outline(faces)], centres=centres[keep],
        area=np.asarray(sizes.cell_data["Area"])[keep],
        data={k: np.asarray(plane_cut.cell_data[k])[keep] for k in plane_cut.cell_data.keys()})


def _outline(faces):
    """Point-index pairs of the edges that belong to one polygon only."""
    pairs = np.sort(np.concatenate([np.column_stack([f, np.roll(f, -1)]) for f in faces]), axis=1)
    unique, count = np.unique(pairs, axis=0, return_counts=True)
    return unique[count == 1]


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


def plot_section(ax, s, values, cmap=None, norm=None, R=None, K=1.0, unit="mm", rasterized=True):
    """Draw values, one per polygon, on Section s, with the outline of the section in black.

    cmap, norm : colormap (default post.sequential_cmap()) and colour normalisation (default the range of values)
    R, K : draw the distance from the wall at radius R (m) K times larger, r' = R - K (R - r); the wall keeps its
        true size. r-theta: polygons drawn past the axis are left out (see in_view), and the axes are turned off,
        since the drawn x and y are not true positions. r-z: the axes are cut at the drawn axis, and the r ticks
        are placed at round values of the true radius.
    unit : "mm" or "m", the unit of the drawn coordinates and axis labels

    Returns the PolyCollection, for fig.colorbar(...).
    """
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.ticker import MaxNLocator

    scale = {"m": 1.0, "mm": 1e3}[unit]
    magnified = R is not None and K != 1.0

    def drawn(xy):
        return (magnify(xy, s.view, R, K) if magnified else np.asarray(xy, dtype=float)) * scale

    values = np.asarray(values, dtype=float)
    shown = in_view(s, R, K) if s.view == "r-theta" else np.ones(len(s.polygons), dtype=bool)
    pc = PolyCollection([drawn(p) for p, k in zip(s.polygons, shown) if k], array=values[shown],
                        cmap=cmap or post.sequential_cmap(), norm=norm, edgecolors="face", linewidths=0.2,
                        rasterized=rasterized)
    ax.add_collection(pc)
    edges = [drawn(e) for e in s.edges
             if not magnified or s.view == "r-z" or (R - K * (R - _radius(e, s.view))).min() >= 0.0]
    ax.add_collection(LineCollection(edges, colors=post.INK, linewidths=0.5))
    ax.set_aspect("equal")
    ax.autoscale_view()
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
