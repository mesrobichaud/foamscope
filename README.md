# foamscope

`foamscope` is a Python package with tools for OpenFOAM cases: live plots of a
running case, ParaView and matplotlib figures, shear-rate distributions,
mesh-convergence checks and blood viscosity models. It is for OpenFOAM users
who analyse their results in Python. The repository also has a worked example
that builds, runs and plots cases from parameters with gmsh and PyFoam.

## Install

### OpenFOAM

- **OpenFOAM v2606**, the openfoam.com release, installed separately. This is
  the tested version.
  - macOS: [openfoam-app](https://github.com/gerlero/openfoam-app) by gerlero,
    which provides the `openfoam` command used below.
  - Linux and WSL: [openfoam.com/download](https://www.openfoam.com/download).

  Other recent openfoam.com versions will probably work but are untested. The
  openfoam.org releases use different dictionary names and will not run the
  example's templates unchanged.
- **ParaView**, only for `foam-pv`.

### Python

You need Python 3.10 or later, in any environment (conda or venv). From the
root of this repository, in a new environment:

```bash
conda create -n cfd python=3.12 && conda activate cfd    # or: python -m venv .venv && source .venv/bin/activate
pip install -e ".[examples]"
```

This installs PyFoam, matplotlib, pyvista and the package, adds the
`foam-monitor`, `foam-pv`, `foam-stat`, `foam-sweep`, `foam-history` and `foam-remote` commands, and, through the `examples` extra,
installs gmsh for the mesh builder in `examples/geometry/`. Leave out
`[examples]` (`pip install -e .`) if you only need the tools. The package is
installed in editable mode, so changes under `src/` apply without
reinstalling. Run the install again if `pyproject.toml` changes.

Other extras:

```bash
pip install -e ".[notebook]"    # Jupyter kernel, to run the example notebook
pip install -e ".[test]"        # pytest
pytest                          # runs the tests in tests/
```

### Start an OpenFOAM shell

PyFoam runs OpenFOAM programs, so OpenFOAM must be available in the same
shell. Start an OpenFOAM shell with the environment active:

```bash
conda activate cfd
openfoam            # macOS; on Linux, source OpenFOAM's etc/bashrc instead
```

## Tools

The tools read standard OpenFOAM output, so a case does not have to come from
the worked example. The one exception is `post.case_parameters`, which needs a
case built with `pyFoamPrepareCase.py`.

### Monitor a running case

`foam-monitor` plots the `.dat` files that function objects write to
`postProcessing/<function object>/<start time>/`, and redraws them while the
solver runs. It replaces OpenFOAM's `foamMonitor`, which on macOS needs X11,
gnuplot and GNU coreutils. Run it in a second terminal, with the same Python
environment active:

```bash
foam-monitor cases/<name>              # refresh every 1 s
foam-monitor cases/<name> -r 5         # refresh every 5 s
foam-monitor cases/<name> -c 2         # two plots per row
foam-monitor cases/<name> -n 0.05      # only the last 0.05 s of simulated time
foam-monitor cases/<name> --save m.png # save one image and exit
foam-monitor cases                     # a folder of cases: show the running one
```

`foam-monitor` is the same as `python -m foamscope.monitor`. With no path, it
uses the current folder. The path can be relative to wherever you run the
monitor. For a steady solver, `-n` counts iterations.

- Each function object gets its own plot. `solverInfo` files are shown as
  initial residuals on a log scale.
- Columns smaller than a millionth of the largest column in the same file are
  left out, for example the x and y torque of a 2D case.
- Only the newest run of a case is shown. Files left by earlier runs are
  ignored.
- Given a folder of cases, the monitor shows the case whose `postProcessing`
  files changed most recently, and switches when the next case starts. The
  case shown is in the title.

For a transient solver such as `pimpleFoam`, the flow is fully developed when
the monitored quantity, such as a torque, stops changing. The residuals only
show that each time step converged. For a steady solver such as `simpleFoam`,
check that the residuals have fallen and that the monitored quantity has
stopped changing.

### Check that a case reached a steady state

A transient solver reports `End` at its end time whether or not the flow has
stopped changing. `python -m foamscope.steady` checks a finished case:

```bash
python -m foamscope.steady cases/<name>                           # every function object
python -m foamscope.steady cases/<name> --series bobTorque/moment # one only
python -m foamscope.steady cases/<name> --tol 1e-5 --window 0.2   # stricter, longer window
```

For each column of each function object's newest run (`solverInfo` excepted),
the change is the range over the last `--window` fraction of the run (default
0.1) divided by the largest final value in the same file. The case is steady
when every change is at most `--tol` (default 1e-4). Columns that are only
numerical noise, such as the force on a concentric cylinder, are left out: over
the window they are below a millionth of the largest value in the case, or they
change sign and stay below a thousandth of it. The exit status is 0 when
steady, 1 when not, and 2 when there is nothing to check, so a script can stop
or warn. For a steady solver, the window counts iterations.

### Print one number per case

`foam-stat` prints one statistic of a field for each case, on its own line as
`<case><tab><value>`. Give it a case, a folder of cases, or a base case folder
(searched from its `cases/` folder):

```bash
foam-stat cases/<name> U --stat max                       # largest |U| in the domain
foam-stat . p --stat mean                                 # every case under ./cases
foam-stat cases/rpm_sweep wallShearStress --patch rotorSide --stat max
foam-stat cases/rpm_sweep U:r --line 0.006,0,0.003 0.006,0,0.010 --stat absmax
foam-stat cases/rpm_sweep U:r --line 0.006,0,0.003 0.006,0,0.010 --stat crossings --zero 1e-5
foam-stat cases/rpm_sweep --dat rotorSideTorque/moment:total_z
```

```
rpm446	-4.5591997e-08
rpm500	-5.0622904e-08
```

- The field is any field the case has written, with an optional component
  after a colon: `x`, `y`, `z`, `mag`, an index, or the cylindrical `r`,
  `theta` and `axial` about `--axis` (default `z`) through the origin. A vector
  or tensor with no component is reduced to its magnitude.
- The region is the whole domain (default), one boundary patch (`--patch`), or
  a straight line between two points in mesh units (`--line`, sampled at
  `-n` + 1 points, default 201).
- `--stat` is `min`, `max` (default), `absmax`, `mean` or `crossings`. Means are
  weighted by cell volume, face area or length along the line. `crossings`
  counts the sign changes along a line. For the radial velocity along the gap
  of a Taylor–Couette cell it is the number of vortex boundaries between the
  ends of the line. Values with magnitude at most `--zero` are skipped, so
  round-off around zero is not counted.
- `--dat OBJECT/FILE:COLUMN` prints the last value of a function object output
  in place of a field.
- Each case is read at its latest saved time, or the one nearest `--time`.
  A case that has no such field, patch or output prints `nan`, the reason goes
  to standard error, and the exit status is 1.
- Lines are printed `--delay` seconds apart (default 0.75; `--delay 0` for
  none).

`foam-stat` is the same as `python -m foamscope.stats`.

### Keep a history of runs

`foamscope.history` keeps one log of every study and case run in a project,
with timestamps. The project is the git repository that holds the base case
folders. The log is `.foamscope/run-history.jsonl` at the repository root, so
the runs of every base case are in one file, and the file is kept when cases
are deleted or regenerated. Outside a git repository, the log is in
`.foamscope/` in the base case folder. A `run-history.jsonl` at the repository
root itself, where earlier versions kept it, is still used while `.foamscope/`
has none; move it with `git mv run-history.jsonl .foamscope/`. The file is
small, so you can commit it to keep the history with the project.

`foam-sweep` (see [Sweep a parameter](#7-sweep-a-parameter)) writes one
record when a study starts and finishes, and one when each case starts and
finishes. Your own scripts can write the same records with `log`, run from
the base case folder:

```bash
python -m foamscope.history log --event sweep-start --study rpm_sweep --solver pimpleFoam --args="rpm_sweep --start previous"
python -m foamscope.history log --event case-start --study rpm_sweep --case r100 --solver pimpleFoam
pimpleFoam -case cases/rpm_sweep/r100 > cases/rpm_sweep/r100/log.pimpleFoam
python -m foamscope.history log --event case-finish --study rpm_sweep --case r100 --solver pimpleFoam --status $?
```

`--event` is one of `sweep-start`, `sweep-finish`, `case-start` and
`case-finish`. `--base-case` gives the base case folder when the script is not
run from it, `--log` writes to another file, and `--note` adds free text. If
the record cannot be written, `log` prints a warning and exits with status 0,
so it never stops a sweep. Write `--args=...` with `=` when the value starts
with `-`.

Each line of the file is one JSON record with these fields:

| Field | Holds |
|---|---|
| `time` | Local time with its UTC offset, e.g. `2026-12-24T10:15:03-05:00` |
| `event` | `sweep-start`, `sweep-finish`, `case-start` or `case-finish` |
| `base_case` | Base case folder relative to the project root, e.g. `examples/annulus_stream-plane` |
| `study`, `case`, `solver` | As given |
| `status` | Exit status, for a finish event |
| `wall_time_s` | Seconds since the matching start event, for a finish event. Empty if the log has no start event for it |
| `args`, `note` | As given |
| `host` | Name of the computer that ran it: the server's ssh host for runs started with `foam-remote` |
| `commit` | Short hash of the repository's current commit |
| `dirty` | `true` if a tracked file in the repository has uncommitted changes, or the base case folder holds untracked files. Changes to the log itself and to gitignored cases do not count |

`foam-history` prints the log as a table:

```bash
foam-history                              # the project that holds the current folder
foam-history path/to/project              # any folder in another project
foam-history --base-case annulus_stream-plane --study rpm_sweep --last 20
foam-history --log other-history.jsonl
```

```
time                 base case                      study      case  event         status  wall     commit   details
2026-12-24 10:15:03  examples/annulus_stream-plane  rpm_sweep        sweep-start                    8e652bf  pimpleFoam rpm_sweep --start previous
2026-12-24 10:15:04  examples/annulus_stream-plane  rpm_sweep  r100  case-start                     8e652bf
2026-12-24 10:45:09  examples/annulus_stream-plane  rpm_sweep  r100  case-finish   ok      0:30:05  8e652bf
2026-12-24 10:45:10  examples/annulus_stream-plane  rpm_sweep  r200  case-start                     8e652bf
2026-12-24 10:52:41  examples/annulus_stream-plane  rpm_sweep  r200  case-finish   exit 1  0:07:31  8e652bf  did not converge or reach the end time
2026-12-24 10:52:41  examples/annulus_stream-plane  rpm_sweep        sweep-finish  exit 1  0:37:38  8e652bf
```

The details column shows the solver and the options of a `sweep-start` record,
and the note of any other record.

`--base-case` matches the full path or its last folders, so
`annulus_stream-plane` matches `examples/annulus_stream-plane`. `--study`,
`--case` and `--base-case` can be combined. `--last N` shows the last N
records that match. A `*` after the commit means the repository was dirty.
`foam-history` is the same as `python -m foamscope.history`.

### Run cases on another computer

`foam-remote` runs a case on a server (for example a Linux workstation on the
same network) and copies it back. You prepare the case on your own computer as
usual, then:

```bash
foam-remote push cases/tilt3d              # copy the case to the server
foam-remote run cases/tilt3d -np 20        # start it there in a tmux session; pushes first if needed
foam-remote run cases/tilt2 -np 20 --after cases/tilt3d   # queue: start when the run of cases/tilt3d has ended
foam-remote status                         # state, progress and time left of every run started from the project
foam-remote pull cases/tilt3d --outputs    # copy postProcessing/ and the logs back, then: foam-monitor cases/tilt3d
foam-remote pull cases/tilt3d              # after the run: reconstructPar on the server, copy the case back
```

The run continues on the server when you disconnect or your computer sleeps.
`foam-remote` uses the system's `ssh` and `rsync` with `BatchMode`, so ssh
never asks for a password. It needs key login to the server. It stores no
passwords or keys, deletes no files on the server, and stops no runs.

**Server set-up (once).** The server needs OpenFOAM (the same version as your
computer), `tmux` and `rsync`, and an SSH server that accepts your key:

```bash
# On the server (Fedora shown)
sudo dnf install tmux rsync
sudo systemctl enable --now sshd
# On your computer
ssh-keygen -t ed25519                      # once; give it a passphrase
ssh-copy-id you@server.local
ssh you@server.local true                  # must work without a password
```

To make the SSH server safer, allow key login only, and SSH from your local
network only. A file such as `/etc/ssh/sshd_config.d/50-hardening.conf` with
`PasswordAuthentication no`, `KbdInteractiveAuthentication no`,
`PermitRootLogin no` and `AllowUsers you` does the first. A firewall rule
limited to your subnet does the second. Do not forward the SSH port on your
router. For access from outside, use a VPN such as Tailscale.

**Settings.** Put `remote.toml` in `.foamscope/` at the project root (the git
repository root above the cases). It holds machine-specific settings, so add
`/.foamscope/remote.toml` to `.gitignore`. A `foamscope-remote.toml` at the
project root itself, where earlier versions kept it, is still read while
`.foamscope/` has no `remote.toml`. An example:

```toml
host = "xeon"                    # ssh host, best an alias in ~/.ssh/config
run_dir = "foamscope-runs"       # folder on the server, relative to the home folder
np = 20                          # processes, if -np is not given
mpirun = "mpirun --bind-to core" # parallel launcher; the solver and -np are added
env = """
source /etc/profile.d/modules.sh
module load mpi/openmpi-x86_64
source $HOME/openfoam/OpenFOAM-v2606/etc/bashrc
"""                              # bash lines that set up OpenFOAM on the server
```

The `env` above is for OpenFOAM compiled from source on Fedora. For ESI's
packages, it is `source /usr/lib/openfoam/openfoam2606/etc/bashrc`. The options
`--host`, `--run-dir`, `--env`, `--mpirun` and `-np` override the file.

**What each command does.**

| Command | Does |
|---|---|
| `push CASE` | Copies the case to `run_dir/<project folder>/<case path in the project>` on the server. Refuses if that folder exists, unless `--force` is given. `--force` copies over it and keeps files there that are not in the local case. `dynamicCode/` is not copied: OpenFOAM takes coded code whose SHA1 matches as already built, so a copy from another computer would leave the server without its own library, and the run stops with an unknown patch field type. The server builds its own on the first run |
| `run CASE` | Checks that `-np` matches the processor folders or `numberOfSubdomains` of `system/decomposeParDict`, pushes the case if it is not on the server, writes `foamscope-run.sh` into it, and starts that script in a tmux session named after the case. The script sets up OpenFOAM (`env`), runs `decomposePar` if there are no processor folders, runs the solver named in `system/controlDict` with its output in `log.<solver>`, and writes the exit status and time to `foamscope-run.exit` |
| `run CASE --after OTHER` | The same, but the script first waits until the tmux session of `OTHER` has ended (finished, failed or stopped), checking every 30 s. `OTHER` must have been started with `foam-remote` on the same server. A chain works: `OTHER` may itself be waiting |
| `status [CASE ...]` | For each case started with `foam-remote` (default: every one in the project): waiting, running, finished, failed or stopped; the latest time, the share of `endTime` done and, while running, the time left estimated from `ClockTime` in the log |
| `pull CASE --outputs` | Copies `postProcessing/` and the `log.*` files back, while the case runs |
| `pull CASE` | Refuses while the case runs (unless `--force`). Runs `reconstructPar -newTimes` on the server if the case was run in parallel, then copies the case back without the processor folders and `dynamicCode/` |

`run` writes `.foamscope-remote.json` into the local case, so `status` and
`pull` know where it runs. `run` adds a `case-start` record to the run history,
and the first `status` or `pull` after the run ends adds the `case-finish`
record. Both records have the server as `host`, and the finish record has the
time the run ended on the server. A run queued with `--after` gets its
`case-start` record at that point too, with the time the solver started after
the wait, so its wall time leaves out the wait. To watch the log directly:
`ssh xeon tail -f foamscope-runs/<project>/<case path>/log.pimpleFoam`.
`foam-remote` is the same as `python -m foamscope.remote`.

### Show a 2D case in ParaView

`foam-pv` opens a case in ParaView with a publication view already set up:
white background, parallel projection, no orientation axes, flat colours, the
Cool to Warm colour map, a colour bar, and the camera along the mesh's thin
direction. With `--save`, it writes the view to an image without opening a
window.

```bash
foam-pv cases/<name>                 # ParaView window
foam-pv                              # from inside a case folder
foam-pv cases/<name> --save          # image only, no window: cases/<name>/figures/paraview_U.png
foam-pv cases/<name> --save --field p --time 0.1 --range 0 0.1 --size 3000 2000 -o fig.png
```

`foam-pv` is the same as `python -m foamscope.pv`. It looks for ParaView in
`$PARAVIEW_BIN` (a folder containing `paraview` and `pvbatch`), then on the
`PATH`, then in `/Applications/ParaView*.app` on macOS. The view is defined in
`src/foamscope/paraview_view.py`, which runs in ParaView's own Python.

### Read results and draw figures

`foamscope.post` reads a case through pyvista and draws fields with
matplotlib. `plot_field` draws each cell of a 2D mesh as a filled polygon, so
the figure shows the real cells with no interpolation.

```python
import matplotlib.pyplot as plt
from foamscope import post

mesh, t = post.read_case("cases/<name>")            # latest saved time
post.use_style()
fig, ax = plt.subplots()
pc = post.plot_field(ax, mesh, "U")                 # |U| on the cells
fig.colorbar(pc, ax=ax, label="|U| [m/s]")

z = 0.5 * (mesh.bounds[4] + mesh.bounds[5])         # middle of the mesh thickness
d, uy = post.sample_line(mesh, (0.0055, 0, z), (0.00635, 0, z), "U", which="y")
```

| Function | Does |
|---|---|
| `post.read_case(case, time="latest")` | Reads the mesh and cell fields at one saved time. Creates an empty `.foam` file in the case if it has none |
| `post.read_patch(case, patch, time="latest")` | Reads one boundary patch and its face values, for example `wallShearStress` |
| `post.case_parameters(case)` | Returns the parameter values the case was built with, from `PyFoamPrepareCaseParameters` |
| `post.use_style()` | Sets matplotlib defaults for print figures |
| `post.plot_field(ax, mesh, "U", which="mag")` | Draws a field on the cells of a 2D mesh. `transform=` maps coordinates, for example to unroll an annulus |
| `post.component(values, which)` | Reduces a vector field to its magnitude or one component |
| `post.cylindrical(points, vectors, sign=1)` | Radial, azimuthal and axial components about the z axis. `sign=` makes the azimuthal component positive in the direction of rotation |
| `post.diverging_cmap(flip=False)` | Red below zero, grey at zero, blue above. `flip=True` swaps the colours, for a quantity where red reads as high, such as pressure |
| `post.diverging_norm(values)`, `post.diverging_ticks(norm)` | Puts zero at the grey middle. The two arms run to the lowest and highest value, and the shorter arm runs to at least 5 % of the longer one |
| `post.sample_line(mesh, start, end, "U")` | Samples a field along a line, linearly interpolated between cells |
| `post.cell_centres(mesh)`, `post.cell_vertices(mesh)` | Cell geometry |
| `monitor.find_series(case)`, `monitor.read_dat(paths)` | Time histories from `postProcessing/`, for the newest run |

`sample_line` interpolates between cell centres, so values within half a cell
of a wall are not exact. For example, the velocity at a moving wall reads
slightly below the wall speed. Use cell values when that matters.

### Plane sections of a 3D case

`foamscope.section` cuts a mesh with a plane and draws each cut cell as a
polygon with its own value, as `plot_field` does for a 2D mesh. It works for any
mesh with its axis of rotation on the z axis.

```python
import matplotlib.pyplot as plt
from foamscope import post, section

mesh, t = post.read_case("cases/<name>")
s = section.cut(mesh, z=7.5e-3)           # horizontal plane at z = 7.5 mm: an r-theta section
s = section.cut(mesh, theta=180.0)        # half-plane from the z axis at 180 degrees: an r-z section
u_r, u_theta, u_z = post.cylindrical(s.centres, s["U"])

fig, ax = plt.subplots()
pc = section.plot_section(ax, s, u_theta, cmap=post.diverging_cmap(),
                          norm=post.diverging_norm(u_theta), R=0.00635, K=4)
fig.colorbar(pc, ax=ax)
```

`cut` moves the plane to the nearest cell centre, so that it does not run
along cell faces. Give `snap=False` to cut exactly where you ask. Without `z` or
`theta`, it cuts through the middle of the mesh height, which is the section of
a one-cell-thick r-theta mesh. For an r-z wedge, give `theta=0`. The `Section`
it returns holds the polygons, the points of the cut and the point indices of
each polygon, the outline (walls and other boundaries), the polygon centres and
areas, and the cell values (`s["U"]`).

`plot_section` with `R` and `K` draws the distance from the wall at radius `R`
`K` times larger, so that a thin gap can be seen. The wall keeps its true size.
In an r-theta section, cells that would be drawn past the axis are left out,
and `section.in_view(s, R, K)` says which. In an r-z section, the axes are cut
at the drawn axis, and the tick labels give the true radius.

`style` draws isolines in place of the cells:

| `style` | Drawing | Colour bar |
|---|---|---|
| `"cells"` (default) | each cut cell in its own colour | continuous |
| `"labelled"` | dark lines with their values written on them; negative levels dashed | none |
| `"lines"` | lines in the colours of `cmap` and `norm`; the zero line dark grey | continuous |
| `"filled"` | bands between the levels, with the levels as dark grey lines (`lines=False` leaves them out) | one step per band |

```python
section.plot_section(ax, s, u_theta, style="labelled", levels=8)
cf = section.plot_section(ax, s, u_theta, cmap=post.diverging_cmap(),
                          norm=post.diverging_norm(u_theta), style="filled")
fig.colorbar(cf, ax=ax, spacing="proportional")
```

`levels` is a list of values or the number of levels wanted (default 10), see
`section.contour_levels`. The isolines are drawn from the cell values averaged
onto the points of the cut (`section.point_values`, weighted by cell area), on
the polygons split into triangles (`section.triangles`). A point on a wall gets
the mean of the cells beside it, not the wall value, so the line nearest a wall
can be off by up to half a cell. In the filled style, the first and last band
end at the smallest and largest value, so they take the colour of the values
in them; `spacing="proportional"` draws them to scale in the colour bar.

### Shear-rate distributions

`foamscope.shear` gives the distribution of shear rate in the fluid volume,
weighted by cell volume, and on the walls, weighted by face area.

```python
import matplotlib.pyplot as plt
from foamscope import shear

case = "cases/<name>"
shear.write_fields(case)                  # once per case: runs postProcess to write grad(U) and the cell volumes V
vol = shear.volume_samples(case)          # shear rate of every cell, weighted by cell volume
wall = shear.wall_samples(case)           # shear rate of every wall face, weighted by face area
shear.summary(vol)                        # weighted percentiles, fractions below 1, 10, 100 and 1000 1/s

fig, ax = plt.subplots()
shear.plot_cdf(ax, vol, label="volume")   # fraction of the volume below each shear rate
shear.plot_cdf(ax, wall, label="wall")
```

The shear rate is `sqrt(2 D:D)`, where `D` is the symmetric part of `grad(U)`.
OpenFOAM's viscosity models use the same definition. `wall_samples` uses every
patch of type `wall` unless you give `patches=`. It gives the shear rate along
the wall, and leaves out the wall-normal velocity gradient. That gradient is zero
in the exact solution, but the computed value is not zero on a rotating curved
wall. `plot_density` plots the fraction of the volume or area per decade of shear
rate.

`write_fields` runs `postProcess` through the `openfoam` command of
openfoam-app. Without that command, run it yourself in an OpenFOAM shell:

```bash
postProcess -case <case> -funcs '(grad(U) writeCellVolumes)' -latestTime
```

### Mesh convergence

```python
from foamscope.convergence import gci

r = gci([1.0240, 1.0105, 1.0046], [6600, 14850, 33412])    # one quantity and the cell count on each mesh, coarse to fine
r["p"], r["extrapolated"], r["gci_fine"], r["oscillatory"]
```

`gci()` applies the Grid Convergence Index procedure of Celik et al. (2008),
*J. Fluids Eng.* 130, 078001, to one quantity on three meshes. The default
`dim=2` is for a mesh one cell thick. Use `dim=3` for a 3D mesh. It returns
the observed order `p`, the `extrapolated` zero-cell-size value, and
`gci_fine`, the relative uncertainty of the fine-mesh value. If `oscillatory`
is `True`, the values go up and down with refinement, and the GCI is
unreliable. Add a finer mesh in that case.

### Blood viscosity models

```python
import numpy as np
from foamscope import visc_models as vm

g = np.logspace(-1, 3, 50)               # shear rate, 1/s
vm.quemada(0.45, g)                      # Quemada with the Das coefficients, mPa s
vm.quemada(0.45, g, variant="cokelet")
vm.mkm5(0.45, g, T=37)                   # MKM5, plasma viscosity corrected from 25 C to 37 C
vm.mkm9(0.45, g, T=37)
vm.carreau(g)                            # Carreau fit compiled by Cho and Kensey (1991)
```

- Hematocrit is a fraction (0.45, not 45). Shear rates are in 1/s and
  viscosities in mPa s. A model returns NaN where it is undefined.
- `quemada`, `mkm5` and `mkm9` take a named coefficient set from
  `QUEMADA_SETS`, `MKM5_SETS` or `MKM9_SETS`, or a dict of your own. The
  sources are in the comments next to each set.
- The single-phase fits compiled by Cho and Kensey (1991) are
  `powell_eyring`, `modified_powell_eyring`, `cross`, `simplified_cross`,
  `modified_cross`, `carreau`, `carreau_yasuda`, `casson`, `power_law` and
  `power_law_davies`.
- `couette_wall_shear_rate(omega, Ri, Ro)` is the Newtonian shear rate at the
  rotating inner wall of a Couette gap.
- `strain_rate_function_table(mu, rho)` turns any viscosity function
  mu(shear rate), in mPa s, into the table of shear rate and kinematic
  viscosity that OpenFOAM's `strainRateFunction` viscosity model reads, e.g.
  `strain_rate_function_table(lambda g: mkm5(0.45, g, T=37), 1050)`.
  `openfoam_nu_table(hct, rho)` does the same for the Quemada model.
- `blood_density(hct)` is the density in kg/m^3, mixed by volume from plasma
  (1025) and red cells (1100): 1025 + 75 hct.
- `case_viscosity(model, omega, Ri, Ro, rho, mu_mPa_s, hct, quemada_set,
  temperature_C)` returns `(gamma_ref, nu, nu_table)` for a case template's
  `derivedParameters.py`. `model` is `newtonian` (constant `mu_mPa_s`),
  `quemada_newtonian` (constant: the Quemada viscosity at the Couette wall
  shear rate `gamma_ref`) or `quemada` (shear-thinning, as a table; `nu` is
  then the value at `gamma_ref`). For the Quemada models it raises
  `ValueError` if `rho` is not `blood_density(hct)` (within
  `density_tolerance`, 0.1 kg/m^3; `None` turns the check off).

### Unit conversion

`foamscope.units` converts lab units to SI, so parameter files can keep the
units the values are measured in. The example's `derivedParameters.py` uses
it.

```python
from foamscope import units

units.rpm_to_rad_s(100)                 # 10.47 rad/s
units.kinematic_viscosity(3.5, 1050)    # nu in m^2/s, from mPa s and kg/m^3
0.5 * units.MM                          # mm to m. Also units.UM, units.RPM and units.MPA_S
```

## Worked example: Couette flow in an annulus

`examples/annulus_stream-plane/` is 2D laminar flow in the r-theta plane
between a rotating inner cylinder (the bob) and a stationary outer cylinder
(the cup). It uses `pimpleFoam` with a Newtonian fluid. The bob axis can be
offset from the cup axis (eccentricity).

This section uses three terms:

- A **base case** is a folder that holds one flow setup. Here it is
  `examples/annulus_stream-plane/`.
- A **case template** is an ordinary OpenFOAM case in `base/<template>/` in
  which a few values are placeholders. Here it is `base/annulus-2D/`.
- A **case** is one run in `cases/<name>/`, generated from a case template
  and a set of parameters.

```
examples/
  geometry/                   gmsh mesh builders
    annulus.py                2D r-theta annulus, optional eccentricity
    common.py                 default dimensions and sizing helpers shared by the builders
  annulus_stream-plane/       base case
    base/annulus-2D/          case template
    post/                     figure script and example notebook
    cases/                    generated cases (not tracked by git)
```

| Folder | Contents | Edit it to change |
|---|---|---|
| `examples/geometry/` | Mesh builders | The geometry or mesh |
| `base/annulus-2D/` | Boundary conditions, models, schemes, solver settings, outputs | The physics or numerics |
| `post/` | Figure script and notebook | The figures |
| `cases/` | Generated cases | Nothing. Regenerate the case instead |

| Template | Mesh | Solver | Patches |
|---|---|---|---|
| `annulus-2D` | `examples/geometry/annulus.py`: 2D r-theta annulus, optional eccentricity | pimpleFoam, laminar, Newtonian | `innerWall` (rotating), `outerWall`, `frontAndBack` (empty) |

Keep anything you want to keep in `base/` or in parameter files. You can
delete a case and generate it again at any time. Mesh files (`*.msh`) are not
tracked by git. Each case builds its own mesh.

Run all commands below in the OpenFOAM shell, from inside the base case
folder:

```bash
cd examples/annulus_stream-plane
```

### 1. Generate a case

```bash
pyFoamPrepareCase.py cases/<name> --clone-case=base/annulus-2D
```

The folder `cases/<name>` must not exist yet. The command copies the case
template to `cases/<name>` and then:

1. Reads `default.parameters` and applies any overrides (see step 2).
2. Runs `derivedParameters.py`, which computes SI values (`Ri`, `Ro`, `ecc`,
   `omega`, `nu`).
3. Fills in every `*.template` file. `foo.template` is written as `foo`.
4. Runs `meshCreate.sh`. gmsh builds the mesh with
   `examples/geometry/annulus.py`, `gmshToFoam` converts it, the patch types
   are set, and `checkMesh` runs.
5. Copies `0.org/` to `0/`.
6. Runs `caseSetup.sh`, if the template has one.

The parameter values used are saved in
`cases/<name>/PyFoamPrepareCaseParameters`, with a readable version in
`PyFoamPrepareCaseParameters.rst`. The mesh output is in `meshCreate.sh.log`.

### 2. Change the parameters

`base/annulus-2D/default.parameters` holds every parameter in lab units:
radii and eccentricity in mm, cell counts, viscosity in mPa s, density in
kg/m^3, bob speed in rpm, and the time step, end time and write interval in
seconds. Override values per run instead of editing that file.

For a single run:

```bash
pyFoamPrepareCase.py cases/ecc02 --clone-case=base/annulus-2D \
    --values-string="{'eccentricity_mm':0.2, 'speed_rpm':200}"
```

For runs you want to keep a record of, write a parameter file in OpenFOAM
dictionary syntax, with no header. A `studies/` folder next to `base/` is a
good place for these files.

```
// studies/ecc02.parameters
eccentricity_mm 0.2;
speed_rpm       200;
```

```bash
pyFoamPrepareCase.py cases/ecc02 --clone-case=base/annulus-2D \
    --parameter-file=studies/ecc02.parameters
```

You can give `--parameter-file` more than once. Later files override earlier
ones. `--automatic-casename` builds the case name from the template name, the
parameter files and the values set.

Values that several base cases share, such as the measured dimensions of a
device, can live in one file that each `default.parameters` includes:

```
// base/annulus-2D/default.parameters
#include "../../../design.parameters"   // relative to this file's folder

speed_rpm 200;                          // an entry below the include overrides it
```

PyFoam reads the include from the case's copy of `default.parameters`, so the
path must also be right from `cases/<name>/`. That folder is as deep as
`base/<template>/`. A missing file stops the build with an error. Only
relative paths work; PyFoam does not expand environment variables in them.

### 3. Edit the case template

- Every file in the template is a normal OpenFOAM file, and you can edit it
  directly.
- Only files that contain parameters are templates (`*.template`). A
  placeholder is written `|-name-|`, where `name` is defined in
  `default.parameters` or `derivedParameters.py`. Python expressions work,
  for example `|-2*omega-|`.
- In a template, a line that starts with `$$` is a Python assignment.
  `<!--(if ...)-->`, `<!--(elif ...)-->`, `<!--(else)-->` and `<!--(end)-->`
  lines select between blocks of text.
- To turn a fixed value into a parameter:
  1. Add it to `default.parameters` in lab units.
  2. Convert it in `derivedParameters.py`, if needed.
  3. Replace the value in the file with `|-name-|`.
  4. Rename the file to `<file>.template`.
- `derivedParameters.py` runs with every parameter defined as a Python
  variable. Every name it leaves defined becomes a parameter, so `del` any
  temporary names, such as imported modules, at the end.
- Name the initial-conditions folder `0.org`. `pyFoamPrepareCase.py
  --clone-case` does not copy `0.orig`.
- `meshCreate.sh.template` must be executable (`chmod +x`). The generated
  `meshCreate.sh` gets the same permissions.
- `meshCreate.sh` looks for a `geometry/` folder in the case folder and then
  in each parent folder, and uses the first one it finds. For the example
  that is `examples/geometry/`.
- To build a mesh without a case, run the builder from the repository root.
  `python examples/geometry/annulus.py --help` lists its options.

### 4. Run the case

Run the solver named by `application` in the case's `system/controlDict`:

```bash
cd cases/<name>
pimpleFoam > log.pimpleFoam
```

Results:

- Time folders: full fields, saved every `writeInterval`. A transient solver
  names them by time (`0.01/`, `0.02/`, and so on).
- `postProcessing/`: time histories. `bobTorque/0/moment.dat` is the torque on
  the bob, and `residuals/0/solverInfo.dat` holds the residuals.
- `log.pimpleFoam`: the solver log.

The mesh is one cell thick in z, so the torque is for that thickness. Divide
it by the thickness to get the torque per metre of bob length. Open
`<name>.foam` in ParaView to view the fields, or use `foam-pv`.

### 5. Monitor the run

In a second terminal, with the same Python environment active:

```bash
foam-monitor cases/<name>
```

The flow is fully developed when the torque stops changing. See
[Monitor a running case](#monitor-a-running-case) for the options.

### 6. Re-run or rebuild a case

Running the solver again in the same case does not replace
`postProcessing/`. OpenFOAM writes new files next to the old ones
(`moment_0.dat`), and the monitor plots only the newest run.

To delete the results but keep the mesh and setup:

```bash
pyFoamClearCase.py cases/<name>        # removes time folders (except 0) and postProcessing/
```

To regenerate a case with the case's own parameters and templates:

```bash
pyFoamPrepareCase.py cases/<name>
pyFoamPrepareCase.py cases/<name> --no-mesh-create      # keep the existing mesh
pyFoamPrepareCase.py cases/<name> --values-string="{'speed_rpm':200}"
```

This does **not** pick up changes made to `base/` after the case was
created. It also fails for a `foam-sweep` case (`cases/<study>/<name>`) whose
`default.parameters` has an `#include`: that case is one folder deeper, so the
relative path no longer points at the file. To use the current template,
delete the case and generate it again (for a study, run `foam-sweep` again):

```bash
rm -r cases/<name>
pyFoamPrepareCase.py cases/<name> --clone-case=base/annulus-2D
```

To rebuild only the mesh, run `./meshCreate.sh` inside the case.

### 7. Sweep a parameter

A study is a table of cases in `studies/<study>.cases`. The first row is the
header: `name`, then the parameters to vary. Each parameter must be in
`default.parameters` or a file it includes. Settings shared by every case of
the study go in `studies/<study>.parameters` (optional, same syntax as above).

```
// studies/rpm_sweep.cases
name  speed_rpm
r100  100
r200  200
r300  300
```

`foam-sweep` builds and runs every case, one after the other, from the base
case folder:

```bash
foam-sweep rpm_sweep --dry-run              # print the cases and their parameters
foam-sweep rpm_sweep                        # build and run cases/rpm_sweep/r100, r200, r300
foam-sweep rpm_sweep --start previous       # start each case from the solution of the case above it
foam-sweep rpm_fine --start cases/rpm_sweep # start each case from the case with the same name there
foam-sweep rpm_fine --start cases/rpm_sweep/r200   # start every case from that one case
foam-sweep rpm_sweep --build-only           # build only, e.g. to run with foam-remote
```

- The solver is the `application` in the template's controlDict. It runs in
  serial. A case is finished when a SIMPLE solver (`simpleFoam`,
  `SRFSimpleFoam`) reports convergence, or when any other solver reaches its
  end time.
- If a parameter sets the solver (for example `application |-solver-|;` in
  `controlDict.template`), each case runs the `application` of its own
  `system/controlDict`, so one study can mix steady and transient cases.
- `--start` gives the initial fields: `rest` (the template's, default),
  `previous` (only when all cases have the same geometry; the cell counts
  can differ), a folder of another study (each case starts from the case
  with the same name there) or one case (a folder with `system/controlDict`;
  every case starts from it). The fields are copied with
  `mapFields -consistent -mapMethod mapNearest`, so the source needs the same
  patch names; its mesh can differ. A case whose source has not finished
  starts from rest.
- Each finished case is checked with `python -m foamscope.steady`. A case
  whose function object outputs were still changing gets a warning and a
  `NOT_STEADY` file with the report. The study goes on, and the exit status
  at the end is 1. `--no-steady-check` skips the check, for a flow that is
  meant to keep changing.
- A finished case is skipped, so running the command again continues the
  study. It stops at the first case that fails, does not finish, or exists
  with other settings. Each case keeps its settings in `sweep.inputs`: the
  row, then the value of every parameter after `default.parameters`, the
  files it includes and the study parameters. A changed value in any of
  these counts, and so does a parameter that was removed. Moving a value
  from one file to another without changing it does not, nor does a
  parameter added to the template after the case was built. Give a new
  parameter a default that keeps the old behaviour. Move such a case to the
  Trash to rebuild it.
- `foam-sweep` gives PyFoam the template's `default.parameters`
  (`--no-default-parameter-file --parameter-file=base/<template>/default.parameters`),
  so an `#include` path in it is read from the template's folder, not from
  the case one folder deeper. PyFoam then warns "Values for which no default
  was specified" in `log.prepareCase`; the warning is harmless.
- `--build-only` runs no solver and skips case folders that exist. It can't
  be combined with `--start previous`.
- `--base` chooses the template when `base/` holds more than one.
- The study and each solver run are added to the
  [run history](#keep-a-history-of-runs).

`foam-monitor cases/rpm_sweep` shows whichever case is running.
`foam-sweep` is the same as `python -m foamscope.sweep`.

### 8. Run in parallel

Inside the case:

```bash
pyFoamDecompose.py . 4                        # write system/decomposeParDict, split the mesh into 4
mpirun -np 4 pimpleFoam -parallel > log.pimpleFoam
reconstructPar                                # merge processor*/ back into time folders
```

Parallel runs are only faster for large meshes, with at least about 20,000
cells per process. On Apple silicon, start with one process per performance
core. To run on another computer, see
[Run cases on another computer](#run-cases-on-another-computer).

### 9. Make figures

ParaView is for looking at results. For figures in a paper, use the scripts
in `post/`, which use `foamscope.post`:

```bash
python post/couette_figure.py cases/<name>                 # writes cases/<name>/figures/couette.pdf and .png
python post/couette_figure.py cases/<name> --time 0.1 -o fig.pdf
foam-pv cases/<name> --save                                # ParaView image, cases/<name>/figures/paraview_U.png
```

`couette_figure.py` draws two panels:

- (a) Velocity magnitude on the mesh cells, with the annulus unrolled (angle
  against radius) so the gap is visible.
- (b) Tangential velocity across the gap. For a concentric case, it plots the
  cell values against the analytical Couette solution. For an eccentric case,
  it plots the profiles at the narrowest and widest gap.

`post/post_examples.ipynb` shows each `foamscope.post` function on an
annulus-2D case, including time histories from `postProcessing/`. Set `CASE`
in its first code cell to a case you have run. To run the notebook, install
the kernel once with `pip install -e ".[notebook]"`, then select the
environment's Python as the kernel.

## Adding a base case

1. Create the folder. It can be anywhere, inside or outside this repository.

   ```
   <new base case>/
     base/<template>/
     cases/.gitkeep
   ```

2. Write a mesh builder and put it in a `geometry/` folder, either in the base
   case folder or in a parent folder of it. The builder must write MSH 2.2
   ASCII, the only format `gmshToFoam` reads. Gmsh physical group names
   become the OpenFOAM patch names. Copy `examples/geometry/common.py` next to
   the builder if you want its sizing helpers.
3. Copy the OpenFOAM tutorial closest to the new flow into
   `base/<template>/`:
   - `foamSearch $FOAM_TUTORIALS system/controlDict application` lists the
     solver each tutorial uses.
   - Rename `0` or `0.orig` to `0.org`.
   - Delete the tutorial's `Allrun`, `Allclean` and `blockMeshDict`.
   - Rename the boundary conditions in `0.org/*` to match your patch names.
4. Copy `meshCreate.sh.template` from
   `examples/annulus_stream-plane/base/annulus-2D/`. Change the mesh builder
   command and the patch types (`empty`, `wedge`, `wall`).
5. Get the case running with fixed values first, without parameters or
   templates.
6. Replace the values that should vary with parameters (see
   [Edit the case template](#3-edit-the-case-template)).
7. Add a `solverInfo` function object for the monitor, and function objects
   for the quantities you need (`forces`, `probes`, `fieldAverage`).
8. Test it from inside the base case folder:

   ```bash
   pyFoamPrepareCase.py cases/test --clone-case=base/<template> --values-string="{'endTime':0.01}"
   cd cases/test && pimpleFoam > log.pimpleFoam
   ```

To mesh with `blockMesh` instead of gmsh, keep the tutorial's `blockMeshDict`
and leave out `meshCreate.sh`. `pyFoamPrepareCase.py` runs `blockMesh` when
the case has a `blockMeshDict` and no mesh script.

## License

MIT. See [LICENSE](LICENSE).

This offering is not approved or endorsed by OpenCFD Limited, producer and
distributor of the OpenFOAM software via www.openfoam.com, and owner of the
OPENFOAM® and OpenCFD® trade marks.
