# Ideas

Features considered for the package but not started.

## foam-stale: list notebooks and documents that are out of date

A notebook is out of date when its cases changed after it last ran (mesh rebuilt, case rerun, parameters changed).
A document is out of date when a file it cites was renamed, removed or changed. Today neither is recorded, so the
only sign is a number in a saved output that no longer matches the case.

### Check 1: notebook against its cases

- The package keeps a list of every case read in the kernel by `post.read_case`, `post.read_patch`,
  `post.case_parameters`, `shear.volume_samples` and `monitor.find_series`.
- One call at the end of a notebook, such as `post.stamp()`, writes `<notebook>.inputs.json` beside it. For each case
  it records the latest time folder, the modification time and size of `constant/polyMesh/points` and of the latest
  results, and a hash of `PyFoamPrepareCaseParameters`. The notebook name comes from VS Code's `__vsc_ipynb_file__`,
  or is passed as an argument.
- `foam-stale <folder>` compares each stamp with the cases on disk and lists the notebooks whose cases changed, the
  notebooks whose cases no longer exist, and the notebooks with no stamp.

### Check 2: document against the files it cites

`foam-stale` also reads the `.md` files and the markdown cells of notebooks, collects the file names in backticks and
links, and lists:

- names that no longer exist;
- cited files with a git commit newer than the last commit of the citing document;
- documents that cite a notebook flagged by check 1.

### Limits

- A sentence that quotes a result which moved to another notebook is not caught while the cited file still exists and
  is unchanged. The check narrows what to reread; it does not replace reading.
- Searching code cells for `cases/...` strings instead of stamping was rejected: it misses paths built at run time,
  and saving a prose edit updates the notebook's modification time, which hides staleness.
