# Statepoint extractor note

`scripts/python/statepoint_errors.py` compares velocity profiles written by the
statepoint extractor with reference profiles. This note shows how to configure
the extractor for the usual lid-driven check: `u(y)` at `x = 0.5` and `v(x)` at
`y = 0.5`.

The extractor is PFEM2 only. It is filled by the user hook
`USERINFO::fillExtractor_statepoint` (structure `EXTRACTORSTATEPOINT_INFO` in
`src/common/extractors/extractor_structures.h`).

## 2D setup

Add this to `input_files/userinput.h`, based on
`examples/pfem2_2D_lidDriven/input_files/userinput.h`:

```cpp
PetscBool fillExtractor_statepoint(EXTRACTORSTATEPOINT_INFO & extractor) override
{
    extractor.fileName  = "table_velocity.txt";   // points file becomes table_velocity_points.txt
    extractor.directory = "../results";           // no trailing '/'
    extractor.dt        = 0.25;                   // write period
    extractor.states    = "velocity";

    const std::size_t nPts = 101;                 // points per line (may differ per line)
    const PetscScalar h    = 1.0 / (PetscScalar)(nPts - 1);
    extractor.coordinates.resize(2 * nPts * 2);   // 2 lines * nPts points * 2 coords

    // line 1: x = 0.5, y from 0 to 1  -> u(y)
    for (std::size_t i = 0; i < nPts; ++i) {
        extractor.coordinates[2*i + 0] = 0.5;
        extractor.coordinates[2*i + 1] = h * (PetscScalar)i;
    }
    // line 2: y = 0.5, x from 0 to 1  -> v(x); offset = nPts*2 (2 coords per point)
    const std::size_t off = nPts * 2;
    for (std::size_t i = 0; i < nPts; ++i) {
        extractor.coordinates[off + 2*i + 0] = h * (PetscScalar)i;
        extractor.coordinates[off + 2*i + 1] = 0.5;
    }
    return PETSC_TRUE;
}
```

The order of the two lines does not matter: the script selects points by
coordinate, not by index. The centre point `(0.5, 0.5)` belongs to both lines
and is written twice; the script keeps one copy.

`fileName` must contain a dot. Without one the extractor writes
`<name>_special.txt` instead of `<name>_points.txt`, which the script does not
read.

## 3D setup

Use three coordinates per point and an offset of `nPts*3`:

```cpp
    extractor.coordinates.resize(2 * nPts * 3);

    for (std::size_t i = 0; i < nPts; ++i) {          // x = 0.5, z = zPlane
        extractor.coordinates[3*i + 0] = 0.5;
        extractor.coordinates[3*i + 1] = h * (PetscScalar)i;
        extractor.coordinates[3*i + 2] = zPlane;
    }
    const std::size_t off = nPts * 3;                 // 3 coords per point
    for (std::size_t i = 0; i < nPts; ++i) {          // y = 0.5, z = zPlane
        extractor.coordinates[off + 3*i + 0] = h * (PetscScalar)i;
        extractor.coordinates[off + 3*i + 1] = 0.5;
        extractor.coordinates[off + 3*i + 2] = zPlane;
    }
```

`zPlane` must equal the plane of the points and the `--z` argument of the
script. The script default is `--z 0.0`; the 3D lid-driven example uses
`z = 0.25`, so pass `--z 0.25` for that case.

Do not copy the second-loop offset from
`runs/lid_driven_base_cluster/input_files/userinput.h`: it uses
`offset = numOfPoints_t_x` instead of `numOfPoints_t_x * 3`. The second block
then starts inside the first one, overwrites its tail and leaves the last
entries at zero.

## Output files

Both files are comma separated with fixed notation and eight decimals, opened
in append mode, and written by rank 0 only.

Data file (`table_velocity.txt`), one row per export time:

```
t, u1x, u1y, [u1z,] u2x, u2y, [u2z,] ...
```

2D has `1 + 2N` columns, 3D has `1 + 3N`. `t` is the actual simulation time
(`simTime`), not the nominal write grid; `dt` only sets the write period.

Points file (`table_velocity_points.txt`), one row per point:

```
idx, x, y[, z]
```

The first column is the point index, written as a float. The script ignores it
and infers the dimension from the remaining columns (2 or 3).

## Caveats

- The extractor reads the previous-step velocity
  (`getNodalLocalVecPrevVelocitiesRead`), so a row at time `t` holds the
  velocity of the step before `t`.
- Points outside the mesh stay at zero. A point lying on an MPI rank boundary
  can be found by several ranks and is summed by `MPI_Reduce`, which doubles
  its value. Use a mesh partition that does not split the sampled lines, or
  accept the artefact.
- Files are appended, so delete `results/table_velocity.txt` and
  `results/table_velocity_points.txt` before a fresh run. With repeated
  identical point blocks the script warns and uses the first block; differing
  blocks raise an error. Repeated time rows are accepted, and the script uses
  the row nearest to `--time` (the last row by default).
- Coordinates are matched with an absolute tolerance of `1e-8`. Keep the line
  coordinates exactly representable (multiples of `1/(nPts-1)` are fine with
  the eight written decimals for `nPts = 101`).

## Usage

Reference files are two columns `s, value`: `y, u` for the u profile and
`x, v` for the v profile.

```sh
python scripts/python/statepoint_errors.py \
    results/table_velocity.txt results/table_velocity_points.txt \
    --reference u=ghia_u.csv --reference v=ghia_v.csv -n 2
```

The output lists `error_<component>_value` and `error_<component>_derivative`,
the relative Ln errors of the profile and of its derivative. Use `--time T` to
pick an earlier export time, `--output json` for machine-readable results, and
`--u-line-at` / `--v-line-at` when the lines are not at `0.5`.

To read another code's reference file, add a loader returning a `Profile1D`
(strictly increasing abscissa, same length as the values) and register it in
`REFERENCE_LOADERS` at the top of the script; the commented stub shows the
pattern.
