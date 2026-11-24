#!/usr/bin/env python3
"""Error and timing measures for the statepoint extractor output.

The statepoint extractor (src/common/extractors/extractor_statepoint.cpp)
writes two comma separated files:

    <name>.txt         t, u1x, u1y, [u1z,] u2x, ...
    <name>_points.txt  idx, x, y[, z]

This script extracts one velocity component along a line of the point cloud
and compares it with a reference profile using the Ln norm

    ||f||_n = ( integral |f|^n ds ) ** (1/n)

applied both to the profile and to its derivative along the line.  The result
is the relative error ||f - f_ref||_n / ||f_ref||_n.

The reference is provided as a two column file (abscissa, value) through
REFERENCE_LOADERS.  Adding another code means writing a function that returns
a Profile1D and registering it in that dictionary.

The wall-clock timing report written next to the results

    timing_report.csv    level, label, time_s, percent

is read by :func:`load_timing_report`, which returns the total run time and
its per-section breakdown.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np


AXES = {"x": 0, "y": 1, "z": 2}
COMPONENTS = {"u": 0, "v": 1, "w": 2}


@dataclass(frozen=True)
class Profile1D:
    """A scalar function of one coordinate.

    Attributes
    ----------
    s:
        Abscissa, shape (N,), strictly increasing.
    values:
        Function values, shape (N,), on the same grid.
    """

    s: np.ndarray
    values: np.ndarray


@dataclass(frozen=True)
class LineSpec:
    """Description of the line along which a profile is sampled.

    Attributes
    ----------
    component:
        Velocity component to keep, one of "u", "v", "w".
    along:
        Coordinate the profile is a function of, one of "x", "y", "z".
    fixed:
        Coordinates held constant, e.g. {"x": 0.5} for u(y) at x = 0.5.
    tol:
        Absolute tolerance used to match the fixed coordinates.
    """

    component: str
    along: str
    fixed: dict[str, float]
    tol: float = 1e-8


DEFAULT_LINES = {
    "u": LineSpec(component="u", along="y", fixed={"x": 0.5}),
    "v": LineSpec(component="v", along="x", fixed={"y": 0.5}),
    "w": LineSpec(component="w", along="y", fixed={"x": 0.5}),
}


def load_statepoint_points(points_file: Path) -> np.ndarray:
    """Load the points file and return the coordinates as an (N, dim) array.

    The first column written by the extractor is a point index; it is ignored.
    The number of remaining columns (2 or 3) gives the dimension.
    """
    data = np.atleast_2d(np.loadtxt(points_file, delimiter=","))
    if data.size == 0:
        raise ValueError(f"points file is empty: {points_file}")
    if data.shape[1] not in (3, 4):
        raise ValueError(
            f"points file must have 3 (2D) or 4 (3D) columns, "
            f"got {data.shape[1]}: {points_file}"
        )
    return data[:, 1:]


def load_statepoint_velocity(
    data_file: Path, dim: int
) -> tuple[np.ndarray, np.ndarray]:
    """Load the data file of the extractor.

    Returns
    -------
    times:
        Export times, shape (T,).  These are the actual simulation times, not
        the nominal write grid.
    velocity:
        Velocity at every point, shape (T, N, dim).  The row layout is
        ``t, u1x, u1y, [u1z,] u2x, ...`` and is reshaped to one vector per
        point.
    """
    if dim not in (2, 3):
        raise ValueError(f"dimension must be 2 or 3, got {dim}")
    data = np.atleast_2d(np.loadtxt(data_file, delimiter=","))
    if data.size == 0:
        raise ValueError(f"data file is empty: {data_file}")
    ncols = data.shape[1]
    if ncols < 1 + dim:
        raise ValueError(
            f"data file has {ncols} columns, too few for a {dim}D velocity: {data_file}"
        )
    if (ncols - 1) % dim != 0:
        raise ValueError(
            f"data file has {ncols} columns, which is not 1 + N*{dim}: {data_file}"
        )
    n_points = (ncols - 1) // dim
    times = data[:, 0]
    velocity = data[:, 1:].reshape(data.shape[0], n_points, dim)
    return times, velocity


def align_points_to_data(
    points: np.ndarray, n_points: int, points_file: Path
) -> np.ndarray:
    """Return the coordinate block that matches the data file.

    The extractor opens both output files in append mode, so a rerun without
    deleting the old results leaves repeated coordinate blocks.  Identical
    blocks are harmless: the first one is used and a warning is printed.
    Differing blocks are ambiguous and raise an error.
    """
    if points.shape[0] == n_points:
        return points
    if n_points > 0 and points.shape[0] % n_points == 0:
        n_blocks = points.shape[0] // n_points
        blocks = points.reshape(n_blocks, n_points, points.shape[1])
        if np.allclose(blocks, blocks[0]):
            print(
                f"warning: {points_file} contains {n_blocks} identical point blocks; "
                "using the first one",
                file=sys.stderr,
            )
            return blocks[0]
    raise ValueError(
        f"points file has {points.shape[0]} rows but the data file implies "
        f"{n_points} points; the extractor appends to existing files, so delete "
        "the old results before rerunning"
    )


def select_time(
    times: np.ndarray, velocity: np.ndarray, time: float | None = None
) -> tuple[float, np.ndarray]:
    """Select the row closest to ``time``, or the last row when it is None.

    Append-mode files may contain several runs, so times can repeat; the
    nearest match across the whole file is used.
    """
    if times.size == 0:
        raise ValueError("data file contains no time rows")
    if time is None:
        index = times.size - 1
    else:
        index = int(np.argmin(np.abs(times - time)))
    return float(times[index]), velocity[index]


def extract_profile(
    points: np.ndarray, velocity_at_t: np.ndarray, line: LineSpec
) -> Profile1D:
    """Extract one velocity component along a line of the point cloud.

    Points are selected by coordinate, not by index range, so one points file
    holding several lines works regardless of order or point count.  Points
    sharing an abscissa (the centre (0.5, 0.5) lies on both centre lines) are
    reduced to one.
    """
    if velocity_at_t.shape != points.shape:
        raise ValueError(
            f"velocity shape {velocity_at_t.shape} does not match points shape "
            f"{points.shape}"
        )
    if line.component not in COMPONENTS:
        raise ValueError(f"unknown velocity component {line.component!r}")
    if line.along not in AXES:
        raise ValueError(f"unknown profile coordinate {line.along!r}")
    if COMPONENTS[line.component] >= points.shape[1]:
        raise ValueError(
            f"component {line.component!r} is not available in "
            f"{points.shape[1]}D"
        )

    mask = np.ones(points.shape[0], dtype=bool)
    for axis, value in line.fixed.items():
        if axis not in AXES:
            raise ValueError(f"unknown fixed coordinate {axis!r}")
        index = AXES[axis]
        if index >= points.shape[1]:
            raise ValueError(
                f"line fixes {axis} = {value} but the points are "
                f"{points.shape[1]}D"
            )
        mask &= np.isclose(points[:, index], value, rtol=0.0, atol=line.tol)
    if not np.any(mask):
        raise ValueError(
            f"line {line!r} selected no points; check the coordinates and the "
            "line position"
        )

    s = points[mask, AXES[line.along]]
    values = velocity_at_t[mask, COMPONENTS[line.component]]
    s, first = np.unique(s, return_index=True)
    values = values[first]
    if s.size < 2:
        raise ValueError(
            f"line {line!r} selected {s.size} point(s); at least 2 are required"
        )
    return Profile1D(s=s, values=values)


def load_simulation_profile(
    data_file: Path,
    points_file: Path,
    component: str,
    time: float | None = None,
    dim: int | None = None,
    line: LineSpec | None = None,
) -> Profile1D:
    """Load a simulation profile for one component in one call."""
    points = load_statepoint_points(points_file)
    if dim is None:
        dim = int(points.shape[1])
    if dim != points.shape[1]:
        raise ValueError(
            f"dimension {dim} does not match the {points.shape[1]}D points file"
        )
    times, velocity = load_statepoint_velocity(data_file, dim)
    points = align_points_to_data(points, velocity.shape[1], points_file)
    _, velocity_at_t = select_time(times, velocity, time)
    return extract_profile(points, velocity_at_t, line or DEFAULT_LINES[component])


def load_reference_csv(path: Path) -> Profile1D:
    """Load a reference profile from a two column ``s, value`` CSV file."""
    data = np.atleast_2d(np.loadtxt(path, delimiter=","))
    if data.size == 0:
        raise ValueError(f"reference file is empty: {path}")
    if data.shape[1] != 2:
        raise ValueError(
            f"reference file must have 2 columns (s, value), "
            f"got {data.shape[1]}: {path}"
        )
    order = np.argsort(data[:, 0], kind="stable")
    s = data[order, 0]
    values = data[order, 1]
    if s.size < 2:
        raise ValueError(f"reference file needs at least 2 rows: {path}")
    if not np.all(np.diff(s) > 0.0):
        raise ValueError(
            f"reference abscissa must be strictly increasing after sorting: {path}"
        )
    return Profile1D(s=s, values=values)

def load_reference_pfem3d(path: Path, time: float | None = None) -> Profile1D:
    """Load a PFEM3D line file ``t, x1, y1, f1, x2, y2, f2, ...``.

    The remaining columns are (x, y, value) triplets for every sample point of
    one line.  The profile abscissa is inferred from the triplets: a constant
    x means u(y), a constant y means v(x).  The row closest to ``time`` is
    used, or the last row when ``time`` is None.
    """
    data = np.atleast_2d(np.loadtxt(path, delimiter=","))
    if data.size == 0:
        raise ValueError(f"reference file is empty: {path}")
    if (data.shape[1] - 1) % 3 != 0:
        raise ValueError(
            f"reference file needs 1 + 3N columns (t, x, y, value, ...), "
            f"got {data.shape[1]}: {path}"
        )
    row = data[-1] if time is None else data[int(np.argmin(np.abs(data[:, 0] - time)))]
    points = row[1:].reshape(-1, 3)
    x, y, values = points[:, 0], points[:, 1], points[:, 2]

    span_x = float(np.ptp(x))
    span_y = float(np.ptp(y))
    if span_x < 1e-12 and span_y > 0.0:
        s = y                       # x constant -> u(y) on x = 0.5
    elif span_y < 1e-12 and span_x > 0.0:
        s = x                       # y constant -> v(x) on y = 0.5
    else:
        raise ValueError(f"cannot infer the profile axis in {path}: neither x nor y is constant")

    order = np.argsort(s, kind="stable")
    s = s[order]
    values = values[order]
    if s.size < 2 or not np.all(np.diff(s) > 0.0):
        raise ValueError(f"reference abscissa is not strictly increasing: {path}")
    return Profile1D(s=s, values=values)

REFERENCE_LOADERS: dict[str, Callable[[Path], Profile1D]] = {
    "csv": load_reference_csv,
    "pfem3": load_reference_pfem3d,
}

# To add the loader of another code, write a function returning a Profile1D
# with a strictly increasing abscissa and register it:
#
# def load_reference_mycode(path: Path) -> Profile1D:
#     data = ...  # read the file of that code
#     return Profile1D(s=s, values=values)
#
# REFERENCE_LOADERS["mycode"] = load_reference_mycode


@dataclass(frozen=True)
class TimingReport:
    """Wall-clock timings read from a ``timing_report.csv`` file.

    Attributes
    ----------
    total:
        Time of the root (level 0) entry, i.e. the whole run.
    components:
        Time of every labelled section (level 1 and deeper), keyed by label.
    """

    total: float
    components: dict[str, float]


def load_timing_report(path: Path) -> TimingReport:
    """Read a ``timing_report.csv`` file.

    The file contains the columns ``level, label, time_s, percent``.  The level
    0 row is the total run time; the remaining rows break it down by label.
    """
    total: float | None = None
    components: dict[str, float] = {}
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle, skipinitialspace=True)
        for row in reader:
            if not row or row.get("label") is None:
                continue
            level = int(row["level"])
            label = row["label"].strip()
            time_s = float(row["time_s"])
            if level == 0:
                if total is None:
                    total = time_s
            else:
                components[label] = time_s
    if total is None:
        raise ValueError(f"no level 0 entry in timing report: {path}")
    return TimingReport(total=total, components=components)


def load_total_time(path: Path) -> float:
    """Return only the total wall-clock time of a ``timing_report.csv``."""
    return load_timing_report(path).total


def derivative(profile: Profile1D) -> Profile1D:
    """Differentiate a profile with second order finite differences."""
    if profile.s.size < 2:
        raise ValueError("cannot differentiate a profile with fewer than 2 points")
    return Profile1D(s=profile.s, values=np.gradient(profile.values, profile.s))


def integrate(s: np.ndarray, values: np.ndarray) -> float:
    """Trapezoidal integral, compatible with numpy before and after 2.0."""
    trapezoid = getattr(np, "trapezoid", None)
    if trapezoid is None:
        trapezoid = np.trapz
    return float(trapezoid(values, s))


def ln_norm(profile: Profile1D, n: float) -> float:
    """True Ln norm ``( integral |f|^n ds ) ** (1/n)``.

    The absolute value and the ``1/n`` root are part of the definition even
    when the measure is written without them in the source formulas.
    """
    if n <= 0.0:
        raise ValueError(f"norm order must be positive, got {n}")
    integral = integrate(profile.s, np.abs(profile.values) ** n)
    if integral < 0.0:
        raise ValueError("negative integral in the Ln norm")
    return integral ** (1.0 / n)


def normed_error(reference: Profile1D, simulation: Profile1D, n: float) -> float:
    """Relative Ln error between a reference and a simulation profile.

    When the grids differ, the simulation is interpolated onto the reference
    abscissa.  The simulation must cover the whole reference range.
    """
    reference_norm = ln_norm(reference, n)
    if reference_norm == 0.0:
        raise ValueError(
            "reference profile has zero Ln norm; the relative error is undefined"
        )
    simulation_values = simulation.values
    if simulation.s.shape != reference.s.shape or not np.allclose(
        simulation.s, reference.s
    ):
        if simulation.s.size < 2:
            raise ValueError("simulation profile needs at least 2 points")
        if (
            reference.s.min() < simulation.s.min()
            or reference.s.max() > simulation.s.max()
        ):
            raise ValueError(
                f"simulation profile covers [{simulation.s.min()}, "
                f"{simulation.s.max()}] but the reference needs "
                f"[{reference.s.min()}, {reference.s.max()}]"
            )
        simulation_values = np.interp(
            reference.s, simulation.s, simulation.values
        )
    difference = Profile1D(s=reference.s, values=simulation_values - reference.values)
    return ln_norm(difference, n) / reference_norm


def compute_error_measures(
    reference: Profile1D, simulation: Profile1D, n: float
) -> dict[str, float]:
    """Return the relative Ln errors of the profile and of its derivative."""
    return {
        "value": normed_error(reference, simulation, n),
        "derivative": normed_error(
            derivative(reference), derivative(simulation), n
        ),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare a velocity profile written by the statepoint extractor "
            "with a reference profile using relative Ln norms."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  analyse_results.py results/table_velocity.txt "
            "results/table_velocity_points.txt \\\n"
            "      --reference u=ref_u.csv --reference v=ref_v.csv -n 2\n"
            "  analyse_results.py data.txt points.txt --components u "
            "--reference u=ref_u.csv --output json\n"
        ),
    )
    parser.add_argument(
        "sim_data",
        type=Path,
        help="data file written by the extractor, e.g. table_velocity.txt",
    )
    parser.add_argument(
        "sim_points",
        type=Path,
        help="points file written by the extractor, e.g. table_velocity_points.txt",
    )
    parser.add_argument(
        "--components",
        nargs="+",
        choices=sorted(COMPONENTS),
        default=["u", "v"],
        help="velocity components to compare (default: u v)",
    )
    parser.add_argument(
        "--reference",
        action="append",
        default=[],
        metavar="COMPONENT=PATH",
        help=(
            "reference profile for one component, repeatable; "
            "every requested component needs one"
        ),
    )
    parser.add_argument(
        "--reference-format",
        choices=sorted(REFERENCE_LOADERS),
        default="csv",
        help="reference file format (default: csv)",
    )
    parser.add_argument(
        "-n",
        "--norm-order",
        type=float,
        default=2.0,
        help="order n of the Ln norm (default: 2)",
    )
    parser.add_argument(
        "--time",
        type=float,
        default=None,
        help="time to sample, nearest export time (default: last row)",
    )
    parser.add_argument(
        "--u-line-at",
        type=float,
        default=0.5,
        metavar="X",
        help="x coordinate of the u(y) line (default: 0.5)",
    )
    parser.add_argument(
        "--v-line-at",
        type=float,
        default=0.5,
        metavar="Y",
        help="y coordinate of the v(x) line (default: 0.5)",
    )
    parser.add_argument(
        "--z",
        type=float,
        default=0.0,
        help="z coordinate of the lines in 3D (default: 0.0)",
    )
    parser.add_argument(
        "--dim",
        choices=("auto", "2", "3"),
        default="auto",
        help="spatial dimension (default: auto from the points file)",
    )
    parser.add_argument(
        "--output",
        choices=("text", "json"),
        default="text",
        help="result format (default: text)",
    )
    return parser


def parse_references(
    entries: Sequence[str], components: Sequence[str]
) -> dict[str, Path]:
    """Parse repeated ``COMPONENT=PATH`` arguments."""
    references: dict[str, Path] = {}
    for entry in entries:
        if "=" not in entry:
            raise ValueError(
                f"--reference expects COMPONENT=PATH, got {entry!r}"
            )
        component, path = entry.split("=", 1)
        component = component.strip()
        if component not in COMPONENTS:
            raise ValueError(f"unknown component {component!r} in --reference")
        if component not in components:
            raise ValueError(
                f"reference given for component {component!r}, which is not in "
                "--components"
            )
        if component in references:
            raise ValueError(f"duplicate --reference for component {component!r}")
        references[component] = Path(path)
    missing = [component for component in components if component not in references]
    if missing:
        raise ValueError(
            "missing reference for component(s): " + ", ".join(missing)
        )
    return references


def resolve_dim(points: np.ndarray, dim_option: str) -> int:
    """Return the dimension, validating an explicit ``--dim`` against the file."""
    file_dim = points.shape[1]
    if dim_option == "auto":
        return file_dim
    dim = int(dim_option)
    if dim != file_dim:
        raise ValueError(
            f"--dim {dim} does not match the {file_dim}D points file"
        )
    return dim


def build_lines(args: argparse.Namespace, dim: int) -> dict[str, LineSpec]:
    """Build the line specification of every requested component."""
    lines = {}
    for component in args.components:
        base = DEFAULT_LINES[component]
        fixed = dict(base.fixed)
        if component == "u":
            fixed["x"] = args.u_line_at
        elif component == "v":
            fixed["y"] = args.v_line_at
        if dim == 3:
            fixed["z"] = args.z
        lines[component] = LineSpec(
            component=base.component, along=base.along, fixed=fixed, tol=base.tol
        )
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.norm_order <= 0.0:
        parser.error("--norm-order must be positive")

    try:
        references = parse_references(args.reference, args.components)
        points = load_statepoint_points(args.sim_points)
        dim = resolve_dim(points, args.dim)
        times, velocity = load_statepoint_velocity(args.sim_data, dim)
        points = align_points_to_data(points, velocity.shape[1], args.sim_points)
        time_used, velocity_at_t = select_time(times, velocity, args.time)
        lines = build_lines(args, dim)
        errors = {}
        for component in args.components:
            simulation = extract_profile(points, velocity_at_t, lines[component])
            if args.reference_format == "pfem3":
                reference = load_reference_pfem3d(references[component], time_used)
            else:
                reference = load_reference_csv(references[component])
            errors[component] = compute_error_measures(
                reference, simulation, args.norm_order
            )
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    if args.output == "json":
        print(
            json.dumps(
                {
                    "time": time_used,
                    "norm_order": args.norm_order,
                    "errors": errors,
                },
                indent=2,
            )
        )
    else:
        print(f"simulation data  : {args.sim_data}")
        print(f"simulation points: {args.sim_points}")
        print(f"time used        : {time_used:.8g}")
        print(f"norm order       : {args.norm_order:g}")
        for component in args.components:
            print(f"component {component} (reference: {references[component]})")
            for measure in ("value", "derivative"):
                print(
                    f"error_{component}_{measure:<10} "
                    f"{errors[component][measure]:.8e}"
                )
    return 0


if __name__ == "__main__":
    sys.exit(main())
