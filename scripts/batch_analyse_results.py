#!/usr/bin/env python3
"""Batch analysis of lid-driven cavity test results.

Given a directory of test runs named ``lid_driven_{CFL}_{particles}_{mesh}``,
this script computes the L1 profile errors and the wall-clock computation time
of every run with the helpers in :mod:`analyse_results` and produces, for each
varying parameter:

* a matplotlib figure of the error/time with all other varying parameters
  fixed,
* a matplotlib figure with one parameter on the x axis and one curve per value
  of another varying parameter,
* a pgfplots-compatible text table for every figure.

A parameter is considered varying when it takes more than one value across the
tests.  The text tables use the first line as a header of column names and one
row per point; multi-curve tables have one column per curve.

The reference profiles default to the PFEM3D lid-driven cavity lines shipped in
``results/PFEM3D_resultsLidDrivenRed`` and can be overridden with
``--reference COMPONENT=PATH``.

Passing ``--3d`` replaces the 2D plots by 3D surfaces whose x and y axes are
two varying parameters and whose z axis is the error or the computation time.
``--time-label`` selects the entry of ``timing_report.csv`` that is plotted.

The output directory is organised as::

    <output_dir>/
        error_analysis/
            summary/errors_summary.csv
            plots/<component>_<measure>/*.png
            data/<component>_<measure>/*.txt
            surface/                         # only with --3d
                plots/<component>_<measure>/*.png
                data/<component>_<measure>/*.txt
        computation_time/
            summary/computation_time_summary.csv
            plots/*.png
            data/*.txt
            surface/                         # only with --3d
                plots/*.png
                data/*.txt
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import numpy as np

# Matplotlib needs a writable configuration directory.  The default
# ``~/.config/matplotlib`` is not always writable (e.g. inside a sandbox), so
# fall back to a temporary directory before importing pyplot.
os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mplconfig-batch-analysis")
)
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent


def _load_analyse_results():
    """Import the sibling helper module regardless of the working directory."""
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    import analyse_results

    return analyse_results


ar = _load_analyse_results()


PARAM_NAMES = ("CFL", "particles", "mesh")
TEST_PATTERN = re.compile(
    r"^lid_driven_(?P<CFL>[^_]+)_(?P<particles>[^_]+)_(?P<mesh>[^_]+)$"
)
COMPONENTS = ("u", "v")
MEASURES = ("value", "derivative")
DEFAULT_REFERENCES = {
    "u": REPO_ROOT / "results/PFEM3D_resultsLidDrivenRed/vlineVertLidDrivenCavity.txt",
    "v": REPO_ROOT / "results/PFEM3D_resultsLidDrivenRed/vlineHorizLidDrivenCavity.txt",
}
TOTAL_TIME_LABEL = "total"


@dataclass(frozen=True)
class TestCase:
    """One test run and the values computed from its output."""

    name: str
    directory: Path
    params: dict[str, float]
    errors: dict[str, dict[str, float]]
    timing: dict[str, float] = field(default_factory=dict)
    total_time: float = float("nan")


def format_value(value: float | None) -> str:
    """Format a parameter value without a trailing ``.0`` for integers."""
    if value is None:
        return ""
    if float(value).is_integer():
        return str(int(value))
    return f"{value:g}"


def format_number(value: float) -> str:
    """Format a number for a pgfplots table with enough significant digits."""
    return f"{value:.12g}"


def parse_test_name(name: str) -> dict[str, float] | None:
    """Return the parameters encoded in a test directory name, or None."""
    match = TEST_PATTERN.match(name)
    if match is None:
        return None
    return {param: float(match.group(param)) for param in PARAM_NAMES}


def resolve_references(
    entries: Sequence[str], components: Sequence[str]
) -> dict[str, Path]:
    """Merge ``COMPONENT=PATH`` overrides with the built-in reference paths."""
    references = dict(DEFAULT_REFERENCES)
    for entry in entries:
        if "=" not in entry:
            raise ValueError(f"--reference expects COMPONENT=PATH, got {entry!r}")
        component, path = entry.split("=", 1)
        component = component.strip()
        if component not in COMPONENTS:
            raise ValueError(f"unknown component {component!r} in --reference")
        references[component] = Path(path)
    missing = [component for component in components if component not in references]
    if missing:
        raise ValueError(
            "missing reference for component(s): " + ", ".join(missing)
        )
    return {component: references[component] for component in components}


def load_reference(path: Path, time_used: float, reference_format: str):
    """Load a reference profile in the requested format."""
    if reference_format == "pfem3":
        return ar.load_reference_pfem3d(path, time_used)
    return ar.load_reference_csv(path)


def compute_errors(
    data_file: Path,
    points_file: Path,
    references: dict[str, Path],
    components: Sequence[str],
    norm_order: float,
    reference_format: str,
) -> dict[str, dict[str, float]]:
    """Compute the value and derivative errors of every requested component."""
    points = ar.load_statepoint_points(points_file)
    dim = points.shape[1]
    times, velocity = ar.load_statepoint_velocity(data_file, dim)
    points = ar.align_points_to_data(points, velocity.shape[1], points_file)
    time_used, velocity_at_t = ar.select_time(times, velocity, None)

    errors: dict[str, dict[str, float]] = {}
    for component in components:
        simulation = ar.extract_profile(
            points, velocity_at_t, ar.DEFAULT_LINES[component]
        )
        reference = load_reference(references[component], time_used, reference_format)
        errors[component] = ar.compute_error_measures(
            reference, simulation, norm_order
        )
    return errors


def load_timing(test_dir: Path) -> tuple[dict[str, float], float]:
    """Read the timing report of a test, returning its breakdown and total."""
    report = ar.load_timing_report(test_dir / "results" / "timing_report.csv")
    return report.components, report.total


def discover_tests(
    root: Path,
    references: dict[str, Path],
    components: Sequence[str],
    norm_order: float,
    reference_format: str,
) -> list[TestCase]:
    """Scan ``root`` and compute the values of every matching test directory."""
    tests: list[TestCase] = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue
        params = parse_test_name(entry.name)
        if params is None:
            continue
        data_file = entry / "results" / "table_velocity.txt"
        points_file = entry / "results" / "table_velocity_points.txt"
        if not data_file.is_file() or not points_file.is_file():
            print(
                f"warning: skipping {entry.name}: missing statepoint output",
                file=sys.stderr,
            )
            continue
        try:
            errors = compute_errors(
                data_file,
                points_file,
                references,
                components,
                norm_order,
                reference_format,
            )
        except (OSError, ValueError) as error:
            print(f"warning: skipping {entry.name}: {error}", file=sys.stderr)
            continue

        timing: dict[str, float] = {}
        total_time = float("nan")
        timing_file = entry / "results" / "timing_report.csv"
        if timing_file.is_file():
            try:
                timing, total_time = load_timing(entry)
            except (OSError, ValueError, KeyError) as error:
                print(
                    f"warning: {entry.name}: cannot read "
                    f"{timing_file.name}: {error}",
                    file=sys.stderr,
                )
        else:
            print(
                f"warning: {entry.name}: missing {timing_file.name}",
                file=sys.stderr,
            )

        tests.append(
            TestCase(
                name=entry.name,
                directory=entry,
                params=params,
                errors=errors,
                timing=timing,
                total_time=total_time,
            )
        )
    tests.sort(key=lambda test: tuple(test.params[param] for param in PARAM_NAMES))
    return tests


def varying_parameters(tests: Sequence[TestCase]) -> dict[str, list[float]]:
    """Return the parameters that take more than one value, with sorted values."""
    varying: dict[str, list[float]] = {}
    for param in PARAM_NAMES:
        values = sorted({test.params[param] for test in tests})
        if len(values) > 1:
            varying[param] = values
    return varying


def build_baseline(
    tests: Sequence[TestCase],
    varying: dict[str, list[float]],
    overrides: dict[str, float],
) -> dict[str, float]:
    """Choose the value held fixed for every parameter.

    Varying parameters default to their smallest value; constant parameters use
    the value found in the tests.  ``overrides`` takes precedence.
    """
    baseline: dict[str, float] = {}
    for param in PARAM_NAMES:
        if param in overrides:
            baseline[param] = overrides[param]
        elif param in varying:
            baseline[param] = varying[param][0]
        else:
            baseline[param] = tests[0].params[param]
    return baseline


def index_tests(tests: Sequence[TestCase]) -> dict[tuple[float, ...], TestCase]:
    """Index the tests by the tuple of their parameter values."""
    return {
        tuple(test.params[param] for param in PARAM_NAMES): test for test in tests
    }


def make_error_value(component: str, measure: str) -> Callable[[TestCase], float]:
    """Return a function extracting one error from a test."""

    def value_of(test: TestCase) -> float:
        return test.errors[component][measure]

    return value_of


def make_time_value(label: str) -> Callable[[TestCase], float]:
    """Return a function extracting one timing value from a test."""
    if label == TOTAL_TIME_LABEL:

        def value_of(test: TestCase) -> float:
            return test.total_time

    else:

        def value_of(test: TestCase) -> float:
            return test.timing.get(label, float("nan"))

    return value_of


def collect_curves(
    tests_by_key: dict[tuple[float, ...], TestCase],
    varying: dict[str, list[float]],
    baseline: dict[str, float],
    x_param: str,
    curve_param: str | None,
    value_of: Callable[[TestCase], float],
) -> dict[float | None, list[tuple[float, float]]]:
    """Collect ``(x, value)`` points for one or several curves.

    ``x_param`` varies along the abscissa.  When ``curve_param`` is given, one
    curve is produced per value of that parameter.  Every other parameter is
    held at its baseline value.
    """
    curve_values: list[float | None]
    if curve_param is not None:
        curve_values = list(varying[curve_param])
    else:
        curve_values = [None]

    curves: dict[float | None, list[tuple[float, float]]] = {}
    for curve_value in curve_values:
        points: list[tuple[float, float]] = []
        for x_value in varying[x_param]:
            key = []
            for param in PARAM_NAMES:
                if param == x_param:
                    key.append(x_value)
                elif param == curve_param:
                    key.append(curve_value)
                else:
                    key.append(baseline[param])
            test = tests_by_key.get(tuple(key))
            if test is not None:
                points.append((x_value, value_of(test)))
        curves[curve_value] = points
    return curves


def write_pgfplots_table(
    path: Path,
    x_param: str,
    curves: dict[float | None, list[tuple[float, float]]],
    curve_param: str | None,
    value_name: str,
) -> None:
    """Write a pgfplots-compatible table.

    The first line holds the column names.  A single-curve table has the
    columns ``x_param`` and ``value_name``.  A multi-curve table has the
    abscissa followed by one column per curve.
    """
    if curve_param is None:
        header = [x_param, value_name]
        rows = [
            [format_number(x), format_number(y)] for x, y in curves[None]
        ]
    else:
        curve_values = list(curves)
        header = [x_param] + [
            f"{curve_param}_{format_value(value)}" for value in curve_values
        ]
        x_values = sorted({x for points in curves.values() for x, _ in points})
        lookup = {value: dict(points) for value, points in curves.items()}
        rows = []
        for x in x_values:
            row = [format_number(x)]
            for value in curve_values:
                y = lookup[value].get(x)
                row.append(format_number(y) if y is not None else "nan")
            rows.append(row)

    with path.open("w") as handle:
        handle.write(" ".join(header) + "\n")
        for row in rows:
            handle.write(" ".join(row) + "\n")


def make_plot(
    output_base: Path,
    curves: dict[float | None, list[tuple[float, float]]],
    x_param: str,
    curve_param: str | None,
    value_label: str,
    fixed: dict[str, float],
    args: argparse.Namespace,
) -> None:
    """Draw one figure and save it next to the matching text table."""
    figure, axes = plt.subplots(figsize=(6.4, 4.2))
    for curve_value, points in curves.items():
        if not points:
            continue
        x_values = [point[0] for point in points]
        y_values = [point[1] for point in points]
        label = (
            f"{curve_param} = {format_value(curve_value)}"
            if curve_param is not None
            else None
        )
        axes.plot(
            x_values,
            y_values,
            linestyle="--",
            marker="o",
            linewidth=1.5,
            label=label,
        )

    axes.set_xlabel(x_param)
    axes.set_ylabel(value_label)
    title = f"{value_label} vs {x_param}"
    if fixed:
        title += "\n(" + ", ".join(
            f"{param} = {format_value(value)}" for param, value in fixed.items()
        ) + ")"
    axes.set_title(title, fontsize=10)
    if not args.linear_y:
        axes.set_yscale("log")
    if args.logx:
        axes.set_xscale("log")
    axes.grid(True, which="both", alpha=0.3)
    if curve_param is not None:
        axes.legend(title=curve_param, fontsize=8)
    figure.tight_layout()
    figure.savefig(
        output_base.parent / f"{output_base.name}.{args.plot_format}",
        dpi=args.dpi,
    )
    plt.close(figure)


def collect_surface(
    tests_by_key: dict[tuple[float, ...], TestCase],
    varying: dict[str, list[float]],
    baseline: dict[str, float],
    x_param: str,
    y_param: str,
    value_of: Callable[[TestCase], float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[float, float, float]]]:
    """Build the value grid over ``x_param`` and ``y_param``.

    Every other parameter is held at its baseline value.  Missing tests leave
    ``nan`` entries in the grid.
    """
    x_values = varying[x_param]
    y_values = varying[y_param]
    grid = np.full((len(y_values), len(x_values)), np.nan)
    points: list[tuple[float, float, float]] = []
    for iy, y_value in enumerate(y_values):
        for ix, x_value in enumerate(x_values):
            key = []
            for param in PARAM_NAMES:
                if param == x_param:
                    key.append(x_value)
                elif param == y_param:
                    key.append(y_value)
                else:
                    key.append(baseline[param])
            test = tests_by_key.get(tuple(key))
            if test is None:
                continue
            value = value_of(test)
            grid[iy, ix] = value
            points.append((x_value, y_value, value))
    return np.asarray(x_values), np.asarray(y_values), grid, points


def write_surface_table(
    path: Path,
    x_param: str,
    y_param: str,
    points: Sequence[tuple[float, float, float]],
    value_name: str,
) -> None:
    """Write an ``x y z`` table for a 3D surface."""
    with path.open("w") as handle:
        handle.write(f"{x_param} {y_param} {value_name}\n")
        for x_value, y_value, value in points:
            handle.write(
                f"{format_number(x_value)} {format_number(y_value)} "
                f"{format_number(value)}\n"
            )


def make_surface_plot(
    output_base: Path,
    x_values: np.ndarray,
    y_values: np.ndarray,
    grid: np.ndarray,
    x_param: str,
    y_param: str,
    value_label: str,
    fixed: dict[str, float],
    args: argparse.Namespace,
) -> None:
    """Draw a 3D surface of the value over two varying parameters."""
    figure = plt.figure(figsize=(7.5, 5.5))
    axes = cast(Axes3D, figure.add_subplot(111, projection="3d"))
    x_grid, y_grid = np.meshgrid(x_values, y_values)

    if not np.isnan(grid).any():
        surface = axes.plot_surface(
            x_grid,
            y_grid,
            grid,
            cmap="viridis",
            linewidth=0.2,
            edgecolor="k",
            alpha=0.9,
            antialiased=True,
        )
    else:
        mask = ~np.isnan(grid)
        surface = axes.plot_trisurf(
            x_grid[mask],
            y_grid[mask],
            grid[mask],
            cmap="viridis",
            linewidth=0.2,
            edgecolor="k",
            alpha=0.9,
        )

    axes.set_xlabel(x_param)
    axes.set_ylabel(y_param)
    axes.set_zlabel(value_label)
    title = f"{value_label} surface ({x_param}, {y_param})"
    if fixed:
        title += "\n(" + ", ".join(
            f"{param} = {format_value(value)}" for param, value in fixed.items()
        ) + ")"
    axes.set_title(title, fontsize=10)

    figure.colorbar(
        surface,
        ax=axes,
        shrink=0.6,
        pad=0.1,
        label=value_label,
    )
    figure.tight_layout()
    figure.savefig(
        output_base.parent / f"{output_base.name}.{args.plot_format}",
        dpi=args.dpi,
    )
    plt.close(figure)


def generate_2d_plots(
    output_dir: Path,
    subfolder: str | None,
    prefix: str,
    value_name: str,
    value_label: str,
    value_of: Callable[[TestCase], float],
    tests_by_key: dict[tuple[float, ...], TestCase],
    varying: dict[str, list[float]],
    baseline: dict[str, float],
    args: argparse.Namespace,
) -> int:
    """Write the single- and two-parameter plots for one quantity."""
    plot_dir = output_dir / "plots"
    data_dir = output_dir / "data"
    if subfolder is not None:
        plot_dir = plot_dir / subfolder
        data_dir = data_dir / subfolder
    plot_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    generated = 0
    for x_param in varying:
        # Single-parameter plot: every other varying parameter is fixed.
        fixed = {
            param: baseline[param]
            for param in varying
            if param != x_param
        }
        curves = collect_curves(
            tests_by_key, varying, baseline, x_param, None, value_of
        )
        output_name = f"{prefix}_vs_{x_param}"
        make_plot(
            plot_dir / output_name,
            curves,
            x_param,
            None,
            value_label,
            fixed,
            args,
        )
        write_pgfplots_table(
            data_dir / f"{output_name}.txt",
            x_param,
            curves,
            None,
            value_name,
        )
        generated += 1

        # Two-parameter plots: one curve per value of the other parameter.
        for curve_param in varying:
            if curve_param == x_param:
                continue
            fixed = {
                param: baseline[param]
                for param in varying
                if param not in (x_param, curve_param)
            }
            curves = collect_curves(
                tests_by_key,
                varying,
                baseline,
                x_param,
                curve_param,
                value_of,
            )
            output_name = f"{prefix}_vs_{x_param}_by_{curve_param}"
            make_plot(
                plot_dir / output_name,
                curves,
                x_param,
                curve_param,
                value_label,
                fixed,
                args,
            )
            write_pgfplots_table(
                data_dir / f"{output_name}.txt",
                x_param,
                curves,
                curve_param,
                value_name,
            )
            generated += 1
    return generated


def generate_surface_plots(
    output_dir: Path,
    subfolder: str | None,
    prefix: str,
    value_name: str,
    value_label: str,
    value_of: Callable[[TestCase], float],
    x_param: str,
    y_param: str,
    tests_by_key: dict[tuple[float, ...], TestCase],
    varying: dict[str, list[float]],
    baseline: dict[str, float],
    args: argparse.Namespace,
) -> int:
    """Write one 3D surface figure and table for one quantity."""
    plot_dir = output_dir / "surface" / "plots"
    data_dir = output_dir / "surface" / "data"
    if subfolder is not None:
        plot_dir = plot_dir / subfolder
        data_dir = data_dir / subfolder
    plot_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    fixed = {
        param: baseline[param]
        for param in varying
        if param not in (x_param, y_param)
    }
    x_values, y_values, grid, points = collect_surface(
        tests_by_key, varying, baseline, x_param, y_param, value_of
    )
    output_name = f"{prefix}_surface_{x_param}_{y_param}"
    make_surface_plot(
        plot_dir / output_name,
        x_values,
        y_values,
        grid,
        x_param,
        y_param,
        value_label,
        fixed,
        args,
    )
    write_surface_table(
        data_dir / f"{output_name}.txt",
        x_param,
        y_param,
        points,
        value_name,
    )
    return 1


def write_summary(
    path: Path,
    tests: Sequence[TestCase],
    components: Sequence[str],
    measures: Sequence[str],
) -> None:
    """Write every computed error to a single CSV file."""
    header = ["name", *PARAM_NAMES]
    for component in components:
        for measure in measures:
            header.append(f"{component}_{measure}")
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for test in tests:
            row = [test.name]
            row.extend(format_number(test.params[param]) for param in PARAM_NAMES)
            for component in components:
                for measure in measures:
                    row.append(format_number(test.errors[component][measure]))
            writer.writerow(row)


def write_time_summary(path: Path, tests: Sequence[TestCase]) -> None:
    """Write the total and per-section computation times to a CSV file."""
    labels = sorted({label for test in tests for label in test.timing})
    header = ["name", *PARAM_NAMES, "computation_time_total", *labels]
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for test in tests:
            row = [test.name]
            row.extend(format_number(test.params[param]) for param in PARAM_NAMES)
            row.append(format_number(test.total_time))
            for label in labels:
                row.append(format_number(test.timing.get(label, float("nan"))))
            writer.writerow(row)


def parse_baseline(entries: Sequence[str]) -> dict[str, float]:
    """Parse repeated ``PARAM=VALUE`` baseline overrides."""
    overrides: dict[str, float] = {}
    for entry in entries:
        if "=" not in entry:
            raise ValueError(f"--baseline expects PARAM=VALUE, got {entry!r}")
        param, value = entry.split("=", 1)
        param = param.strip()
        if param not in PARAM_NAMES:
            raise ValueError(
                f"unknown parameter {param!r} in --baseline; "
                f"expected one of {', '.join(PARAM_NAMES)}"
            )
        overrides[param] = float(value)
    return overrides


def resolve_time_series(
    tests: Sequence[TestCase], label: str
) -> tuple[str, str, str, Callable[[TestCase], float]]:
    """Return the prefix, value name, label and getter of a timing series."""
    if label == TOTAL_TIME_LABEL:
        return (
            "computation_time",
            "computation_time",
            "computation time [s]",
            make_time_value(TOTAL_TIME_LABEL),
        )
    available = sorted({key for test in tests for key in test.timing})
    if label not in available:
        raise ValueError(
            f"unknown --time-label {label!r}; available: "
            f"{', '.join([TOTAL_TIME_LABEL, *available])}"
        )
    safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", label)
    prefix = f"computation_time_{safe_label}"
    return (
        prefix,
        prefix,
        f"computation time ({label}) [s]",
        make_time_value(label),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Analyse a directory of lid-driven cavity tests: compute the L1 "
            "profile errors and the computation times, and write matplotlib "
            "figures plus pgfplots tables for every varying parameter."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  batch_analyse_results.py "
            "results/batch_lid_driven/results_lid_driven\n"
            "  batch_analyse_results.py results/batch_lid_driven/"
            "results_lid_driven --baseline particles=10 --linear-y\n"
            "  batch_analyse_results.py results/batch_lid_driven/"
            "results_lid_driven --3d --time-label pfem2_XIVS\n"
        ),
    )
    parser.add_argument(
        "root",
        type=Path,
        help="directory containing the lid_driven_* test directories",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="where to write the figures and tables (default: <root>/analysis)",
    )
    parser.add_argument(
        "--reference",
        action="append",
        default=[],
        metavar="COMPONENT=PATH",
        help="override the reference profile of one component, repeatable",
    )
    parser.add_argument(
        "--reference-format",
        choices=("pfem3", "csv"),
        default="pfem3",
        help="reference file format (default: pfem3)",
    )
    parser.add_argument(
        "-n",
        "--norm-order",
        type=float,
        default=1.0,
        help="order n of the Ln norm (default: 1, i.e. the L1 error)",
    )
    parser.add_argument(
        "--components",
        nargs="+",
        choices=COMPONENTS,
        default=list(COMPONENTS),
        help="velocity components to analyse (default: u v)",
    )
    parser.add_argument(
        "--measures",
        nargs="+",
        choices=MEASURES,
        default=list(MEASURES),
        help="error measures to analyse (default: value derivative)",
    )
    parser.add_argument(
        "--baseline",
        action="append",
        default=[],
        metavar="PARAM=VALUE",
        help=(
            "value held fixed for a parameter in the single-parameter plots "
            "(default: smallest value of each varying parameter)"
        ),
    )
    parser.add_argument(
        "--time-label",
        default=TOTAL_TIME_LABEL,
        metavar="LABEL",
        help=(
            "entry of timing_report.csv plotted as computation time; 'total' "
            "uses the level 0 row (default: total)"
        ),
    )
    parser.add_argument(
        "--plot-format",
        choices=("png", "pdf", "svg"),
        default="png",
        help="figure format (default: png)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="figure resolution for raster formats (default: 150)",
    )
    parser.add_argument(
        "--linear-y",
        action="store_true",
        help="use a linear y axis instead of the default logarithmic one",
    )
    parser.add_argument(
        "--logx",
        action="store_true",
        help="use a logarithmic x axis",
    )
    parser.add_argument(
        "--3d",
        dest="plot_3d",
        action="store_true",
        help=(
            "generate 3D surface plots for the error and the computation time "
            "(x and y are varying parameters, z is the value) instead of the "
            "2D plots; written under surface/"
        ),
    )
    parser.add_argument(
        "--3d-x",
        dest="axis_3d_x",
        default=None,
        metavar="PARAM",
        help="parameter on the 3D x axis (default: first varying parameter)",
    )
    parser.add_argument(
        "--3d-y",
        dest="axis_3d_y",
        default=None,
        metavar="PARAM",
        help="parameter on the 3D y axis (default: second varying parameter)",
    )
    return parser


def resolve_3d_axes(
    varying: dict[str, list[float]], args: argparse.Namespace
) -> tuple[str, str]:
    """Return the parameters used on the 3D x and y axes."""
    names = list(varying)
    x_param = args.axis_3d_x or names[0]
    y_param = args.axis_3d_y or names[1]
    for param in (x_param, y_param):
        if param not in varying:
            raise ValueError(
                f"3D axis parameter {param!r} is not varying; varying "
                f"parameter(s): {', '.join(names)}"
            )
    if x_param == y_param:
        raise ValueError("--3d-x and --3d-y must name different parameters")
    return x_param, y_param


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.norm_order <= 0.0:
        parser.error("--norm-order must be positive")
    if not args.root.is_dir():
        parser.error(f"not a directory: {args.root}")

    try:
        references = resolve_references(args.reference, args.components)
        overrides = parse_baseline(args.baseline)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print(f"scanning {args.root} ...", file=sys.stderr)
    tests = discover_tests(
        args.root,
        references,
        args.components,
        args.norm_order,
        args.reference_format,
    )
    if not tests:
        print(
            f"error: no lid_driven_* test with statepoint output found in {args.root}",
            file=sys.stderr,
        )
        return 1

    varying = varying_parameters(tests)
    baseline = build_baseline(tests, varying, overrides)
    tests_by_key = index_tests(tests)

    try:
        time_prefix, time_name, time_label, time_value = resolve_time_series(
            tests, args.time_label
        )
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    output_dir = args.output_dir or (args.root / "analysis")
    error_dir = output_dir / "error_analysis"
    time_dir = output_dir / "computation_time"

    error_summary_dir = error_dir / "summary"
    error_summary_dir.mkdir(parents=True, exist_ok=True)
    write_summary(
        error_summary_dir / "errors_summary.csv",
        tests,
        args.components,
        args.measures,
    )

    time_summary_dir = time_dir / "summary"
    time_summary_dir.mkdir(parents=True, exist_ok=True)
    write_time_summary(
        time_summary_dir / "computation_time_summary.csv", tests
    )

    print(
        f"{len(tests)} test(s); varying parameter(s): "
        + (", ".join(varying) if varying else "none"),
        file=sys.stderr,
    )
    if not varying:
        print(
            "warning: no parameter varies, so no figures were produced",
            file=sys.stderr,
        )
        return 0

    generated = 0
    if args.plot_3d:
        if len(varying) < 2:
            print(
                "error: --3d needs at least two varying parameters",
                file=sys.stderr,
            )
            return 1
        try:
            x_param, y_param = resolve_3d_axes(varying, args)
        except ValueError as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
        for component in args.components:
            for measure in args.measures:
                prefix = f"{component}_{measure}"
                generated += generate_surface_plots(
                    error_dir,
                    prefix,
                    prefix,
                    "error",
                    f"L1 error ({component}, {measure})",
                    make_error_value(component, measure),
                    x_param,
                    y_param,
                    tests_by_key,
                    varying,
                    baseline,
                    args,
                )
        generated += generate_surface_plots(
            time_dir,
            None,
            time_prefix,
            time_name,
            time_label,
            time_value,
            x_param,
            y_param,
            tests_by_key,
            varying,
            baseline,
            args,
        )
    else:
        for component in args.components:
            for measure in args.measures:
                prefix = f"{component}_{measure}"
                generated += generate_2d_plots(
                    error_dir,
                    prefix,
                    prefix,
                    "error",
                    f"L1 error ({component}, {measure})",
                    make_error_value(component, measure),
                    tests_by_key,
                    varying,
                    baseline,
                    args,
                )
        generated += generate_2d_plots(
            time_dir,
            None,
            time_prefix,
            time_name,
            time_label,
            time_value,
            tests_by_key,
            varying,
            baseline,
            args,
        )

    print(f"wrote {generated} figure(s) and table(s) to {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
