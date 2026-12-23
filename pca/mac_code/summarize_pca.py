#!/usr/bin/env python3
"""Summarize completed standalone PCA runs without changing benchmark records.

Example (run only after both benchmarks finish)::

    python summarize_pca.py --results-root ../results --output ../analysis

The default results root is resolved relative to this script. Both empirical
band selections must have completed manifests; incomplete runs fail explicitly.
This program reads numerical results, never opens benchmark stores, and does
not rerun PCA or modify the frozen six-task configuration selector.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


TIME_METRICS = ("open_s", "materialize_s", "pca_s", "total_s")
ZERO_ERROR_METRICS = (
    "mean_relative_error", "variance_relative_error",
    "variance_ratio_relative_error", "covariance_relative_error",
    "orthogonality_frobenius_error", "normalized_eigen_equation_residual",
    "measured_path_component_relative_error", "measured_path_score_relative_error",
)
GROUP_ERROR_METRICS = (
    "aligned_component_relative_error", "subspace_projector_frobenius_error",
    "aligned_score_relative_error",
)
REQUIRED_FILES = (
    "manifest.json", "summary.csv", "validation.json", "reference_pca.npz",
    "rawtimings.csv", "memory.csv",
)


def load_json(path):
    return json.loads(path.read_text())


def load_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def number(row, field):
    value = float(row[field])
    if not np.isfinite(value):
        raise ValueError(f"Nonfinite {field}: {row}")
    return value


def span(values, ids):
    values = np.asarray(values, dtype=float)
    low, high = int(np.argmin(values)), int(np.argmax(values))
    return {
        "min": float(values[low]), "max": float(values[high]),
        "median_across_conditions": float(np.median(values)),
        "min_condition": ids[low], "max_condition": ids[high],
    }


def condition_label(condition):
    if condition["backend"] == "npy":
        return "NumPy .npy"
    return " × ".join(str(value) for value in condition["chunks"])


SUPPORTED_MEMORY_METHODS = {
    "Linux": "Linux /proc/self/status VmHWM",
    "Darwin": "resource.ru_maxrss via low-memory supervisor",
}


def platform_family(environment):
    """Classify recorded execution metadata, never the reporting host."""
    recorded = environment.get("platform", "")
    if recorded.startswith("Linux"):
        return "Linux"
    if recorded.startswith(("Darwin", "macOS")):
        return "Darwin"
    raise ValueError(f"Unsupported recorded PCA execution platform: {recorded!r}")


def validate_reporting_scope(runs):
    """Require one supported, complete session with its actual RSS source."""
    if len(runs) != 2 or [run["shape_c_y_x"][0] for run in runs] != [64, 220]:
        raise ValueError("Provide first the 64-band run and then the 220-band run")
    if any(run["timing_blocks"] != 20 or run["memory_repeats"] != 3 for run in runs):
        raise ValueError("Reporting templates require 20 timing blocks and three memory workers")
    families = [platform_family(run["environment"]) for run in runs]
    if len(set(families)) != 1:
        raise ValueError("Do not pool PCA runs from different execution platforms")
    # A single report describes one recorded execution environment. Python/package
    # differences must be reported in separate reports, even on the same platform.
    keys = ("platform", "machine", "python", "packages")
    first = runs[0]["environment"]
    if any(any(run["environment"].get(key) != first.get(key) for key in keys)
           for run in runs[1:]):
        raise ValueError("PCA selections have different recorded execution environments")
    family = families[0]
    expected_method = SUPPORTED_MEMORY_METHODS[family]
    for run in runs:
        for row in run["conditions"]:
            methods = row["absolute_peak_rss_mib"]["methods"]
            if methods != [expected_method]:
                raise ValueError(
                    f"Expected {family} memory method {expected_method!r}; "
                    f"got {methods!r} for {run['name']}/{row['condition']}")
    label = "macOS (Darwin)" if family == "Darwin" else "Linux"
    description = ("Darwin resource.ru_maxrss via a low-memory supervisor "
                   "(native bytes, converted to MiB)" if family == "Darwin" else
                   "Linux /proc/self/status VmHWM (native KiB, converted to MiB)")
    return {"platform_family": family, "platform_label": label,
            "recorded_platform": first["platform"],
            "memory_method": expected_method, "memory_description": description,
            "confidence_interval_scope":
                f"Technical repeats within one {label} execution environment "
                f"({first['platform']}); not pooled with any earlier session"}


def read_run(directory):
    manifest = load_json(directory / "manifest.json")
    validation = load_json(directory / "validation.json")
    summaries = load_csv(directory / "summary.csv")
    timings = load_csv(directory / "rawtimings.csv")
    memory = load_csv(directory / "memory.csv")
    expected = manifest["conditions"]
    by_id = {row["condition"]: row for row in summaries}
    checks = {row["condition"]: row for row in validation["conditions"]}
    ids = [condition["id"] for condition in expected]
    if (len(ids) != 10 or len(set(ids)) != 10 or len(by_id) != len(summaries)
            or len(checks) != len(validation["conditions"])
            or set(by_id) != set(ids) or set(checks) != set(ids)):
        raise ValueError(f"Incomplete or duplicated conditions in {directory}")
    if manifest["stored_levels"] != [0] or manifest["components"] != 3:
        raise ValueError(f"Expected level-0, three-component experiment: {directory}")
    if not manifest["PCA"]["whole_input"] or manifest["PCA"]["solver"] != "full":
        raise ValueError(f"Expected materialized full-SVD PCA: {directory}")
    if any(not checks[ident]["all_checks_pass"] for ident in ids):
        raise ValueError(f"A numerical validation failed in {directory}")
    with np.load(directory / "reference_pca.npz", allow_pickle=False) as archive:
        images = np.array(archive["score_images"], copy=True)
        ratios = np.array(archive["explained_variance_ratio"], copy=True)
    expected_shape = (3, *manifest["shape_c_y_x"][1:])
    if images.shape != expected_shape or not np.isfinite(images).all():
        raise ValueError(f"Unexpected score images in {directory}")
    baseline_by_block = {
        int(row["block"]): number(row, "total_s")
        for row in timings if row["condition"] == "npy"
    }
    blocks = int(manifest["timing_blocks"])
    repeats = int(manifest["memory_repeats"])
    if blocks != 20 or repeats != 3:
        raise ValueError(f"Expected 20 timing blocks and three memory workers: {directory}")
    if (set(baseline_by_block) != set(range(1, blocks + 1))
            or len(timings) != len(ids) * blocks or len(memory) != len(ids) * repeats
            or {row["condition"] for row in timings} != set(ids)
            or {row["condition"] for row in memory} != set(ids)):
        raise ValueError(f"Incomplete or unexpected timing/memory conditions in {directory}")
    condition_results = []
    for condition in expected:
        ident = condition["id"]
        row = by_id[ident]
        raw = sorted((item for item in timings if item["condition"] == ident),
                     key=lambda item: int(item["block"]))
        mem = [item for item in memory if item["condition"] == ident]
        if (len(raw) != blocks or len(mem) != repeats
                or {int(item["repeat"]) for item in mem} != set(range(1, repeats + 1))):
            raise ValueError(f"Incomplete or duplicated timing/memory replicates for {ident}")
        if {int(item["block"]) for item in raw} != set(baseline_by_block):
            raise ValueError(f"Unpaired timing blocks for {ident}")
        result = {
            "condition": ident, "backend": condition["backend"],
            "label": condition_label(condition), "chunks_c_y_x": condition["chunks"],
            "timing_blocks": blocks, "memory_repeats": repeats,
            "timing_ms": {}, "stored_bytes": condition["stored_bytes"],
        }
        for metric in TIME_METRICS:
            values = np.array([number(item, metric) for item in raw])
            quantiles = np.quantile(values, [.25, .5, .75])
            recorded = [number(row, f"{metric}_{key}") for key in ("q1", "median", "q3")]
            if not np.allclose(quantiles, recorded, rtol=1e-10, atol=1e-12):
                raise ValueError(f"Summary/raw timing mismatch for {ident}: {metric}")
            result["timing_ms"][metric.removesuffix("_s")] = {
                "median": float(1000 * quantiles[1]),
                "q1": float(1000 * quantiles[0]), "q3": float(1000 * quantiles[2]),
            }
        paired = np.array([baseline_by_block[int(item["block"])] /
                           number(item, "total_s") for item in raw])
        paired_median = float(np.median(paired))
        if not np.isclose(paired_median,
                          number(row, "paired_npy_over_condition_total_median"),
                          rtol=1e-10, atol=1e-12):
            raise ValueError(f"Summary/raw paired-ratio mismatch for {ident}")
        result["paired_npy_over_condition_total"] = {
            "median": paired_median,
            "ci95_low": number(row, "paired_ratio_ci95_low"),
            "ci95_high": number(row, "paired_ratio_ci95_high"),
            "direction": "NumPy total time divided by condition total time; >1 favors condition",
            "interval": "2000 paired technical-block bootstrap resamples, pointwise 95%",
        }
        if repeats:
            peaks = np.array([number(item, "peak_lifetime_rss_bytes") / 2**20
                              for item in mem])
            recorded = [number(row, f"absolute_peak_rss_mib_{key}")
                        for key in ("min", "median", "max")]
            if not np.allclose([peaks.min(), np.median(peaks), peaks.max()], recorded,
                               rtol=1e-10, atol=1e-12):
                raise ValueError(f"Summary/raw memory mismatch for {ident}")
            result["absolute_peak_rss_mib"] = {
                "median": float(np.median(peaks)), "min": float(peaks.min()),
                "max": float(peaks.max()),
                "baseline_rss_median": float(np.median([
                    number(item, "baseline_rss_bytes") / 2**20 for item in mem])),
                "methods": sorted({item["peak_rss_method"] for item in mem}),
            }
        else:
            raise ValueError(f"Fresh-process memory results required for figure: {directory}")
        condition_results.append(result)
    baseline = next(row for row in condition_results if row["backend"] == "npy")
    zarr = [row for row in condition_results if row["backend"] == "zarr"]
    if len(zarr) != 9 or len({tuple(row["chunks_c_y_x"]) for row in zarr}) != 9:
        raise ValueError(f"Expected nine distinct level-0 chunk layouts: {directory}")
    max_errors = {metric: max(float(row[metric]) for row in checks.values())
                  for metric in ZERO_ERROR_METRICS}
    groups = [group for row in checks.values() for group in row["compared_eigenvalue_groups"]]
    max_errors.update({metric: max((float(group[metric]) for group in groups), default=0.0)
                       for metric in GROUP_ERROR_METRICS})
    result = {
        "name": manifest["name"], "shape_c_y_x": manifest["shape_c_y_x"],
        "source": manifest["source"], "source_file_sha256": manifest["source_file_sha256"],
        "input_description": "Canonical float64 NumPy array, not original TIFF read timing",
        "components": 3, "timing_blocks": blocks, "memory_repeats": repeats,
        "distinct_zarr_level0_layouts": len(zarr), "conditions_total": len(expected),
        "retained_variance_ratio": float(ratios[:3].sum()),
        "retained_variance_percent": float(100 * ratios[:3].sum()),
        "component_variance_ratios": ratios[:3].tolist(),
        "all_numerical_checks_pass": True,
        "all_source_arrays_exact_sha256_match": all(row["source_array_exact_sha256_match"]
                                                    for row in checks.values()),
        "validation_tolerance": validation["relative_and_absolute_tolerance"],
        "max_validation_errors": max_errors,
        "max_validation_error_any_zero_target_metric": max(max_errors.values()),
        "any_eigenvalue_group_crosses_retention_boundary": any(
            group["crosses_retention_boundary"] for group in groups),
        "relative_centered_reconstruction_error_range": [
            min(float(row["relative_centered_reconstruction_error"]) for row in checks.values()),
            max(float(row["relative_centered_reconstruction_error"]) for row in checks.values()),
        ],
        "baseline": baseline,
        "zarr_medians_ranges": {
            "timing_ms": {
                metric.removesuffix("_s"): span(
                    [row["timing_ms"][metric.removesuffix("_s")]["median"] for row in zarr],
                    [row["condition"] for row in zarr]) for metric in TIME_METRICS
            },
            "absolute_peak_rss_mib": span(
                [row["absolute_peak_rss_mib"]["median"] for row in zarr],
                [row["condition"] for row in zarr]),
            "paired_npy_over_condition_total": span(
                [row["paired_npy_over_condition_total"]["median"] for row in zarr],
                [row["condition"] for row in zarr]),
        },
        "conditions": condition_results,
        "environment": manifest["environment"],
        "benchmark_code_sha256": manifest["code_sha256"],
        "input_record_sha256": {name: file_hash(directory / name) for name in REQUIRED_FILES},
        "recorded_scope": manifest["scope"],
    }
    if not np.isclose(result["retained_variance_ratio"], manifest["retained_variance_ratio"],
                      rtol=1e-12, atol=1e-14):
        raise ValueError(f"Reference/manifest retained-variance mismatch: {directory}")
    return result, images


def figure_performance(runs, output, plt):
    figure, axes = plt.subplots(len(runs), 2, figsize=(15, 6.3 * len(runs)), squeeze=False)
    for index, run in enumerate(runs):
        conditions = run["conditions"]
        positions = np.arange(len(conditions))
        labels = [row["label"] for row in conditions]
        colors = ["#555555" if row["backend"] == "npy" else "#2878A4" for row in conditions]
        for column, kind in enumerate(("time", "memory")):
            axis = axes[index, column]
            if kind == "time":
                values = [row["timing_ms"]["total"]["median"] for row in conditions]
                lows = [row["timing_ms"]["total"]["q1"] for row in conditions]
                highs = [row["timing_ms"]["total"]["q3"] for row in conditions]
                axis.set_xlabel("Total PCA time (ms)")
                title = "total time"
            else:
                values = [row["absolute_peak_rss_mib"]["median"] for row in conditions]
                lows = [row["absolute_peak_rss_mib"]["min"] for row in conditions]
                highs = [row["absolute_peak_rss_mib"]["max"] for row in conditions]
                axis.set_xlabel("Absolute peak process memory (MiB)")
                title = "peak memory"
            errors = np.array([np.asarray(values) - lows, np.asarray(highs) - values])
            axis.barh(positions, values, color=colors, height=.68)
            axis.errorbar(values, positions, xerr=np.maximum(errors, 0), fmt="none",
                          ecolor="black", capsize=3, linewidth=1.1)
            axis.set_yticks(positions, labels, fontsize=19)
            axis.invert_yaxis()
            axis.set_xlim(0, max(highs) * 1.12)
            axis.grid(axis="x", color="#DDDDDD", linewidth=.7)
            axis.set_axisbelow(True)
            axis.spines[["top", "right"]].set_visible(False)
            axis.set_title(f"{run['shape_c_y_x'][0]} bands — {title}", pad=12)
    figure.suptitle("Indian Pine: matched full-SVD PCA", fontsize=24, y=.985)
    figure.text(.5, .012,
                "Bars: medians. Time whiskers: IQR of warmed timing blocks. "
                "Memory whiskers: range of fresh processes.\n"
                "Chunk labels are channels × height × width. "
                "Both band selections come from the same acquisition.",
                ha="center", va="bottom", fontsize=16)
    figure.tight_layout(rect=(0, .065, 1, .96), h_pad=2.2, w_pad=3.0)
    figure.savefig(output / "FigureS6_PCA_Performance.png", dpi=300, facecolor="white")
    figure.savefig(output / "FigureS6_PCA_Performance.pdf", dpi=300, facecolor="white")
    plt.close(figure)


def figure_scores(runs, images, output, plt):
    from matplotlib.ticker import ScalarFormatter
    figure, axes = plt.subplots(len(runs), 3, figsize=(15, 5.3 * len(runs)), squeeze=False)
    limits = {}
    for index, (run, maps) in enumerate(zip(runs, images)):
        limits[run["name"]] = []
        for component in range(3):
            axis = axes[index, component]
            low, high = np.percentile(maps[component], [2, 98])
            if not high > low:
                raise ValueError(f"Degenerate score-image display range for {run['name']}")
            image = axis.imshow(maps[component], cmap="RdBu_r", vmin=low, vmax=high,
                                interpolation="nearest")
            axis.set_xticks([])
            axis.set_yticks([])
            axis.set_title(f"PC {component + 1} "
                           f"({100 * run['component_variance_ratios'][component]:.2f}% variance)",
                           pad=10)
            if component == 0:
                axis.set_ylabel(f"{run['shape_c_y_x'][0]} bands", labelpad=12, fontsize=22)
            formatter = ScalarFormatter(useMathText=False, useOffset=False)
            formatter.set_scientific(False)
            figure.colorbar(image, ax=axis, fraction=.045, pad=.025, format=formatter)
            limits[run["name"]].append({"component": component + 1,
                                        "percentile_2": float(low), "percentile_98": float(high)})
    figure.suptitle("Indian Pine: reference principal-component score images", fontsize=22, y=.985)
    figure.text(.5, .012,
                "Each panel uses its own 2nd–98th percentile display limits. "
                "Colors do not share a quantitative scale.\n"
                "NumPy reference scores are shown; all OME-Zarr layouts passed "
                "the numerical agreement checks.", ha="center", va="bottom", fontsize=16)
    figure.tight_layout(rect=(0, .065, 1, .95), h_pad=2.2, w_pad=1.6)
    figure.savefig(output / "FigureS7_PCA_Scores.png", dpi=300, facecolor="white")
    figure.savefig(output / "FigureS7_PCA_Scores.pdf", dpi=300, facecolor="white")
    plt.close(figure)
    return limits


def interval_text(metric, decimals=2):
    return (f"{metric['median']:.{decimals}f} "
            f"[{metric['q1']:.{decimals}f}, {metric['q3']:.{decimals}f}]")


def findings_text(runs):
    scope = validate_reporting_scope(runs)
    label = scope["platform_label"]
    memory_description = scope["memory_description"]
    lines = [
        "# Standalone PCA findings", "",
        f"These are completed empirical measurements from a separate {label} session "
        f"({scope['recorded_platform']}). This report summarizes only that recorded "
        "execution environment. Measurements from different benchmark sessions must "
        "not be pooled or used to infer cross-session speed differences. "
        "The original six-task selector, "
        "its models, recommendations, calibration costs and deployment results remain unchanged.", "",
        "The input is one Purdue Indian Pine acquisition represented by canonical float64 "
        "NumPy arrays: its first 64 file bands and all 220 file bands. These are two band "
        "selections of the same scene, not independent datasets. NumPy read times concern "
        "those canonical .npy files, not opening or decoding the original TIFF. No spectral "
        "normalization, band removal, radiometric correction or spatial interpolation is "
        "part of this comparison.", "",
        "Each band selection compares one NumPy memory-map condition and nine distinct "
        "level-0 OME-Zarr chunk layouts. The three spectral chunk depths are 8, 32 and all "
        "input bands; spatial chunks are 32 × 64, 64 × 32 and 64 × 64. No image pyramid "
        "is used. These are nine layouts per band selection, not 27 pyramid configurations.", "",
        "All backends materialize the same owned, contiguous float64 pixels-by-bands "
        "matrix and run centered, unstandardized, unwhitened full-SVD PCA retaining three "
        "components. The measured PCA stage includes generating and copying three complete "
        "score images. This is a dense computation, not an out-of-core PCA method. "
        "Opening, read/decompression/materialization, PCA, and total time are recorded "
        "separately. Storage construction, source preprocessing, integrity checks and "
        "numerical validation are outside operation timing.", "",
    ]
    for run in runs:
        baseline, ranges = run["baseline"], run["zarr_medians_ranges"]
        total, read, compute = (ranges["timing_ms"][name] for name in ("total", "materialize", "pca"))
        peak = ranges["absolute_peak_rss_mib"]
        base_peak = baseline["absolute_peak_rss_mib"]
        ratio = ranges["paired_npy_over_condition_total"]
        lines += [
            f"## {run['shape_c_y_x'][0]} bands", "",
            f"Shape: {' × '.join(map(str, run['shape_c_y_x']))} (channels × height × width). "
            f"The first three components retained {run['retained_variance_percent']:.4f}% "
            f"of the variance in these stored digital values.", "",
            f"NumPy total time was {interval_text(baseline['timing_ms']['total'])} ms "
            f"(median [IQR]); OME-Zarr configuration medians ranged from {total['min']:.2f} "
            f"to {total['max']:.2f} ms. OME-Zarr read/materialization medians ranged from "
            f"{read['min']:.2f} to {read['max']:.2f} ms, and its PCA-stage medians from "
            f"{compute['min']:.2f} to {compute['max']:.2f} ms. "
            f"Median paired NumPy/condition total-time ratios ranged from {ratio['min']:.3f} "
            f"to {ratio['max']:.3f}; ratios above 1 favor the OME-Zarr condition.", "",
            f"NumPy absolute peak process memory was {base_peak['median']:.2f} MiB "
            f"(range {base_peak['min']:.2f}–{base_peak['max']:.2f}); OME-Zarr median peaks "
            f"ranged from {peak['min']:.2f} to {peak['max']:.2f} MiB. "
            "These are absolute process peaks including Python and numerical libraries, "
            "not baseline-subtracted allocations or enforced memory-cap tests.", "",
            f"All {run['conditions_total']} conditions passed exact input-array SHA-256 "
            f"agreement and the specified numerical checks. The largest zero-target "
            f"validation metric was {run['max_validation_error_any_zero_target_metric']:.3g} "
            f"against a {run['validation_tolerance']:.0e} threshold. "
            "The reference uses the same full-SVD PCA method on canonical NumPy values. "
            "This demonstrates agreement across the tested storage paths; it is not "
            "an independently implemented PCA algorithm or classification validation.", "",
            "| Condition (channels × height × width) | Open (ms) | "
            "Read/materialize (ms) | PCA (ms) | Total (ms) | "
            "Absolute peak MiB, median [range] | NumPy/condition total ratio [95% CI] |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for row in run["conditions"]:
            timing, memory = row["timing_ms"], row["absolute_peak_rss_mib"]
            paired = row["paired_npy_over_condition_total"]
            lines.append(
                f"| {row['label']} | {interval_text(timing['open'])} | "
                f"{interval_text(timing['materialize'])} | {interval_text(timing['pca'])} | "
                f"{interval_text(timing['total'])} | {memory['median']:.2f} "
                f"[{memory['min']:.2f}, {memory['max']:.2f}] | "
                f"{paired['median']:.3f} [{paired['ci95_low']:.3f}, {paired['ci95_high']:.3f}] |"
            )
        lines += ["", "Time entries are medians [first, third quartile], not confidence intervals.", ""]
    lines += [
        "## Interpretation and reporting limits", "",
        "Each condition has 20 randomized timing blocks, with one complete immediate "
        "untimed warm-up before every timed run. Paired ratios use the NumPy observation "
        "from the same block; intervals are pointwise 95% intervals from 2000 paired "
        "technical-block bootstrap resamples. They describe repeat variability in this "
        "execution environment, not independent scenes or general hardware performance.", "",
        "Memory uses three fresh workers per condition, warmed by the parent but with "
        "no in-worker warm-up or reference calculation. The reported absolute peaks "
        f"come from {memory_description}. Mapped file pages can contribute to "
        "process RSS; filesystem cache outside the process is not a process allocation. "
        "The memory ranges are observed ranges, not confidence intervals.", "",
        "Equivalent input values and the same algorithm preserve the tested PCA results. "
        "Layout affects opening and materialization; these measurements do not establish "
        "that OME-Zarr should outperform an uncompressed canonical array. Component signs "
        "were aligned for validation, and near-degenerate eigenvalue groups were checked "
        "as subspaces. No claim is made about PCA-aware selection, independent-scene "
        "transfer, material classification, out-of-core computation, cloud access, "
        "cold-device reads or behavior under an enforced binding memory limit.", "",
        "## Supplementary figure captions", "",
        "**Figure S6.** Standalone PCA performance on the first 64 and all 220 Indian Pine "
        "file bands. Each row compares one canonical NumPy .npy array with nine level-0 "
        "OME-Zarr chunk layouts. Left: median total time, with IQR whiskers from 20 "
        "randomized warmed timing blocks. Right: median absolute peak process memory, "
        f"with minimum–maximum whiskers from three fresh workers using {memory_description}. "
        "Every condition uses identical float64 materialization and three-component "
        f"full-SVD PCA. Construction and validation are excluded. These separate {label} "
        "measurements do not alter or directly compare with the earlier selector timings.", "",
        "**Figure S7.** The first three principal-component score images from canonical "
        "NumPy reference arrays containing the first 64 bands (top) or all 220 bands "
        "(bottom) of the same Indian Pine acquisition. Titles give variance explained "
        "by each component. Each panel uses its own 2nd–98th percentile display limits, "
        "so colors are not quantitatively comparable between panels. All nine OME-Zarr "
        "layouts per band selection passed the numerical agreement checks. Component "
        "signs are conventional; the figure is not a material-classification result.", "",
        "## Execution environments", "",
    ]
    for run in runs:
        environment = run["environment"]
        versions = ", ".join(f"{name} {version}" for name, version in environment["packages"].items())
        lines += [f"- {run['name']}: {environment['platform']}; "
                  f"Python {environment['python'].split()[0]}; {versions}."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path,
                        default=Path(__file__).resolve().parents[1] / "results")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--independent-validation", type=Path)
    parser.add_argument("--inputs", nargs="+", default=["IndianPine64", "IndianPine220"])
    arguments = parser.parse_args()
    results_root = arguments.results_root.resolve()
    missing = [str(results_root / name / filename) for name in arguments.inputs
               for filename in REQUIRED_FILES if not (results_root / name / filename).is_file()]
    if missing:
        parser.error("Benchmarks are incomplete; no findings or figures were produced. Missing: "
                     + ", ".join(missing))
    if len(arguments.inputs) != 2:
        parser.error("The two-row supplementary figures require exactly two input runs")
    runs, images = [], []
    for name in arguments.inputs:
        run, image = read_run(results_root / name)
        runs.append(run)
        images.append(image)
    try:
        reporting_scope = validate_reporting_scope(runs)
    except ValueError as error:
        parser.error(str(error))
    output = arguments.output.resolve()
    if output == results_root or output in [results_root / name for name in arguments.inputs]:
        parser.error("Choose a separate output directory to preserve raw benchmark records")
    output.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 19, "axes.titlesize": 20, "axes.labelsize": 19,
                         "xtick.labelsize": 18, "ytick.labelsize": 18,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300})
    figure_performance(runs, output, plt)
    display_limits = figure_scores(runs, images, output, plt)
    findings = findings_text(runs)
    independent = None
    if arguments.independent_validation:
        independent = json.loads(arguments.independent_validation.read_text())
        if not all(item["all_checks_pass"] for item in independent["inputs"].values()):
            parser.error("Independent covariance-based validation failed")
        largest = max(item[key] for item in independent["inputs"].values()
                      for key in item if key.endswith("relative_error"))
        findings += ("\n## Additional independent reference check\n\n"
                     "A separately implemented covariance eigendecomposition checked the leading "
                     "variances, component directions, and score images of each canonical NumPy "
                     f"reference. All checks passed; the largest relative discrepancy was {largest:.3g}. "
                     "The third and fourth components were well separated in both selections. "
                     "The code and complete metrics are provided in validate_reference.py and "
                     "independent_reference_validation.json. This mathematical cross-check is "
                     "separate from the storage-path agreement checks.\n")
    (output / "PCA_Findings.md").write_text(findings)
    statistics = {
        "experiment": "Separate empirical materialized full-SVD PCA component experiment",
        "results_root": str(results_root), "source_acquisitions": 1,
        "band_selections": 2, "original_frozen_selector_tasks": 6,
        "frozen_selector_changed": False,
        "ratio_direction": "NumPy total divided by condition total; >1 favors condition",
        "time_units": "ms", "memory_units": "MiB (2^20 bytes)",
        "range_definition": "Ranges across condition medians unless explicitly min/max repeats",
        "confidence_interval_scope": reporting_scope["confidence_interval_scope"],
        "reporting_scope": reporting_scope,
        "independent_reference_validation": independent,
        "score_display_percentile_limits": display_limits,
        "runs": {run["name"]: run for run in runs},
        "outputs": ["PCA_Findings.md", "stats.json", "FigureS6_PCA_Performance.png",
                    "FigureS6_PCA_Performance.pdf", "FigureS7_PCA_Scores.png",
                    "FigureS7_PCA_Scores.pdf"],
    }
    (output / "stats.json").write_text(json.dumps(statistics, indent=2, allow_nan=False) + "\n")
    print(f"Saved completed PCA summary and supplementary figures to {output}")


if __name__ == "__main__":
    main()
