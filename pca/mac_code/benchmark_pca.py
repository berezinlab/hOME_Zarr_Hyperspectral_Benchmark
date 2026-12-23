#!/usr/bin/env python3
"""Matched materialized PCA benchmark; never changes the frozen selector.

Input is a canonical finite float64 C,Y,X .npy array. All measured backends
produce an owned C-contiguous pixels-by-channels matrix and run identical
centered full-SVD PCA. A separate process measures lifetime peak RSS without
an in-process warmup or reference calculation. See manifest.json for scope.
"""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import csv
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import random
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np
import psutil
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_info, threadpool_limits
import zarr
from zarr.codecs import BloscCodec
import numcodecs

zarr.config.set({"async.concurrency": 4, "threading.max_workers": 4})
numcodecs.blosc.set_nthreads(1)
_THREAD_LIMIT = threadpool_limits(limits=1)


def dump(path: Path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha_file(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha_array(a):
    h = hashlib.sha256()
    for channel in a:
        h.update(np.ascontiguousarray(channel).tobytes())
    return h.hexdigest()


def sha_tree(path: Path):
    h = hashlib.sha256()
    size, files = 0, 0
    for file in sorted(p for p in path.rglob("*") if p.is_file()):
        relative = file.relative_to(path).as_posix().encode()
        digest = bytes.fromhex(sha_file(file))
        h.update(len(relative).to_bytes(8, "little") + relative + digest)
        size += file.stat().st_size
        files += 1
    return {"sha256_path_plus_file_digests": h.hexdigest(),
            "stored_bytes": size, "file_count": files}


def write_csv(path: Path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def open_reader(condition):
    if condition["backend"] == "npy":
        return np.load(condition["path"], mmap_mode="r", allow_pickle=False)
    return zarr.open_group(condition["path"], mode="r")["0"]


def materialize(reader, backend):
    """Force data reads and channel-to-feature layout copying into this stage."""
    channels, height, width = reader.shape
    matrix = np.empty((height * width, channels), dtype=np.float64, order="C")
    raw = reader if backend == "npy" else reader[:]
    matrix.reshape(height, width, channels)[...] = np.moveaxis(raw, 0, -1)
    del raw
    if backend == "npy":
        # Exclude retained mmap pages from the subsequent PCA workspace.
        reader._mmap.close()
    assert matrix.flags.owndata and matrix.flags.c_contiguous
    return matrix, (channels, height, width)


def measure(condition, components=3):
    t0 = perf_counter()
    reader = open_reader(condition)
    t1 = perf_counter()
    matrix, shape = materialize(reader, condition["backend"])
    del reader
    t2 = perf_counter()
    estimator = PCA(n_components=components, svd_solver="full", whiten=False,
                    copy=True)
    scores = estimator.fit_transform(matrix)
    height, width = shape[1:]
    score_images = np.array(scores.T.reshape(components, height, width),
                            dtype=np.float64, order="C", copy=True)
    t3 = perf_counter()
    timings = {"open_s": t1 - t0, "materialize_s": t2 - t1,
               "pca_s": t3 - t2, "total_s": t3 - t0}
    return timings, estimator, score_images


def discard_run(condition, components):
    result = measure(condition, components)
    del result
    gc.collect()


def reference_for(condition, components):
    reader = open_reader(condition)
    matrix, shape = materialize(reader, condition["backend"])
    # Full basis permits meaningful comparisons when a tie crosses K.
    model = PCA(n_components=None, svd_solver="full", whiten=False, copy=True)
    scores = model.fit_transform(matrix)
    centered = matrix - model.mean_
    covariance = centered.T @ centered / (matrix.shape[0] - 1)
    ref = {"mean": model.mean_, "variance": model.explained_variance_,
           "ratio": model.explained_variance_ratio_,
           "components": model.components_, "scores": scores,
           "covariance": covariance, "shape": shape,
           "source_array_sha256": sha_array(np.load(condition["path"], mmap_mode="r"))}
    ref["retained_variance_ratio"] = float(model.explained_variance_ratio_[:components].sum())
    return ref


def relative_error(actual, expected):
    return float(np.linalg.norm(actual - expected) /
                 max(float(np.linalg.norm(expected)), np.finfo(np.float64).tiny))


def eigen_groups(values, tolerance=1e-8):
    threshold = tolerance * max(float(values[0]), np.finfo(float).tiny)
    start = 0
    for end in range(1, len(values)):
        if abs(float(values[end - 1] - values[end])) > threshold:
            yield start, end
            start = end
    yield start, len(values)


def validate(condition, reference, components):
    reader = open_reader(condition)
    # Equality checks are intentionally outside all measured intervals.
    array = np.asarray(reader[:])
    source_hash = sha_array(array)
    if condition["backend"] == "npy":
        reader._mmap.close()
    del reader, array
    reader = open_reader(condition)
    matrix, _ = materialize(reader, condition["backend"])
    model = PCA(n_components=None, svd_solver="full", whiten=False, copy=True)
    scores = model.fit_transform(matrix)
    centered = matrix - model.mean_
    covariance = centered.T @ centered / (len(matrix) - 1)
    orth = float(np.linalg.norm(model.components_ @ model.components_.T -
                               np.eye(len(model.components_))))
    vectors = model.components_.T
    residual = float(np.linalg.norm(covariance @ vectors -
                                   vectors * model.explained_variance_) /
                     max(float(np.linalg.norm(covariance)), np.finfo(float).tiny))
    groups = []
    for start, end in eigen_groups(reference["variance"]):
        if start >= components:
            break
        candidate = vectors[:, start:end]
        target = reference["components"][start:end].T
        u, _, vt = np.linalg.svd(candidate.T @ target, full_matrices=False)
        rotation = u @ vt
        aligned = candidate @ rotation
        aligned_scores = scores[:, start:end] @ rotation
        groups.append({"first_component_1based": start + 1,
                       "last_component_1based": end,
                       "crosses_retention_boundary": end > components,
                       "aligned_component_relative_error": relative_error(aligned, target),
                       "subspace_projector_frobenius_error": float(np.linalg.norm(
                           candidate @ candidate.T - target @ target.T)),
                       "aligned_score_relative_error": relative_error(
                           aligned_scores, reference["scores"][:, start:end])})
    top = model.components_[:components]
    reconstruction = scores[:, :components] @ top
    error = float(np.linalg.norm(centered - reconstruction) / np.linalg.norm(centered))
    # Also check the exact K-component measurement path and image reshaping.
    _, measured_model, measured_images = measure(condition, components)
    measured_scores = measured_images.reshape(components, -1).T
    measured_vectors = measured_model.components_.T
    measured_target = reference["components"][:components].T
    u, _, vt = np.linalg.svd(measured_vectors.T @ measured_target, full_matrices=False)
    measured_rotation = u @ vt
    measured_component_error = relative_error(measured_vectors @ measured_rotation,
                                               measured_target)
    measured_score_error = relative_error(measured_scores @ measured_rotation,
                                          reference["scores"][:, :components])
    result = {"condition": condition["id"],
              "source_array_exact_sha256_match": source_hash == reference["source_array_sha256"],
              "mean_relative_error": relative_error(model.mean_, reference["mean"]),
              "variance_relative_error": relative_error(model.explained_variance_, reference["variance"]),
              "variance_ratio_relative_error": relative_error(model.explained_variance_ratio_, reference["ratio"]),
              "covariance_relative_error": relative_error(covariance, reference["covariance"]),
              "orthogonality_frobenius_error": orth,
              "normalized_eigen_equation_residual": residual,
              "retained_variance_ratio": float(model.explained_variance_ratio_[:components].sum()),
              "relative_centered_reconstruction_error": error,
              "measured_path_component_relative_error": measured_component_error,
              "measured_path_score_relative_error": measured_score_error,
              "compared_eigenvalue_groups": groups}
    metrics = [result[k] for k in ("mean_relative_error", "variance_relative_error",
               "variance_ratio_relative_error", "covariance_relative_error",
               "orthogonality_frobenius_error", "normalized_eigen_equation_residual",
               "measured_path_component_relative_error", "measured_path_score_relative_error")]
    for group in groups:
        metrics += [group["aligned_component_relative_error"],
                    group["subspace_projector_frobenius_error"],
                    group["aligned_score_relative_error"]]
    result["all_checks_pass"] = bool(result["source_array_exact_sha256_match"] and
                                     all(v <= 1e-7 for v in metrics))
    if not result["all_checks_pass"]:
        raise RuntimeError("PCA validation failed: " + json.dumps(result))
    return result


def build_conditions(source: Path, destination: Path, shape, depths):
    conditions = [{"id": "npy", "backend": "npy", "path": str(source),
                   "chunks": None, "build_s": None,
                   "stored_bytes": source.stat().st_size,
                   "source_file_sha256": sha_file(source)}]
    cube = np.load(source, mmap_mode="r", allow_pickle=False)
    for cc in depths:
        for cy, cx in ((32, 64), (64, 32), (64, 64)):
            chunks = tuple(min(c, n) for c, n in zip((cc, cy, cx), shape))
            ident = f"zarr_c{cc}_y{cy}_x{cx}"
            path = destination / (ident + ".ome.zarr")
            if path.exists():
                raise FileExistsError(f"Refusing to overwrite {path}")
            t0 = perf_counter()
            group = zarr.open_group(str(path), mode="w", zarr_format=3)
            array = group.create_array("0", shape=shape, chunks=chunks,
                                       dtype=np.dtype("<f8"),
                                       dimension_names=("c", "y", "x"),
                                       compressors=[BloscCodec(cname="zstd", clevel=5,
                                                   shuffle="shuffle")])
            array[:] = cube
            group.attrs["ome"] = {"version": "0.5", "multiscales": [{
                "name": ident,
                "axes": [{"name": "c", "type": "channel"},
                         {"name": "y", "type": "space"},
                         {"name": "x", "type": "space"}],
                "datasets": [{"path": "0", "coordinateTransformations": [
                    {"type": "scale", "scale": [1.0, 1.0, 1.0]}]}]}]}
            elapsed = perf_counter() - t0
            if tuple(array.metadata.dimension_names) != ("c", "y", "x"):
                raise RuntimeError(f"Invalid NGFF axis names in {ident}")
            if not np.array_equal(array[:], cube):
                raise RuntimeError(f"Array mismatch after writing {ident}")
            conditions.append({"id": ident, "backend": "zarr", "path": str(path),
                               "chunks": list(chunks), "build_s": elapsed,
                               **sha_tree(path)})
    cube._mmap.close()
    return conditions


def memory_worker(condition, components):
    def own_peak():
        if sys.platform.startswith("linux"):
            status = Path("/proc/self/status").read_text()
            # ru_maxrss can inherit the pre-exec parent's high-water mark.
            # VmHWM belongs to this executable's current address space.
            line = next(s for s in status.splitlines() if s.startswith("VmHWM:"))
            return int(line.split()[1]) * 1024, "Linux /proc/self/status VmHWM"
        factor = 1 if sys.platform == "darwin" else 1024
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * factor, "resource.ru_maxrss via low-memory supervisor"
    gc.collect()
    baseline = psutil.Process().memory_info().rss
    baseline_peak, method = own_peak()
    factor = 1 if sys.platform == "darwin" else 1024
    timings, model, images = measure(condition, components)
    peak, _ = own_peak()
    return {"condition": condition["id"], "baseline_rss_bytes": baseline,
            "baseline_lifetime_peak_rss_bytes": baseline_peak,
            "peak_lifetime_rss_bytes": peak,
            "peak_rss_method": method,
            "resource_ru_maxrss_diagnostic_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * factor,
            "final_rss_bytes": psutil.Process().memory_info().rss,
            "retained_variance_ratio": float(model.explained_variance_ratio_.sum()),
            **timings}


def quantiles(values):
    q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
    return float(median), float(q1), float(q3)


def summarize(timings, memory, conditions, seed):
    rng = np.random.default_rng(seed)
    baseline = {row["block"]: row["total_s"] for row in timings if row["condition"] == "npy"}
    blocks = sorted(baseline)
    bootstrap = rng.integers(0, len(blocks), size=(2000, len(blocks)))
    result = []
    for condition in conditions:
        rows = sorted((r for r in timings if r["condition"] == condition["id"]),
                      key=lambda row: row["block"])
        row = {"condition": condition["id"], "backend": condition["backend"],
               "chunks_c_y_x": "" if condition["chunks"] is None else "x".join(map(str, condition["chunks"])),
               "timing_blocks": len(rows)}
        for metric in ("open_s", "materialize_s", "pca_s", "total_s"):
            med, q1, q3 = quantiles([r[metric] for r in rows])
            row[metric + "_median"] = med
            row[metric + "_q1"] = q1
            row[metric + "_q3"] = q3
        ratios = np.array([baseline[r["block"]] / r["total_s"] for r in rows])
        interval = np.quantile(np.median(ratios[bootstrap], axis=1), [.025, .975])
        row.update({"paired_npy_over_condition_total_median": float(np.median(ratios)),
                    "paired_ratio_ci95_low": float(interval[0]),
                    "paired_ratio_ci95_high": float(interval[1]),
                    "memory_repeats": 0,
                    "absolute_peak_rss_mib_median": "",
                    "absolute_peak_rss_mib_min": "",
                    "absolute_peak_rss_mib_max": "",
                    "baseline_rss_mib_median": ""})
        mem = [r for r in memory if r["condition"] == condition["id"]]
        if mem:
            peaks = [r["peak_lifetime_rss_bytes"] / 2**20 for r in mem]
            row.update({"memory_repeats": len(mem),
                        "absolute_peak_rss_mib_median": float(np.median(peaks)),
                        "absolute_peak_rss_mib_min": min(peaks),
                        "absolute_peak_rss_mib_max": max(peaks),
                        "baseline_rss_mib_median": float(np.median([r["baseline_rss_bytes"] / 2**20 for r in mem]))})
        result.append(row)
    return result


def environment():
    versions = {}
    for name in ("numpy", "scipy", "scikit-learn", "zarr", "numcodecs", "psutil", "threadpoolctl"):
        versions[name] = importlib.metadata.version(name)
    process = psutil.Process()
    result = {"python": sys.version, "executable": sys.executable,
              "platform": platform.platform(), "machine": platform.machine(),
              "processor": platform.processor(), "logical_cpus": os.cpu_count(),
              "packages": versions, "threadpools": threadpool_info(),
              "thread_environment": {k: v for k, v in os.environ.items() if k.endswith("NUM_THREADS") or k == "VECLIB_MAXIMUM_THREADS"},
              "zarr_config": {"async.concurrency": 4, "threading.max_workers": 4},
              "total_system_memory_bytes": psutil.virtual_memory().total}
    if hasattr(process, "cpu_affinity"):
        result["cpu_affinity"] = process.cpu_affinity()
    for name in ("memory.max", "cpu.max"):
        path = Path("/sys/fs/cgroup") / name
        if path.exists():
            result["cgroup_" + name] = path.read_text().strip()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-npy", type=Path)
    parser.add_argument("--name", default="Hyperspectral input")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--components", type=int, default=3)
    parser.add_argument("--blocks", type=int, default=20)
    parser.add_argument("--memory-repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--spectral-depths", default="8,32,full")
    parser.add_argument("--memory-worker", help=argparse.SUPPRESS)
    parser.add_argument("--memory-supervisor", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.memory_supervisor:
        # This process is started before the parent loads reference arrays.
        # It never opens data and does not inherit the later large-array peak.
        for line in sys.stdin:
            request = json.loads(line)
            command = [sys.executable, str(Path(__file__).resolve()),
                       "--memory-worker", json.dumps(request["condition"]),
                       "--components", str(request["components"])]
            worker = subprocess.run(command, check=True, capture_output=True, text=True)
            print(worker.stdout.strip(), flush=True)
        return
    if args.memory_worker:
        print(json.dumps(memory_worker(json.loads(args.memory_worker), args.components), allow_nan=False))
        return
    if args.input_npy is None or args.output is None:
        parser.error("--input-npy and --output are required")
    if args.blocks < 2 or args.memory_repeats < 0:
        parser.error("At least two timing blocks and nonnegative memory repeats are required")
    source = args.input_npy.resolve(strict=True)
    destination = args.output.resolve()
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite output directory {destination}")
    supervisor = None
    if args.memory_repeats:
        supervisor = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                         "--memory-supervisor"], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True)
    cube = np.load(source, mmap_mode="r", allow_pickle=False)
    if cube.ndim != 3 or cube.dtype != np.float64:
        raise ValueError("Input must be a float64 C,Y,X array; perform source preprocessing explicitly")
    if min(cube.shape) < 1 or args.components > min(cube.shape[0], cube.shape[1] * cube.shape[2]):
        raise ValueError("Invalid shape or requested component count")
    if args.components < 1 or cube.shape[1] * cube.shape[2] < 2:
        raise ValueError("PCA needs positive components and at least two pixels")
    if not all(np.isfinite(channel).all() for channel in cube):
        raise ValueError("Nonfinite input is unsupported: define an explicit scientific pixel policy first")
    shape = tuple(int(v) for v in cube.shape)
    variance = sum(float(np.var(channel)) for channel in cube)
    if variance <= 0:
        raise ValueError("All channels are spatially constant; PCA variance ratios are undefined")
    cube._mmap.close()
    depths = [shape[0] if value.strip() == "full" else int(value) for value in args.spectral_depths.split(",")]
    depths = list(dict.fromkeys(min(d, shape[0]) for d in depths))
    if any(d < 1 for d in depths):
        raise ValueError("Spectral chunk depths must be positive")
    destination.mkdir(parents=True)
    stores = destination / "stores"
    stores.mkdir()
    started = datetime.now(timezone.utc).isoformat()
    conditions = build_conditions(source, stores, shape, depths)
    reference = reference_for(conditions[0], args.components)
    validations = [validate(c, reference, args.components) for c in conditions]
    dump(destination / "validation.json", {"relative_and_absolute_tolerance": 1e-7,
         "eigenvalue_group_relative_gap_tolerance": 1e-8,
         "comparisons_use_full_groups_if_tie_crosses_retained_boundary": True,
         "conditions": validations})
    np.savez_compressed(destination / "reference_pca.npz", mean=reference["mean"],
                        explained_variance=reference["variance"],
                        explained_variance_ratio=reference["ratio"],
                        components=reference["components"][:args.components],
                        score_images=reference["scores"][:, :args.components].T.reshape(args.components, shape[1], shape[2]))
    retained_variance = reference["retained_variance_ratio"]
    del reference
    gc.collect()
    rng = random.Random(args.seed)
    timings = []
    for block in range(args.blocks):
        order = list(range(len(conditions)))
        rng.shuffle(order)
        for position, index in enumerate(order):
            condition = conditions[index]
            discard_run(condition, args.components)
            measured, model, images = measure(condition, args.components)
            timings.append({"block": block + 1, "position": position + 1,
                            "condition": condition["id"], **measured})
            del model, images
            gc.collect()
        write_csv(destination / "rawtimings.csv", timings)
        print(f"{args.name}: timing block {block + 1}/{args.blocks}", flush=True)
    memory = []
    for repeat in range(args.memory_repeats):
        order = list(range(len(conditions)))
        rng.shuffle(order)
        for index in order:
            condition = conditions[index]
            discard_run(condition, args.components)  # Parent warms; child has no warmup.
            supervisor.stdin.write(json.dumps({"condition": condition,
                                               "components": args.components}) + "\n")
            supervisor.stdin.flush()
            measured = json.loads(supervisor.stdout.readline())
            memory.append({"repeat": repeat + 1, **measured})
            write_csv(destination / "memory.csv", memory)
        print(f"{args.name}: fresh-process memory repeat {repeat + 1}/{args.memory_repeats}", flush=True)
    if supervisor is not None:
        supervisor.stdin.close()
        if supervisor.wait() != 0:
            raise RuntimeError("Memory supervisor failed")
    write_csv(destination / "summary.csv", summarize(timings, memory, conditions, args.seed))
    manifest = {"experiment": "Separate materialized full-SVD PCA component experiment",
                "name": args.name, "started_utc": started,
                "finished_utc": datetime.now(timezone.utc).isoformat(),
                "source": str(source), "source_file_sha256": sha_file(source),
                "shape_c_y_x": shape, "dtype": "float64", "components": args.components,
                "spectral_depths": depths, "stored_levels": [0],
                "PCA": {"solver": "full", "copy": True, "center": True,
                        "standardize": False, "whiten": False,
                        "whole_input": True, "randomized_solver": False},
                "timing_blocks": args.blocks, "memory_repeats": args.memory_repeats,
                "seed": args.seed, "retained_variance_ratio": retained_variance,
                "code_sha256": sha_file(Path(__file__)),
                "conditions": conditions, "environment": environment(),
                "scope": ["PCA is a separate experiment; frozen six-task selector results are unchanged.",
                          "Level 0 only; lower-resolution pyramid levels are not used or compared.",
                          "Numerical output includes full-resolution retained-component score images.",
                          "Read stage includes access, decompression, float64 materialization and copying.",
                          "No physical cold-device, display rendering or cloud-access claim.",
                          "Timing has one complete immediate untimed warmup before each timed PCA run.",
                          "Memory uses fresh processes, no in-worker warmup or reference; absolute lifetime RSS includes imports and numerical libraries.",
                          "Materialized PCA requires dense input and solver workspace; no out-of-core claim.",
                          "Storage construction, integrity checks and numerical validation are outside operation timing.",
                          "Intervals describe technical repeat variability on this execution environment, not independent scenes."]}
    dump(destination / "manifest.json", manifest)
    print(f"Completed {args.name}: {destination}", flush=True)


if __name__ == "__main__":
    main()
