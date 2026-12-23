"""Image readers, study-model ranking, and staged OME-Zarr conversion."""

from contextlib import contextmanager
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import ctypes
import errno
import json
import math
import os
import shutil
import sys
import tempfile
import threading
import time

import h5py
import numcodecs
import numpy as np
import psutil
from scipy.io import loadmat, whosmat
import tifffile
import zarr
from zarr.codecs import BloscCodec, BytesCodec

PAPER = Path(__file__).resolve().parent / "paper"
if not PAPER.is_dir():
    PAPER = Path(__file__).resolve().parents[1] / "current_study"
sys.path.insert(0, str(PAPER))
from analyze_selector import estimate
from selector_experiment import CONFIGS, OPS, PROFILES, TRAIN, geometry


@dataclass(frozen=True)
class InputSpec:
    path: str
    axes: str = "auto"
    dataset: str = ""
    metadata_path: str = ""


class Cancelled(Exception):
    """User cancelled the current operation."""


def _ignore_progress(percent, message):
    pass


def _keep_running():
    return False


def _check_canceled(canceled):
    if canceled():
        raise Cancelled("Operation cancelled.")


def _select_dataset(datasets, requested):
    names = sorted(datasets)
    if not names:
        raise ValueError("This file has no three-dimensional numeric arrays.")
    if requested:
        if requested not in datasets:
            raise ValueError(f"Select an available array variable: {', '.join(names)}")
        return requested
    return "Image" if "Image" in datasets else names[0]


def _axes(value, default):
    letters = value.strip().upper().replace(",", "").replace(" ", "")
    if not letters or letters == "AUTO":
        return default
    if len(letters) == 3 and set(letters) == set("CYX"):
        return letters
    raise ValueError("Axis order must contain C, Y, and X exactly once.")


def _tiff_axes(series):
    names = series.axes
    if len(names) == 3 and set(names).issuperset("YX"):
        return "".join(name if name in "YX" else "C" for name in names)
    return "CYX"


def _spectral_metadata(spec, channels, embedded):
    source = embedded
    if spec.metadata_path:
        source = json.loads(Path(spec.metadata_path).expanduser().read_text(encoding="utf-8"))
        if not isinstance(source, dict):
            raise ValueError("Spectral metadata JSON must contain an object.")
        if "spectral" in source and isinstance(source["spectral"], dict):
            source = source["spectral"]
    result = {}
    for key, aliases in {
        "wavelengths": ("wavelengths", "wavelength", "centers", "centres"),
        "wavelength_units": ("wavelength_units", "wavelength_unit", "wavelength units", "units", "unit"),
        "band_names": ("band_names", "band names", "band name"),
        "fwhm": ("fwhm",),
    }.items():
        val = next((source[a] for a in aliases if a in source), None)
        if val is None:
            continue
        if key == "wavelength_units":
            if not isinstance(val, str):
                raise ValueError("Wavelength units must be a text value.")
            result[key] = val
            continue
        if not isinstance(val, list) or len(val) != channels:
            raise ValueError(f"Spectral metadata {key!r} needs one entry per channel ({channels}).")
        if key == "band_names":
            if not all(isinstance(x, str) for x in val):
                raise ValueError("Band names must be text values.")
            result[key] = val
        else:
            vals = [float(x) for x in val]
            if not all(math.isfinite(x) for x in vals):
                raise ValueError(f"Spectral metadata {key!r} contains a non-finite value.")
            result[key] = vals
    if spec.metadata_path and not result:
        raise ValueError("Spectral metadata JSON has no recognized wavelength, band-name, or FWHM fields.")
    return result


class _Image:
    def __init__(self, raw, stored_axes, dataset, datasets, reader, notes, metadata):
        self.raw = raw
        self.axes = stored_axes
        self.dimension_indices = tuple(stored_axes.index(axis) for axis in "CYX")
        self.shape = tuple(int(raw.shape[index]) for index in self.dimension_indices)
        self.dtype = np.dtype(raw.dtype)
        if self.dtype.kind not in "buif" or min(self.shape) < 1:
            raise ValueError("The image must be a nonempty cube of real numeric or boolean samples.")
        if self.dtype.itemsize > 8:
            raise ValueError("Sample types wider than 64 bits are unsupported.")
        self.logical_bytes = math.prod(self.shape) * self.dtype.itemsize
        self.dataset = dataset
        self.datasets = datasets
        self.reader = reader
        self.notes = notes
        self.metadata = metadata
        self.study_scope = self.dtype.kind == "f" and self.dtype.itemsize == 8 and self.shape in _study_shapes()

    def read(self, key):
        stored_key = tuple(key["CYX".index(axis)] for axis in self.axes)
        return np.asarray(self.raw[stored_key]).transpose(self.dimension_indices)


class _ArrayInfo:
    def __init__(self, shape, dtype):
        self.shape = shape
        self.dtype = dtype


def _study_shapes():
    table = json.loads((PAPER / "subset_manifest.json").read_text(encoding="utf-8"))
    return {tuple(row["shape"]) for row in table}


def _image(spec, raw, default, dataset, datasets, reader, notes, embedded=None, reverse=False):
    if len(raw.shape) != 3:
        raise ValueError(f"Select a three-dimensional image cube. Found shape {tuple(raw.shape)}.")
    input_axes = _axes(spec.axes, default)
    stored_axes = input_axes[::-1] if reverse else input_axes
    info = _Image(raw, stored_axes, dataset, datasets, reader, notes, {})
    info.metadata = _spectral_metadata(spec, info.shape[0], embedded or {})
    info.input_axes = input_axes
    return info


_MAT_DTYPES = {
    "logical": "bool", "single": "float32", "double": "float64",
    **{f"{prefix}{size}": f"{prefix}{size}" for prefix in ("int", "uint") for size in (8, 16, 32, 64)},
}

_ENVI_BINARY_SUFFIXES = {".raw", ".img", ".dat", ".bil", ".bip", ".bsq"}


def _envi_header(path):
    names = {path.with_suffix(".hdr").name.casefold(), (path.name + ".hdr").casefold()}
    matches = [item for item in path.parent.iterdir() if item.is_file() and item.name.casefold() in names]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError("Several ENVI headers match this binary. Select the header directly.")
    raise ValueError("The ENVI binary needs a matching .hdr file in the same directory.")


@contextmanager
def _open_image(spec, inspect_only=False):
    path = Path(spec.path).expanduser()
    suffix = path.suffix.lower()
    if not path.is_file():
        raise ValueError("Select an existing image file.")
    if suffix == ".npy":
        raw = np.load(path, mmap_mode="r", allow_pickle=False)
        yield _image(spec, raw, "CYX", "", [], "NumPy memory map", [])
        return
    if suffix in (".mat", ".h5", ".hdf5"):
        if h5py.is_hdf5(path):
            with h5py.File(path, "r") as file:
                datasets = {}
                def collect(name, obj):
                    if isinstance(obj, h5py.Dataset) and obj.ndim == 3 and obj.dtype.kind in "buif" and not name.startswith("#"):
                        datasets[name] = obj
                file.visititems(collect)
                name = _select_dataset(datasets, spec.dataset)
                raw = datasets[name]
                # MATLAB v7.3 reverses dimension order in its HDF5 representation.
                matlab = suffix == ".mat" and "MATLAB_class" in raw.attrs
                default = "YXC" if matlab else "CYX"
                notes = ["Axis order refers to the array as shown in MATLAB." if matlab else "Axis order refers to the stored HDF5 dataset."]
                reader = "MAT v7.3 / HDF5" if suffix == ".mat" else "HDF5 dataset"
                yield _image(spec, raw, default, name, sorted(datasets), reader, notes, reverse=matlab)
            return
        if suffix != ".mat":
            raise ValueError("The selected file is not an HDF5 container.")
        datasets = {
            name: (shape, kind)
            for name, shape, kind in whosmat(path)
            if len(shape) == 3 and kind in _MAT_DTYPES
        }
        name = _select_dataset(datasets, spec.dataset)
        shape, kind = datasets[name]
        if inspect_only:
            raw = _ArrayInfo(shape, _MAT_DTYPES[kind])
        else:
            raw = loadmat(path, variable_names=[name])[name]
            if kind == "logical":
                raw = raw.astype(bool, copy=False)
        yield _image(
            spec, raw, "YXC", name, sorted(datasets), "Classic MATLAB",
            ["Classic MAT import loads the selected array into RAM before conversion."],
        )
        return
    if suffix in (".tif", ".tiff"):
        with tifffile.TiffFile(path) as file:
            indices = [str(i) for i, s in enumerate(file.series) if len(s.shape) == 3]
            if not indices:
                raise ValueError("This TIFF has no three-dimensional image series.")
            dataset = spec.dataset or indices[0]
            if dataset not in indices:
                raise ValueError(f"Select an available TIFF series: {', '.join(indices)}")
            series = file.series[int(dataset)]
            default = _tiff_axes(series)
            if inspect_only:
                raw = _ArrayInfo(series.shape, series.dtype)
                yield _image(spec, raw, default, dataset, indices, "TIFF series", [])
            else:
                try:
                    raw = tifffile.memmap(path, series=int(dataset), mode="r")
                except ValueError:
                    with tempfile.TemporaryDirectory(prefix="home-zarr-tiff-") as work:
                        raw = series.asarray(out=str(Path(work) / "decoded.dat"))
                        yield _image(spec, raw, default, dataset, indices, "TIFF decoded to temporary disk", [])
                else:
                    yield _image(spec, raw, default, dataset, indices, "TIFF memory map", [])
        return
    if suffix == ".hdr" or suffix in _ENVI_BINARY_SUFFIXES:
        from spectral.io import envi

        header = path if suffix == ".hdr" else _envi_header(path)
        image_path = None if suffix == ".hdr" else str(path)
        envi_image = envi.open(str(header), image=image_path)
        raw = envi_image.open_memmap(interleave="bip", writable=False)
        meta = dict(envi_image.metadata)
        yield _image(spec, raw, "YXC", "", [], "ENVI memory map", [], embedded=meta)
        return
    raise ValueError("Choose a NumPy (.npy), MATLAB (.mat), HDF5, TIFF, or ENVI image.")


def _inspection(image):
    notes = list(image.notes)
    if image.study_scope:
        notes.append("The shape and float64 dtype match tested study geometry. Timing coefficients are from the study machine.")
    else:
        notes.append("The shape or dtype falls outside the tested float64 study geometry.")
    if min(n - needed for n, needed in zip(image.shape, (8, 32, 64))) < 0:
        notes.append("This image is too small for the fixed study requests. Use a manual layout.")
    return {
        "shape": list(image.shape),
        "dtype": str(image.dtype),
        "logical_bytes": image.logical_bytes,
        "study_scope": image.study_scope,
        "notes": notes,
        "reader": image.reader,
        "axes": image.input_axes,
        "dataset": image.dataset,
        "datasets": image.datasets,
        "metadata": image.metadata,
    }


def inspect_input(spec):
    """Read cube geometry and metadata without decoding pixel data."""
    with _open_image(spec, inspect_only=True) as image:
        return _inspection(image)


class _PlanningCube:
    """Supply the frozen estimator with float64 samples on demand."""

    def __init__(self, image):
        self.image = image
        self.nbytes = math.prod(image.shape) * 8

    def __getitem__(self, key):
        ranges = tuple(range(n)[sl] for n, sl in zip(self.image.shape, key))
        return _PlanningLevel(self.image, ranges)


class _PlanningLevel:
    def __init__(self, image, ranges):
        self.image = image
        self.ranges = ranges
        self.shape = tuple(map(len, ranges))

    def __getitem__(self, key):
        ranges = [r[sl] for r, sl in zip(self.ranges, key)]
        return self.image.read(tuple(slice(r.start, r.stop, r.step) for r in ranges)).astype(np.float64, copy=False)


def rank_input(
    spec, profile, operations, memory_bytes, storage_bytes, allow_exploratory,
    callback=_ignore_progress, canceled=_keep_running,
):
    """Rank candidates with the paper's coefficients and resource estimators."""
    if profile not in PROFILES:
        raise ValueError("Select a study workload.")
    if operations < 1 or memory_bytes < 1 or storage_bytes < 1:
        raise ValueError("Operations and resource limits must be positive.")
    _check_canceled(canceled)
    inspection = inspect_input(spec)
    if any(n < needed for n, needed in zip(inspection["shape"], (8, 32, 64))):
        raise ValueError("Ranking needs at least 8 channels, 32 rows and 64 columns for the fixed study requests. Use a manual layout.")
    if not inspection["study_scope"] and not allow_exploratory:
        raise ValueError("Enable exploratory predictions for images outside the tested float64 study geometry.")
    model = json.loads((PAPER / "selector_results.json").read_text(encoding="utf-8"))
    configs = [item for item in CONFIGS if item["id"] not in TRAIN]
    weights = PROFILES[profile]
    ranking = []
    start = time.perf_counter()
    callback(0, "Opening image for compression sampling")
    with _open_image(spec) as image:
        cube = _PlanningCube(image)
        for count, config in enumerate(configs, 1):
            _check_canceled(canceled)
            resource = estimate(cube, config)
            preparation = max(0.0, float(np.dot(resource["build_features"], model["build_coefficients"])))
            operation = sum(
                weight * max(1e-8, float(np.dot(geometry(image.shape, config, op)[0], model["coefficients"][op])))
                for weight, op in zip(weights, OPS)
            )
            storage_fits = resource["storage_estimate"] <= storage_bytes
            memory_fits = resource["memory_estimate"] <= memory_bytes
            ranking.append({
                "configuration": config,
                "estimated_storage_bytes": resource["storage_estimate"],
                "estimated_memory_bytes": resource["memory_estimate"],
                "predicted_total_s": preparation + operations * operation,
                "predicted_preparation_s": preparation,
                "predicted_operation_s": operation,
                "fits": storage_fits and memory_fits,
                "storage_fits": storage_fits,
                "memory_fits": memory_fits,
            })
            callback(100 * count // len(configs), f"Estimated {count} of {len(configs)} layouts")
    ranking.sort(key=lambda row: row["predicted_total_s"])
    warnings = [
        "Timing coefficients come from the study machine.",
        "Resource estimates are planning values, and allocation can exceed them.",
        "Modeled preparation is for the study builder. GUI conversion time is measured separately.",
    ]
    if not inspection["study_scope"]:
        warnings.append("Predictions for this shape or dtype are exploratory. Byte estimates use the study's float64 model.")
    return {
        "recommended": next((row for row in ranking if row["fits"]), None),
        "ranking": ranking,
        "estimation_and_selection_s": time.perf_counter() - start,
        "scope": "Original six-operation study model, 21 held-out configurations",
        "study_scope": inspection["study_scope"],
        "warnings": warnings,
        "profile": profile,
        "operations": operations,
        "storage_limit_bytes": storage_bytes,
        "memory_limit_bytes": memory_bytes,
    }


def _chunk_plan(shape, chunks, levels):
    for level in range(levels):
        step = 2 ** level
        dims = (shape[0], math.ceil(shape[1] / step), math.ceil(shape[2] / step))
        blocked = (
            min(dims[0], chunks[0]),
            min(dims[1], max(8, chunks[1] // step) if level else chunks[1]),
            min(dims[2], max(8, chunks[2] // step) if level else chunks[2]),
        )
        yield step, dims, blocked


def _chunk_keys(dims, chunks):
    for starts in product(*(range(0, n, c) for n, c in zip(dims, chunks))):
        yield tuple(slice(start, min(n, start + c)) for n, c, start in zip(dims, chunks, starts))


def _source_key(key, step):
    c, y, x = key
    return c, slice(y.start * step, y.stop * step, step), slice(x.start * step, x.stop * step, step)


def _same_bits(left, right, dtype):
    return memoryview(np.ascontiguousarray(left, dtype=dtype)).cast("B") == memoryview(
        np.ascontiguousarray(right, dtype=dtype)
    ).cast("B")


class _PeakRSS:
    def __enter__(self):
        self.process = psutil.Process()
        self.peak = self.process.memory_info().rss
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()
        return self

    def _sample(self):
        while not self.stop.wait(0.02):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self.peak = max(self.peak, self.process.memory_info().rss)


def _publish_store(staged, target):
    if sys.platform == "darwin":
        # Darwin renamex_np(..., RENAME_EXCL) guarantees same-volume publication without replacement.
        rename_exclusive = ctypes.CDLL(None, use_errno=True).renamex_np
        rename_exclusive.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint)
        rename_exclusive.restype = ctypes.c_int
        if rename_exclusive(os.fsencode(staged), os.fsencode(target), 0x4):
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error), target)
    else:
        if os.path.lexists(target):
            raise FileExistsError(errno.EEXIST, "The output already exists", target)
        staged.rename(target)


def convert_input(
    spec, output, chunks, levels, verify=True, callback=_ignore_progress, canceled=_keep_running,
):
    """Write the output privately, verify stored chunks, then publish a new store and report."""
    if len(chunks) != 3 or any(n < 1 for n in chunks) or not 1 <= levels <= 5:
        raise ValueError("Provide positive C × Y × X chunk dimensions and one to five levels.")
    output = Path(output).expanduser().absolute()
    if not output.name.lower().endswith(".ome.zarr"):
        raise ValueError("The output directory name must end in .ome.zarr.")
    if not output.parent.is_dir():
        raise ValueError("The output directory’s parent must exist.")
    report_path = output.with_name(output.name + ".report.json")
    if any(os.path.lexists(path) for path in (output, report_path)):
        raise FileExistsError("The output store or report already exists. Choose a new name.")
    _check_canceled(canceled)
    callback(0, "Opening input")
    stage = Path(tempfile.mkdtemp(prefix=".home-zarr-", dir=output.parent))
    staged = stage / "store"
    try:
        with _PeakRSS() as rss:
            with _open_image(spec) as image:
                inspection = _inspection(image)
                plan = list(_chunk_plan(image.shape, chunks, levels))
                step_count = sum(math.prod(math.ceil(n / c) for n, c in zip(dims, blocked)) for _, dims, blocked in plan)
                work = step_count * (2 if verify else 1)
                completed = 0
                last_percent = 0
                descriptions = []
                verified_chunks = verified_values = 0
                group = zarr.open_group(staged, mode="w-", zarr_format=3)
                start = time.perf_counter()
                for index, (step, dims, blocked) in enumerate(plan):
                    _check_canceled(canceled)
                    array = group.create_array(
                        str(index), shape=dims, dtype=image.dtype, chunks=blocked,
                        dimension_names=("c", "y", "x"),
                        serializer=BytesCodec(endian="little"),
                        compressors=[BloscCodec(cname="zstd", clevel=5, shuffle="shuffle", typesize=image.dtype.itemsize)],
                        config={"write_empty_chunks": True},
                    )
                    descriptions.append({
                        "path": str(index),
                        "coordinateTransformations": [{"type": "scale", "scale": [1, step, step]}],
                    })
                    for key in _chunk_keys(dims, blocked):
                        _check_canceled(canceled)
                        array[key] = image.read(_source_key(key, step))
                        completed += 1
                        percent = 98 * completed // work
                        if percent > last_percent:
                            last_percent = percent
                            callback(percent, f"Writing resolution {index + 1} of {levels}")
                metadata = {
                    "version": "0.5",
                    "multiscales": [{
                        "axes": [
                            {"name": "c", "type": "channel"},
                            {"name": "y", "type": "space"},
                            {"name": "x", "type": "space"},
                        ],
                        "datasets": descriptions,
                    }],
                }
                group.attrs["ome"] = metadata
                if image.metadata:
                    # This sidecar attribute is independent of NGFF's display metadata.
                    group.attrs["spectral"] = image.metadata
                write_s = time.perf_counter() - start
                verification_start = time.perf_counter()
                if verify:
                    # Reopen the completed store before reading back every written chunk.
                    written = zarr.open_group(staged, mode="r")
                    for index, (step, dims, blocked) in enumerate(plan):
                        array = written[str(index)]
                        for key in _chunk_keys(dims, blocked):
                            _check_canceled(canceled)
                            expected = image.read(_source_key(key, step))
                            actual = array[key]
                            if not _same_bits(actual, expected, image.dtype):
                                raise ValueError(f"Stored samples differ from source at resolution {index}, chunk {key}.")
                            verified_chunks += 1
                            verified_values += actual.size
                            completed += 1
                            percent = 98 * completed // work
                            if percent > last_percent:
                                last_percent = percent
                                callback(percent, f"Verifying resolution {index + 1} of {levels}")
                verify_s = time.perf_counter() - verification_start if verify else 0.0
        stored_bytes = sum(path.stat().st_size for path in staged.rglob("*") if path.is_file())
        report = {
            "output": str(output),
            "source": Path(spec.path).name,
            "input": inspection,
            "chunks": list(plan[0][2]),
            "levels": levels,
            "level_shapes": [list(dims) for _, dims, _ in plan],
            "level_chunks": [list(blocked) for _, _, blocked in plan],
            "stored_bytes": stored_bytes,
            "write_s": write_s,
            "verification_s": verify_s,
            "verified": bool(verify),
            "verified_chunks": verified_chunks,
            "verified_values": verified_values,
            "peak_rss_bytes": rss.peak,
            "memory_metric": "Sampled process RSS during import, writing, and verification",
            "report_path": str(report_path),
        }
        _check_canceled(canceled)
        callback(99, "Publishing store and report")
        staged_report = stage / "report.json"
        staged_report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.link(staged_report, report_path)
        try:
            _publish_store(staged, output)
        except OSError:
            report_path.unlink()
            raise
        callback(100, "Conversion complete")
        return report
    finally:
        shutil.rmtree(stage, ignore_errors=True)
