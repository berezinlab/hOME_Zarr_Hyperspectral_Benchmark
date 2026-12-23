#!/usr/bin/env python3
"""Fetch the identified Purdue source and create exact canonical PCA inputs."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import tifffile

SOURCE_URL = "https://purr.purdue.edu/publications/1947/serve/1/20540?el=1&download=1"
SOURCE_SHA256 = "d995a8ace3b9258269e0e6fe780e2bd39fadc1a49192fd67c3ddee0b77e373e5"


def sha_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--source-tiff", type=Path)
    args = p.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    for name in ["IndianPine64.npy", "IndianPine220.npy", "source_manifest.json"]:
        if (out / name).exists():
            raise FileExistsError(f"Refusing to overwrite {out / name}; use a new output directory")
    src = args.source_tiff.resolve() if args.source_tiff else out / "19920612_AVIRIS_IndianPine_Site3.tif"
    if not src.exists():
        with urlopen(Request(SOURCE_URL, headers={"User-Agent": "HSI-PCA-reproducibility"}), timeout=120) as r:
            payload = r.read(20_000_001)
        if len(payload) > 20_000_000:
            raise RuntimeError("Unexpectedly large response; no source file written")
        if hashlib.sha256(payload).hexdigest() != SOURCE_SHA256:
            raise RuntimeError("Downloaded source differs from the benchmark TIFF; no file written")
        src.write_bytes(payload)
    if sha_file(src) != SOURCE_SHA256:
        raise RuntimeError("Source TIFF checksum differs from the benchmark input")
    raw = tifffile.imread(src)
    if raw.shape != (220, 145, 145) or raw.dtype != np.dtype("uint16"):
        raise ValueError(f"Unexpected original shape or precision: {raw.shape}, {raw.dtype}")
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "doi": "10.4231/R7RX991C", "repository": "Purdue University Research Repository",
        "publication_id": 1947, "version": 1, "license": "CC0 1.0 Universal",
        "source_url": SOURCE_URL, "source_filename": src.name,
        "source_file_sha256": SOURCE_SHA256, "source_shape_cyx": list(raw.shape),
        "source_dtype": str(raw.dtype),
        "preprocessing": "First 64 file channels or all 220 file channels, exactly promoted uint16 to float64; no normalization, radiometric transform, bad-band removal, spatial interpolation, or pixel exclusion",
        "scope": "Two spectral selections from one acquisition; not independent dataset replication",
        "arrays": {},
    }
    for count in [64, 220]:
        a = np.array(raw[:count], dtype="<f8", order="C", copy=True)
        if not np.array_equal(a, raw[:count]):
            raise AssertionError("Promotion changed the retained digital values")
        dest = out / f"IndianPine{count}.npy"
        np.save(dest, a, allow_pickle=False)
        manifest["arrays"][dest.name] = {
            "shape_cyx": list(a.shape), "dtype": str(a.dtype),
            "array_c_bytes_sha256": hashlib.sha256(a.tobytes(order="C")).hexdigest(),
            "npy_file_sha256": sha_file(dest), "logical_bytes": int(a.nbytes),
        }
    (out / "source_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
