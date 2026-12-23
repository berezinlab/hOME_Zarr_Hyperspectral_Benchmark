#!/usr/bin/env python3
"""Independently check the leading PCA components by covariance eigendecomposition."""
import os
for key in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits


def rel(a, b):
    return float(np.linalg.norm(a-b) / max(np.linalg.norm(b), np.finfo(float).tiny))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    checks = {}
    with threadpool_limits(limits=1):
        for bands in [64, 220]:
            a = np.load(args.data / f"IndianPine{bands}.npy", mmap_mode="r")
            x = np.array(a.reshape(bands, -1).T, dtype=np.float64, order="C", copy=True)
            model = PCA(n_components=4, svd_solver="full", copy=True, whiten=False)
            scores = model.fit_transform(x)
            centered = x - model.mean_
            covariance = centered.T @ centered / (len(x)-1)
            values, vectors = np.linalg.eigh(covariance)
            values = values[::-1]
            vectors = vectors[:, ::-1]
            signs = np.sign(np.sum(vectors[:, :3] * model.components_[:3].T, axis=0))
            signs[signs == 0] = 1
            aligned_vectors = vectors[:, :3] * signs
            eigen_scores = centered @ aligned_vectors
            result = {
                "top4_svd_explained_variance": model.explained_variance_.tolist(),
                "top4_svd_explained_variance_ratio": model.explained_variance_ratio_.tolist(),
                "covariance_eigh_top4_variance_relative_error": rel(values[:4], model.explained_variance_),
                "covariance_eigh_top3_component_relative_error": rel(aligned_vectors, model.components_[:3].T),
                "covariance_eigh_top3_score_relative_error": rel(eigen_scores, scores[:, :3]),
                "relative_gap_component3_to4": float((values[2]-values[3])/values[2]),
            }
            result["all_checks_pass"] = all(result[k] <= 1e-7 for k in result if k.endswith("relative_error"))
            if not result["all_checks_pass"]:
                raise AssertionError(result)
            checks[str(bands)] = result
    payload = {"comparison": "Centered dense full-SVD PCA vs independently computed NumPy covariance eigendecomposition; canonical source arrays only", "tolerance": 1e-7, "inputs": checks}
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
