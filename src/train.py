"""Train the SmartCart segmentation pipeline.

Run from the repository root so the saved artifact resolves ``src.features`` correctly:

    uv run python -m src.train --data data/raw/customers.csv \\
        --output models/segmentation_pipeline.joblib
    uv run python -m src.train --data data/raw/customers.csv \\
        --output models/segmentation_pipeline.joblib --k 4
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import joblib
import sklearn
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import silhouette_score

from src.features import (
    build_pipeline,
    build_preprocessor,
    engineer_features,
    read_customer_csv,
    summarize_segments,
)

LOGGER = logging.getLogger("smartcart.train")

ALGORITHMS = ("kmeans", "agglomerative")
DEFAULT_K_MIN = 3
DEFAULT_K_MAX = 8
SILHOUETTE_SAMPLE_CAP = 5_000
BUNDLED_SAMPLE_SIZE = 2_000


def make_estimator(algorithm: str, k: int, seed: int):
    """Return an unfitted clustering estimator for ``algorithm`` with ``k`` clusters."""
    if algorithm == "kmeans":
        return KMeans(n_clusters=k, n_init=10, random_state=seed)
    if algorithm == "agglomerative":
        return AgglomerativeClustering(n_clusters=k, linkage="ward")
    raise ValueError(f"Unknown algorithm: {algorithm}")


def evaluate_candidates(matrix, k_values: list[int], seed: int) -> list[dict]:
    """Fit every algorithm/k combination and score it with the Silhouette Score."""
    results = []
    for algorithm in ALGORITHMS:
        for k in k_values:
            labels = make_estimator(algorithm, k, seed).fit_predict(matrix)
            if len(set(labels)) < 2:
                continue
            score = silhouette_score(
                matrix,
                labels,
                sample_size=min(len(matrix), SILHOUETTE_SAMPLE_CAP),
                random_state=seed,
            )
            results.append({"algorithm": algorithm, "k": int(k), "silhouette": float(score)})
            LOGGER.info("%-14s k=%d  silhouette=%.4f", algorithm, k, score)
    return results


def train(data: Path, output: Path, k: int | None, k_min: int, k_max: int, seed: int):
    """Train, select, and persist the segmentation pipeline. Returns the fitted pipeline."""
    raw = read_customer_csv(data)
    features = engineer_features(raw)
    if len(features) < 10:
        raise SystemExit(f"Need at least 10 customer rows to segment; found {len(features)}.")
    LOGGER.info("Loaded %d customers from %s", len(features), data)

    k_upper = min(k_max, len(features) - 1)
    k_values = [k] if k is not None else list(range(k_min, k_upper + 1))
    matrix = build_preprocessor().fit_transform(features)

    candidates = evaluate_candidates(matrix, k_values, seed)
    if not candidates:
        raise SystemExit("No valid clustering configuration found; check the input data.")
    best = max(candidates, key=lambda c: c["silhouette"])
    LOGGER.info(
        "Selected %s with k=%d (silhouette=%.4f)", best["algorithm"], best["k"], best["silhouette"]
    )

    pipeline = build_pipeline(make_estimator(best["algorithm"], best["k"], seed))
    pipeline.fit(features)
    clusterer = pipeline.named_steps["cluster"]
    clusterer.report_ = {
        **best,
        "n_customers": int(len(features)),
        "fixed_k": k is not None,
        "candidates": candidates,
        "profiles": summarize_segments(features, clusterer.labels_),
        # Engineered features only (no raw records), so deployed apps can draw charts without data.
        "sample": features.sample(
            n=min(len(features), BUNDLED_SAMPLE_SIZE), random_state=seed
        ).reset_index(drop=True),
        "sklearn_version": sklearn.__version__,
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, output)
    LOGGER.info("Saved pipeline to %s", output)
    return pipeline, features


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the SmartCart segmentation pipeline.")
    parser.add_argument("--data", type=Path, default=Path("data/raw/customers.csv"))
    parser.add_argument("--output", type=Path, default=Path("models/segmentation_pipeline.joblib"))
    parser.add_argument("--k", type=int, default=None, help="Fixed cluster count (skips k search).")
    parser.add_argument("--k-min", type=int, default=DEFAULT_K_MIN, help="Smallest k to evaluate.")
    parser.add_argument("--k-max", type=int, default=DEFAULT_K_MAX, help="Largest k to evaluate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument(
        "--export",
        type=Path,
        default=None,
        help="Optional CSV path (e.g. data/processed/segmented_customers.csv) for labeled output.",
    )
    args = parser.parse_args(argv)
    if args.k is not None and args.k < 2:
        parser.error("--k must be at least 2.")
    if args.k_min < 2 or args.k_max < args.k_min:
        parser.error("Require 2 <= --k-min <= --k-max.")
    return args


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args(argv)
    if not args.data.exists():
        LOGGER.error("Data file not found: %s", args.data)
        return 1

    pipeline, features = train(args.data, args.output, args.k, args.k_min, args.k_max, args.seed)

    report = pipeline.named_steps["cluster"].report_
    profiles = report["profiles"].round(2)
    LOGGER.info("\nSegment profiles (means):\n%s", profiles.to_string())

    if args.export is not None:
        labeled = features.assign(segment=pipeline.named_steps["cluster"].labels_)
        args.export.parent.mkdir(parents=True, exist_ok=True)
        labeled.to_csv(args.export, index_label="row")
        LOGGER.info("Exported labeled customers to %s", args.export)
    return 0


if __name__ == "__main__":
    sys.exit(main())
