"""Data preparation, scoring, and reporting shared by the experiment and its replay."""

import hashlib
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from corrected_model import DirectCollision
from phase_space import flow_features
from reference_density_model import ReferenceDensityPhaseSpace

HERE = Path(__file__).resolve().parent
MANIFEST_SHA256 = "1cf7dcd3441f196f10ade0e8a38ec3fb85d582a52287a32e0073ec4ca0c46979"
PARQUET_SHA256 = "3ee628df95aa53705e256555f61c26c1516a92cbbafad867beca0560d5badf0f"


def load_data(settings):
    """Resolve the original Parquet and split manifest inside this folder."""
    manifest = HERE / "data" / "split_manifest.csv"
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != MANIFEST_SHA256:
        raise ValueError("The split manifest differs from the archived experiment.")
    # Older checkpoints record the original absolute path. Use the bundled
    # archive with the same basename and check the exact Parquet member bytes.
    archive_path = HERE / "data" / Path(settings["input"]).name
    with ZipFile(archive_path) as archive:
        parquet = archive.read(settings["parquet_member"])
    if hashlib.sha256(parquet).hexdigest() != PARQUET_SHA256:
        raise ValueError("The Parquet input differs from the archived experiment.")
    return pd.read_csv(manifest), pd.read_parquet(io.BytesIO(parquet))


def configuration(base, frame, mode, window):
    training = frame.loc[frame.split.eq("train")]
    normal_windows = []
    for _, group in training.groupby("capture_id"):
        timestamps = group.ts.to_numpy()
        bins = np.floor((timestamps - timestamps.min()) / window).astype(int)
        normal = group.y.to_numpy() == 0
        counts = np.bincount(bins[normal], minlength=int(bins.max()) + 1)
        normal_windows.extend(counts.tolist())
    assert sum(normal_windows) == 6063
    reference = float(np.mean(normal_windows)) if mode == "normal_window_reference" else float(len(training))
    return {**base, "window_seconds": window, "bins_per_dimension": 8,
            "gaussian_sigma_bins": 0.5, "density_normalization": mode,
            "density_reference_count": reference}


def compute(frame, config):
    features = flow_features(frame, config["minimum_duration_seconds"])
    features[:, :2] = frame[["orig_bytes", "resp_bytes"]].to_numpy(float)
    normal = frame.split.eq("train") & frame.y.eq(0)
    phase = ReferenceDensityPhaseSpace(config, "raw", "linear", 0.0).fit(features[normal])
    parts, windows = phase.terms(frame, features)
    interactions = phase.collision(frame, features, windows)
    residual = np.abs(parts.sum(axis=1) - DirectCollision().predict(interactions[:, :3]))
    assert np.isfinite(residual).all()
    return phase, parts, windows, interactions, residual


def score(labels, predictions):
    y, p = np.asarray(labels, dtype=int), np.asarray(predictions, dtype=int)
    assert np.isin(y, [0, 1]).all() and np.isin(p, [0, 1]).all()
    tn = int(((y == 0) & (p == 0)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum())
    tp = int(((y == 1) & (p == 1)).sum())

    def ratio(numerator, denominator):
        return numerator / denominator if denominator else 0.0

    return dict(flows=len(y), benign=tn + fp, malicious=tp + fn,
                tn=tn, fp=fp, fn=fn, tp=tp,
                accuracy=ratio(tp + tn, len(y)), f1=ratio(2 * tp, 2 * tp + fp + fn),
                recall=ratio(tp, tp + fn), precision=ratio(tp, tp + fp))


def print_split_metrics(metrics):
    print(f"{'Split':<10} {'Flows':>6} {'Accuracy':>10} {'F1 score':>10} "
          f"{'Recall':>9} {'Precision':>12}")
    for split in ("train", "validation", "test"):
        row = metrics[split]
        print(f"{split:<10} {row['flows']:>6} {row['accuracy']:>10.2%} "
              f"{row['f1']:>10.2%} {row['recall']:>9.2%} {row['precision']:>12.2%}",
              flush=True)
