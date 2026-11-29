"""Partial Boltzmann residual from flow statistics, with explicit dimensional conventions."""

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import cdist

FEATURE_NAMES = [
    "orig_mean_ip_packet_bytes", "resp_mean_ip_packet_bytes",
    "orig_bytes_per_second", "resp_bytes_per_second",
]


def flow_features(frame, minimum_duration, representation="packet_means"):
    packets = frame[["orig_pkts", "resp_pkts"]].to_numpy(dtype=float)
    ip_bytes = frame[["orig_ip_bytes", "resp_ip_bytes"]].to_numpy(dtype=float)
    means = np.divide(ip_bytes, packets, out=np.zeros_like(ip_bytes), where=packets > 0)
    duration = np.maximum(frame.duration.to_numpy(dtype=float), minimum_duration)
    rates = frame[["orig_bytes", "resp_bytes"]].to_numpy(dtype=float) / duration[:, None]
    statistics = means if representation == "packet_means" else frame[["orig_bytes", "resp_bytes"]].to_numpy(dtype=float)
    features = np.column_stack((statistics, rates))
    if not np.isfinite(features).all() or (features < 0).any():
        raise ValueError("Flow features must be finite and nonnegative")
    return features


class PhaseSpace:
    def __init__(self, config):
        self.config = config

    def fit(self, normal_features):
        logged = np.log1p(normal_features)
        self.lower, self.upper = np.quantile(logged, self.config["normal_quantiles"], axis=0)
        self.scale = self.upper - self.lower
        if (self.scale <= 0).any():
            raise ValueError("Normal training data must vary in all four phase-space dimensions")
        return self

    def transform(self, features):
        original = (np.log1p(features) - self.lower) / self.scale
        clipped = np.clip(original, 0, 1)
        # A coordinate transformation has no physical acceleration. Only clipping
        # contributes an offset here, measured in the same normalized coordinates.
        acceleration = (clipped[:, 2:] - original[:, 2:]) / self.config["window_seconds"]
        return clipped, acceleration

    def density(self, coordinates):
        bins = self.config["bins_per_dimension"]
        shape = (bins,) * 4
        histogram = np.histogramdd(coordinates, bins=shape, range=[(0, 1)] * 4)[0]
        if len(coordinates):
            histogram /= len(coordinates)
        smooth = gaussian_filter(histogram, self.config["gaussian_sigma_bins"], mode="reflect")
        # Density integrates to one over the unit phase space in an occupied window.
        return smooth * bins ** 4

    def terms(self, frame, features):
        coordinates, acceleration = self.transform(features)
        n = len(frame)
        components = np.full((n, 3), np.nan, dtype=float)
        window_ids = np.zeros(n, dtype=np.int64)
        dt = self.config["window_seconds"]
        bins = self.config["bins_per_dimension"]
        step = 1 / bins
        captures = frame.evaluation_segment.to_numpy()
        times = frame.ts.to_numpy(dtype=float)
        for capture in sorted(set(captures)):
            indices = np.flatnonzero(captures == capture)
            windows = np.floor((times[indices] - times[indices].min()) / dt).astype(np.int64)
            window_ids[indices] = windows
            last = int(windows.max())
            for window in np.unique(windows):
                if window == last:
                    # Forward differences need a future window. Do not invent its density.
                    continue
                current = indices[windows == window]
                following = indices[windows == window + 1]
                density = self.density(coordinates[current])
                next_density = self.density(coordinates[following])
                cells = np.minimum((coordinates[current] * bins).astype(int), bins - 1)
                key = tuple(cells.T)
                components[current, 0] = ((next_density - density) / dt)[key]
                # Central finite differences internally, one-sided differences at grid edges.
                gradient = np.gradient(density, step, edge_order=2)
                grad_x = np.column_stack([gradient[axis][key] for axis in (0, 1)])
                grad_v = np.column_stack([gradient[axis][key] for axis in (2, 3)])
                components[current, 1] = (coordinates[current, 2:] * grad_x).sum(axis=1)
                components[current, 2] = (acceleration[current] * grad_v).sum(axis=1)
        return components, window_ids

    def collision(self, frame, features, window_ids):
        coordinates, _ = self.transform(features)
        output = np.zeros((len(frame), 4))
        for _, group in frame.groupby("evaluation_segment", sort=True):
            indices = group.index.to_numpy()
            for window in np.unique(window_ids[indices]):
                current = indices[window_ids[indices] == window]
                count = len(current)
                if count < 2:
                    continue
                values = coordinates[current]
                # Leave-one-out Gaussian similarity is a metadata proxy for payload similarity.
                distances = cdist(values, values, metric="sqeuclidean")
                kernel = np.exp(-distances / (2 * self.config["similarity_bandwidth"] ** 2))
                np.fill_diagonal(kernel, 0)
                similarity = kernel.sum(axis=1) / (count - 1)
                destinations = frame.loc[current, ["resp_h", "resp_p"]]
                repeats = destinations.groupby(["resp_h", "resp_p"])["resp_h"].transform("size")
                concentration = (repeats.to_numpy() - 1) / (count - 1)
                bins = self.config["bins_per_dimension"]
                histogram = np.histogram2d(values[:, 0], values[:, 1], bins=bins,
                                           range=[(0, 1), (0, 1)])[0]
                joint = histogram / histogram.sum()
                px, py = joint.sum(1), joint.sum(0)
                product = px[:, None] * py[None, :]
                mask = joint > 0
                mutual_info = np.sum(joint[mask] * np.log(joint[mask] / product[mask]))
                hx = -np.sum(px[px > 0] * np.log(px[px > 0]))
                hy = -np.sum(py[py > 0] * np.log(py[py > 0]))
                normalized_mi = np.clip(mutual_info / np.sqrt(hx * hy), 0, 1) if hx * hy > 0 else 0.0
                combined = (similarity + concentration + normalized_mi) / 3
                output[current] = np.column_stack((similarity, concentration,
                                                   np.full(count, normalized_mi), combined))
        return output
