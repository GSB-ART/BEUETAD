"""Explicit alternative discretizations; these are assumptions, not proven physics."""
import numpy as np
from scipy.ndimage import map_coordinates
from phase_space import PhaseSpace, flow_features


class RefinedPhaseSpace(PhaseSpace):
    def __init__(self, config, time_mode, sampling, margin):
        super().__init__(config)
        self.time_mode, self.sampling, self.margin = time_mode, sampling, margin

    def fit(self, features):
        super().fit(features)
        # Add symmetric room around the normal-training range, without test access.
        self.lower = self.lower - self.margin * self.scale
        self.upper = self.upper + self.margin * self.scale
        self.scale = self.upper - self.lower
        return self

    def terms(self, frame, features):
        coordinates, acceleration = self.transform(features)
        parts = np.full((len(frame), 3), np.nan)
        window_ids = np.zeros(len(frame), dtype=np.int64)
        dt, bins = self.config['window_seconds'], self.config['bins_per_dimension']
        groups = frame.evaluation_segment.to_numpy()
        times = frame.ts.to_numpy(dtype=float)
        for group in sorted(set(groups)):
            indices = np.flatnonzero(groups == group)
            windows = np.floor((times[indices]-times[indices].min())/dt).astype(np.int64)
            window_ids[indices] = windows
            last = windows.max()
            for window in np.unique(windows):
                if window == last:
                    continue
                current = indices[windows == window]
                following = indices[windows == window+1]
                density = self.density(coordinates[current])
                future = self.density(coordinates[following])
                cells = np.minimum((coordinates[current]*bins).astype(int), bins-1)
                key = tuple(cells.T)
                points = (coordinates[current]*bins-.5).T

                def sample(array):
                    if self.sampling == 'linear':
                        return map_coordinates(array, points, order=1, mode='nearest', prefilter=False)
                    return array[key]

                gradient = np.gradient(density, 1/bins, edge_order=2)
                grad_x = np.column_stack([sample(gradient[a]) for a in (0, 1)])
                grad_v = np.column_stack([sample(gradient[a]) for a in (2, 3)])
                parts[current, 0] = sample((future-density)/dt)
                # A unit normalized velocity traverses a unit state range per
                # observation window. This is an explicit nondimensionalization
                # hypothesis, not a claim that byte rates are state derivatives.
                time_scale = dt if self.time_mode == 'window' else 1.
                parts[current, 1] = (coordinates[current, 2:]*grad_x).sum(axis=1)/time_scale
                parts[current, 2] = (acceleration[current]*grad_v).sum(axis=1)
        return parts, window_ids


def compute(frame, config, representation):
    if '|' in representation:
        name, mode, sampling, margin = representation.split('|')
        model = RefinedPhaseSpace(config, mode, sampling, float(margin))
    else:
        name = representation
        model = PhaseSpace(config)
    features = flow_features(frame, config['minimum_duration_seconds'], name)
    normal = frame.split.eq('train') & frame.y.eq(0)
    model.fit(features[normal])
    parts, windows = model.terms(frame, features)
    interactions = model.collision(frame, features, windows)
    values = np.abs(parts.sum(axis=1)-interactions[:, 3])
    return model, parts, interactions, windows, values
