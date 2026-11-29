"""Complete temporal-boundary discretization for the existing Boltzmann model.

Interior terms are unchanged. At a terminal window use a backward secant;
for a segment containing one window use two observed temporal subwindows.
This is an explicit offline numerical assumption, not an invented future state.
"""
import numpy as np
from scipy.ndimage import map_coordinates
from tail_preserving_model import TailPreservingPhaseSpace


class CompleteBoundaryPhaseSpace(TailPreservingPhaseSpace):
    def terms(self, frame, features):
        parts, window_ids = super().terms(frame, features)
        old_valid = np.isfinite(parts).all(axis=1)
        old_values = parts[old_valid].copy()
        coordinates, acceleration = self.transform(features)
        dt, bins = self.config['window_seconds'], self.config['bins_per_dimension']
        self.derivative_scheme = np.full(len(frame), 'forward', dtype='<U40')
        self.temporal_interval = np.full(len(frame), float(dt))
        self.boundary_diagnostics = []
        for name, group in frame.groupby('evaluation_segment', sort=True):
            indices = group.index.to_numpy()
            windows = window_ids[indices]
            occupied = np.unique(windows)
            last = int(occupied[-1])
            current = indices[windows == last]
            density = self.density(coordinates[current])
            if len(occupied) >= 2:
                previous = int(occupied[-2])
                past = indices[windows == previous]
                interval = float((last-previous)*dt)
                temporal_grid = (density-self.density(coordinates[past]))/interval
                scheme = 'backward_terminal'
                reference = dict(previous_window=previous, previous_flows=len(past))
            else:
                times = frame.loc[indices, 'ts'].to_numpy(dtype=float)
                midpoint = (times.min()+times.max())/2
                early = indices[times <= midpoint]
                late = indices[times > midpoint]
                if not len(early) or not len(late):
                    raise ValueError(f'{name}: cannot estimate a temporal derivative from identical timestamps')
                interval = float(frame.loc[late, 'ts'].mean()-frame.loc[early, 'ts'].mean())
                if interval <= 0:
                    raise ValueError('Nonpositive observed temporal separation')
                temporal_grid = (self.density(coordinates[late])-self.density(coordinates[early]))/interval
                scheme = 'within_single_window_secant'
                reference = dict(early_flows=len(early), late_flows=len(late), midpoint=float(midpoint))
            points = (coordinates[current]*bins-.5).T
            cells = np.minimum((coordinates[current]*bins).astype(int), bins-1)
            key = tuple(cells.T)
            def sample(array):
                if self.sampling == 'linear':
                    return map_coordinates(array, points, order=1, mode='nearest', prefilter=False)
                return array[key]
            gradient = np.gradient(density, 1/bins, edge_order=2)
            grad_x = np.column_stack([sample(gradient[a]) for a in (0, 1)])
            grad_v = np.column_stack([sample(gradient[a]) for a in (2, 3)])
            time_scale = dt if self.time_mode == 'window' else 1.
            parts[current, 0] = sample(temporal_grid)
            parts[current, 1] = (coordinates[current, 2:]*grad_x).sum(axis=1)/time_scale
            parts[current, 2] = (acceleration[current]*grad_v).sum(axis=1)
            self.derivative_scheme[current] = scheme
            self.temporal_interval[current] = interval
            self.boundary_diagnostics.append(dict(segment=str(name),flows=len(current),scheme=scheme,
                interval_seconds=interval,**reference))
        np.testing.assert_array_equal(parts[old_valid], old_values)
        if not np.isfinite(parts).all():
            raise ValueError('Some flows still have undefined equation terms')
        return parts, window_ids
