"""Conditional versus fixed-training-reference phase-space density.

Fixed reference preserves differences in window population. The interpretation is
an intensity relative to a training reference, not a per-window probability PDF.
"""
from complete_boundary_model import CompleteBoundaryPhaseSpace


class ReferenceDensityPhaseSpace(CompleteBoundaryPhaseSpace):
    def density(self,coordinates):
        density=super().density(coordinates)
        if self.config['density_normalization']=='conditional':return density
        return density*len(coordinates)/self.config['density_reference_count']
