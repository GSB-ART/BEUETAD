"""Continuous phase-space coordinates with room for both normal-range tails."""
import numpy as np
from corrected_model import CorrectedPhaseSpace
from phase_space import flow_features


class TailPreservingPhaseSpace(CorrectedPhaseSpace):
    def transform(self,features):
        logged=np.log1p(features)
        z=(logged-self.lower)/self.scale
        # z=0 -> 0.25 and z=1 -> 0.75: allocate one quarter of the
        # coordinate domain to each tail, without a hard clipping operation.
        # Equivalent to 0.5 + atan((z-0.5)/0.5)/pi; scale fixed by this convention.
        coordinates=.5+np.arctan(2*(z-.5))/np.pi
        # Preserve the previous full preprocessing-offset convention, now
        # using the smooth mapping offset rather than a clipping offset.
        standardization=z[:,2:]-logged[:,2:]
        mapping=coordinates[:,2:]-z[:,2:]
        acceleration=(standardization+mapping)/self.config['window_seconds']
        return coordinates,acceleration


def compute(frame,config,representation):
    name,mode,sampling,margin=representation.split('|')
    features=flow_features(frame,config['minimum_duration_seconds'],name)
    normal=frame.split.eq('train')&frame.y.eq(0)
    phase=TailPreservingPhaseSpace(config,mode,sampling,float(margin)).fit(features[normal])
    parts,windows=phase.terms(frame,features)
    interactions=phase.collision(frame,features,windows)
    residual=np.abs(parts.sum(axis=1)-interactions[:,3])
    return phase,parts,interactions,windows,residual
