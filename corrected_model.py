"""Document-oriented alternative: direct independent collision and complete preprocessing offset.

The document leaves aggregation and units unspecified. The choices below are
explicit implementation assumptions, not a proof of the physical analogy.
"""
import numpy as np
from phase_space import flow_features
from phase_space_refined import RefinedPhaseSpace


class DirectCollision:
    """Equal nonnegative aggregation; never fitted against equation derivatives."""
    def predict(self, association):
        association = np.asarray(association, dtype=float)
        if association.ndim != 2 or association.shape[1] != 3:
            raise ValueError('Expected per-flow similarity, concentration and local MI')
        return association.mean(axis=1)


class CorrectedPhaseSpace(RefinedPhaseSpace):
    def transform(self, features):
        logged = np.log1p(features)
        normalized = (logged-self.lower)/self.scale
        clipped = np.clip(normalized,0,1)
        # Document section 2.3.3 includes BOTH standardization and truncation.
        # Use differences in dimensionless log coordinates, expressed per second.
        # This explicit convention is not a physical acceleration measurement.
        standardization = normalized[:,2:]-logged[:,2:]
        truncation = clipped[:,2:]-normalized[:,2:]
        acceleration=(standardization+truncation)/self.config['window_seconds']
        return clipped,acceleration

    def collision(self,frame,features,window_ids):
        # Retain leave-one-out similarity and destination-repeat concentration.
        output=super().collision(frame,features,window_ids)
        coordinates,_=self.transform(features)
        bins=self.config['bins_per_dimension']
        for _,group in frame.groupby('evaluation_segment',sort=True):
            indices=group.index.to_numpy()
            for window in np.unique(window_ids[indices]):
                current=indices[window_ids[indices]==window]
                count=len(current)
                if count<2:
                    output[current,2]=0
                    continue
                # A flow's pointwise contribution to I(X_orig;X_resp), rather
                # than assigning the same window-average MI to every flow.
                cells=np.minimum((coordinates[current,:2]*bins).astype(int),bins-1)
                counts=np.zeros((bins,bins),dtype=float)
                np.add.at(counts,(cells[:,0],cells[:,1]),1)
                joint=counts/count
                px,py=joint.sum(axis=1),joint.sum(axis=0)
                ratio=joint[cells[:,0],cells[:,1]]/(px[cells[:,0]]*py[cells[:,1]])
                # Positive PMI / log(N) is a bounded local association proxy;
                # negative contributions are not counted as collision strength.
                output[current,2]=np.clip(np.log(ratio)/np.log(count),0,1)
        output[:,3]=DirectCollision().predict(output[:,:3])
        return output


def compute(frame,config,representation):
    name,mode,sampling,margin=representation.split('|')
    features=flow_features(frame,config['minimum_duration_seconds'],name)
    normal=frame.split.eq('train') & frame.y.eq(0)
    phase=CorrectedPhaseSpace(config,mode,sampling,float(margin)).fit(features[normal])
    parts,windows=phase.terms(frame,features)
    interactions=phase.collision(frame,features,windows)
    residual=np.abs(parts.sum(axis=1)-interactions[:,3])
    return phase,parts,interactions,windows,residual
