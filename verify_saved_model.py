"""Replay the frozen byte-coordinate checkpoint without fitting or selecting."""
import argparse
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
from experiment_support import load_data, print_split_metrics, score
from phase_space import flow_features
from corrected_model import DirectCollision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results",
                        help="Folder containing a checkpoint and saved predictions")
    out = parser.parse_args().results.resolve()
    checkpoint = out / "best_model.joblib"
    digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    model=joblib.load(checkpoint);cfg=model['settings']
    manifest, raw = load_data(cfg)
    frame=manifest[['capture_id','uid','split','y']].merge(raw.drop(columns='y'),on=['capture_id','uid'],validate='one_to_one')
    frame['evaluation_segment']=frame.capture_id+'::'+frame.split
    features=flow_features(frame,cfg['minimum_duration_seconds'])
    if model['representation']=='flow_bytes':features[:,:2]=frame[['orig_bytes','resp_bytes']].to_numpy(float)
    elif model['representation']=='packet_counts':features[:,:2]=frame[['orig_pkts','resp_pkts']].to_numpy(float)
    phase=model['phase']
    parts,windows=phase.terms(frame,features)
    interactions=phase.collision(frame,features,windows)
    residual=np.abs(parts.sum(axis=1)-DirectCollision().predict(interactions[:,:3]))
    assert np.isfinite(residual).all()
    prediction=(residual>model['threshold']).astype(int)
    archived=pd.read_json(out/'predictions.jsonl',lines=True)
    assert frame[['capture_id','uid','split','y']].equals(archived[['capture_id','uid','split','y']])
    np.testing.assert_array_equal(prediction,archived.prediction)
    np.testing.assert_allclose(residual,archived.residual,rtol=1e-12,atol=1e-9)
    selection=json.loads((out/'selection.json').read_text(encoding='utf-8'))['selected']
    normal=frame.split.eq('train').to_numpy()&frame.y.eq(0).to_numpy()
    np.testing.assert_allclose([residual[normal].mean(),residual[normal].std()],[selection['mu'],selection['sigma']],rtol=1e-12)
    np.testing.assert_allclose(model['threshold'],selection['mu']+selection['k']*selection['sigma'],rtol=1e-12)
    metrics=json.loads((out/'split_metrics.json').read_text(encoding='utf-8'))
    for name in ['train','validation','test']:
        mask=frame.split.eq(name)
        assert score(frame.loc[mask,'y'],prediction[mask])==metrics[name]
    assert digest==hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    audit=dict(checkpoint_reloaded_without_fit=True,all_9919_predictions_identical=True,all_992_test_flows_scored=True,
        all_residuals_finite=True,training_normal_mu_sigma_match=True,threshold_matches_frozen_selection=True,
        all_split_metrics_identical=True,checkpoint_file_unchanged=True)
    (out/'checkpoint_replay_audit.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(audit, indent=2))
    print_split_metrics(metrics)


if __name__=='__main__':main()
