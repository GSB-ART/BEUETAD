"""Expand numerical hyperparameters; select on validation F1, never desired test metrics."""
import itertools,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

import argparse
import experiment_support as old

HERE = Path(__file__).resolve().parent

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "rerun_results",
                        help="Output directory for a new search (default: rerun_results)")
    out = parser.parse_args().output.resolve()
    if out == HERE / "results" or (HERE / "results") in out.parents:
        parser.error("Choose an output directory outside the archived results folder.")
    out.mkdir(parents=True, exist_ok=True)
    if (out/'audit.json').exists():
        print('Already completed:', out)
        metrics_path = out / 'split_metrics.json'
        if metrics_path.is_file():
            old.print_split_metrics(read(metrics_path))
        return
    base=read(HERE/'config/base_config.json')
    previous=read(HERE/'config/prior_selection.json')['selected'];baseline=previous['metrics']['validation']
    write(out/'protocol.json',dict(windows=[60,180,300],bins=[6,8,12],smoothing=[.5,.75,1.],k=[float(k) for k in np.arange(2.,8.001,.25)],
      model_configurations=27,total_candidates=675,model_definition='same normal-window-reference density, flow-bytes coordinates, four residual terms and complete boundaries',
      selection='Maximum validation binary F1; validation Accuracy breaks ties; deterministic enumeration final tie. No target Precision/Recall constraint.',
      final_test='Only a strictly better validation F1/Accuracy candidate is tested after selection is frozen. Otherwise retain prior model, do not re-score test.',
      historical_test_exposure=True))
    manifest, raw = old.load_data(base)
    dev=manifest[manifest.split!='test'][['capture_id','uid','split','y']].merge(raw.drop(columns='y'),on=['capture_id','uid'],validate='one_to_one')
    dev['evaluation_segment']=dev.capture_id+'::'+dev.split
    normal=dev.split.eq('train')&dev.y.eq(0);rows=[]
    for index,(window,bins,sigma) in enumerate(itertools.product([60,180,300],[6,8,12],[.5,.75,1.])):
        trial=out/f'trial-{index:02}';trial.mkdir(exist_ok=True)
        cfg=old.configuration(base,dev,'normal_window_reference',window);cfg.update(bins_per_dimension=bins,gaussian_sigma_bins=sigma)
        if (trial/'development.npz').exists():
            with np.load(trial/'development.npz') as a:residual=a['residual']
        else:
            phase,parts,windows,assoc,residual=old.compute(dev,cfg)
            joblib.dump(dict(phase=phase,settings=cfg),trial/'model.joblib')
            np.savez_compressed(trial/'development.npz',residual=residual,y=dev.y.to_numpy(),split=dev.split.to_numpy(dtype=str))
            write(trial/'config.json',cfg)
        mu,std=float(residual[normal].mean()),float(residual[normal].std())
        for k in np.arange(2.,8.001,.25):
            threshold=mu+float(k)*std
            m={s:old.score(dev.loc[dev.split==s,'y'],residual[dev.split==s]>threshold) for s in ['train','validation']}
            rows.append(dict(trial=index,window_seconds=window,bins_per_dimension=bins,gaussian_sigma_bins=sigma,k=float(k),mu=mu,sigma=std,threshold=threshold,metrics=m))
        best=max(rows[-25:],key=lambda r:(r['metrics']['validation']['f1'],r['metrics']['validation']['accuracy']))
        print('DEVELOPMENT',index,window,bins,sigma,json.dumps(best['metrics']['validation']),flush=True)
    assert len(rows)==675
    write(out/'all_675_combinations.json',rows)
    flat=[]
    for r in rows:
        item={k:v for k,v in r.items() if k!='metrics'}
        for s,m in r['metrics'].items():item.update({f'{s}_{k}':v for k,v in m.items()})
        flat.append(item)
    pd.DataFrame(flat).to_csv(out/'all_675_combinations.csv',index=False,encoding='utf-8-sig')
    best=max(rows,key=lambda r:(r['metrics']['validation']['f1'],r['metrics']['validation']['accuracy']))
    b=best['metrics']['validation'];improved=(b['f1'],b['accuracy'])>(baseline['f1'],baseline['accuracy'])
    selected=dict(selected=best,previous_validation=baseline,validation_improved=improved,test_used_for_selection=False,precision_lowering_constraint=False)
    write(out/'selection.json',selected);frozen=sha(out/'selection.json')
    result=None
    if improved:
        cfg=read(out/f"trial-{best['trial']:02}"/'config.json')
        full=manifest[['capture_id','uid','split','y']].merge(raw.drop(columns='y'),on=['capture_id','uid'],validate='one_to_one');full['evaluation_segment']=full.capture_id+'::'+full.split
        features=old.flow_features(full,cfg['minimum_duration_seconds']);features[:,:2]=full[['orig_bytes','resp_bytes']].to_numpy(float)
        saved=joblib.load(out/f"trial-{best['trial']:02}"/'model.joblib');phase=saved['phase']
        parts,windows=phase.terms(full,features);assoc=phase.collision(full,features,windows)
        residual=np.abs(parts.sum(axis=1)-old.DirectCollision().predict(assoc[:,:3]));assert np.isfinite(residual).all()
        with np.load(out/f"trial-{best['trial']:02}"/'development.npz') as cached:np.testing.assert_array_equal(residual[:len(dev)],cached['residual'])
        pred=(residual>best['threshold']).astype(int)
        result={s:old.score(full.loc[full.split==s,'y'],pred[full.split==s]) for s in ['train','validation','test']}
        assert result['validation']==b and result['test']['flows']==992
        detail=full[['capture_id','uid','split','y']].copy();detail['residual']=residual;detail['prediction']=pred
        detail.to_json(out/'predictions.jsonl',orient='records',lines=True,force_ascii=False,double_precision=15)
        write(out/'split_metrics.json',result)
        joblib.dump(dict(**saved,k=best['k'],threshold=best['threshold'],representation='flow_bytes'),out/'best_model.joblib')
        from sklearn.metrics import accuracy_score,f1_score,precision_score,recall_score
        for s in result:
            mask=full.split==s
            for key,fn in [('accuracy',accuracy_score),('f1',f1_score),('precision',precision_score),('recall',recall_score)]:np.testing.assert_allclose(fn(full.loc[mask,'y'],pred[mask]),result[s][key],atol=1e-12)
    assert sha(out/'selection.json')==frozen
    write(out/'audit.json',dict(validation_only_selection=True,target_precision_constraint=False,all675_preserved=True,selection_unchanged_after_test=True,new_test_evaluated=improved))
    lines=['# 玻尔兹曼数值超参扩大搜索','',
      '固定模型定义、特征和四项残差结构；27组窗口/分箱/平滑配置 × 25个阈值系数，共675组。仅用验证F1选择，Accuracy作并列规则，没有把Precision低于100%作为条件。历史测试数据已被查看，此轮不是新的独立外部确认。','',
      f"新候选最优：窗口{best['window_seconds']}秒、B={best['bins_per_dimension']}、平滑{best['gaussian_sigma_bins']}、k={best['k']}。",'',
      '| 版本/数据 | Accuracy | F1 | Recall | Precision | FP | FN |','|---|---:|---:|---:|---:|---:|---:|']
    compare=[('原配置/验证',baseline),('新候选/验证',b)]
    if result:compare+=[('原配置/测试',read(HERE/'config/prior_metrics.json')['test']),('新候选/测试',result['test'])]
    for label,m in compare:lines.append(f"| {label} | {m['accuracy']:.2%} | {m['f1']:.2%} | {m['recall']:.2%} | {m['precision']:.2%} | {m['fp']} | {m['fn']} |")
    if not improved:lines+=['','验证结果未超过原配置，保留此前最终模型，没有新增测试评分；不能通过单独要求Precision下降来称另一组为最优。']
    lines+=['','本轮为独立候选对照，不自动覆盖此前最终采用表或模型。所有675组训练/验证结果、27套拟合状态、最优选择及实际评价均已保留。']
    (out/'扩大搜索报告.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('DONE validation_improved=',improved,flush=True)
    if result is not None:
        old.print_split_metrics(result)

if __name__=='__main__':main()
