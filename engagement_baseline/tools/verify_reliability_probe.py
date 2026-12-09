"""Verify OOF diagnostics from saved coefficients; no refitting or model replay."""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.model_selection import GroupKFold

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'research/2026-12-01_分组CV可靠性增量诊断'


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def main():
    a=json.loads((OUT/'analysis.json').read_bytes());cfg=a['config'];checks={}
    def check(name,value):
        assert value,name
        checks[name]=True
    for path,h in a['source_sha256'].items():check('source:'+path,hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==h)
    source=read(ROOT/cfg['input']);oof=read(OUT/'OOF逐例专家选择.csv');traces=json.loads((OUT/'fold_models.json').read_bytes())
    check('record_count_unique',len(source)==len(oof)==2044 and len({(r['selection'],r['seed'],r['sample_id']) for r in oof})==2044)
    byid={(r['selection'],r['seed'],r['sample_id']):r for r in oof}
    protocol=[r for r in read(ROOT/'data/protocols/data_evaluation_protocol_v1/cmose_group_disjoint.csv') if r['split']=='validation']
    groups=np.array([r['component_id'] for r in protocol]);mapping={}
    for f,(_,test) in enumerate(GroupKFold(5).split(np.zeros((1870,1)),groups=groups)):
        for g in groups[test]:mapping[g]=f
    folds=read(OUT/'全验证样本固定折.csv')
    check('full_cohort_label_free_mapping',len(mapping)==259 and len(folds)==1870 and all(int(r['fold'])==mapping[r['component_id']] for r in folds))
    check('feature_allowlist',cfg['base_features']==['logit_average_I_correct_probability','I_low_direction'] and cfg['extra_features']==['max_four_probability_gap','four_entropy_OF_minus_I','valid_frame_fraction'])
    maxdiff=0.;fitcount=0;measured={}
    for selection in ('best','final'):
        selected=[r for r in source if r['selection']==selection];n=len(selected);y=np.array([int(r['I_correct']) for r in selected]);target4=np.array([int(r['target']) for r in selected]);avg=np.array([int(r['average_picks_I']) for r in selected])
        check(selection+':target_definition',all(bool(int(r['I_correct']))==((r['direction']=='I_low_OF_high')==(int(r['target'])<2)) for r in selected))
        q=np.clip(.5+np.array([float(r['binary_confidence_gap']) for r in selected])/2,cfg['probability_clip'],1-cfg['probability_clip'])
        base=np.column_stack((np.log(q/(1-q)),[int(r['direction']=='I_low_OF_high') for r in selected]))
        expanded=np.column_stack((base,[[float(r[k]) for k in ('max_four_probability_gap','four_entropy_OF_minus_I','valid_frame_fraction')] for r in selected]))
        predictions={'average':q};choices={'average':avg}
        for method,x in [('base',base),('expanded',expanded)]:
            prediction=np.full(n,np.nan);seen=np.zeros(n,dtype=int)
            for t in traces[selection][method]:
                fitcount+=1;train=np.array(t['train_indices']);test=np.array(t['test_indices']);fold=t['fold']
                expected_test=np.array([i for i,r in enumerate(selected) if mapping[r['component_id']]==fold]);expected_train=np.array([i for i,r in enumerate(selected) if mapping[r['component_id']]!=fold])
                prefix=f'{selection}/{method}/{fold}'
                check(prefix+':exact_split',np.array_equal(train,expected_train) and np.array_equal(test,expected_test))
                check(prefix+':disjoint_groups',not ({selected[i]['component_id'] for i in train}&{selected[i]['component_id'] for i in test}))
                check(prefix+':disjoint_samples_all_seeds',not ({selected[i]['sample_id'] for i in train}&{selected[i]['sample_id'] for i in test}))
                check(prefix+':training_only_mean',t['scaler_samples']==len(train) and np.allclose(t['scaler_mean'],x[train].mean(0),atol=1e-12,rtol=0))
                scale=x[train].std(0,ddof=0);scale[scale==0]=1
                check(prefix+':training_only_scale',np.allclose(t['scaler_scale'],scale,atol=1e-12,rtol=0))
                p=expit(((x[test]-np.array(t['scaler_mean']))/np.array(t['scaler_scale'])) @ np.array(t['coefficient']) + t['intercept'])
                prediction[test]=p;seen[test]+=1
                check(prefix+':iterations',max(t['iterations'])<cfg['max_iter'])
            check(selection+'/'+method+':one_oof_per_row',np.all(seen==1) and np.isfinite(prediction).all())
            predictions[method]=prediction;choices[method]=np.where(prediction==.5,avg,prediction>.5).astype(int)
        for j,r in enumerate(selected):
            ref=byid[(r['selection'],r['seed'],r['sample_id'])]
            check(f'identity/{selection}/{j}',all(r[k]==ref[k] for k in ('selection','seed','sample_id','component_id','target','I_correct','label_boundary')) and int(ref['fold'])==mapping[r['component_id']])
            for method,p in predictions.items():
                delta=abs(float(ref[method+'_I_correct_probability'])-p[j]);maxdiff=max(maxdiff,delta)
                assert delta<1e-12
                assert int(ref[method+'_pick_I'])==choices[method][j]
                assert int(ref[method+'_choice_correct'])==int(choices[method][j]==y[j])
        for seed in ('all','42','43','44'):
            mask=np.array([seed=='all' or r['seed']==seed for r in selected]);measured[(selection,seed)]={}
            for method,p in predictions.items():
                correct=choices[method][mask]==y[mask];original=avg[mask]==y[mask];hd=target4[mask]==0
                loss=float(-(y[mask]*np.log(p[mask])+(1-y[mask])*np.log1p(-p[mask])).mean())
                saved=next(r for r in a['tables'] if r['selection']==selection and r['seed']==seed and r['method']==method)
                check(f'metrics/{selection}/{seed}/{method}',abs(loss-saved['log_loss'])<1e-12 and int(correct.sum())==saved['choice_correct'] and int(correct[hd].sum()-original[hd].sum())==saved['HD_net_over_average'])
                measured[(selection,seed)][method]=loss
    check('exactly20fits_no_final_fit',fitcount==a['fitted_models']==20 and a['final_all_validation_fit'] is False)
    negative=0
    for r in a['primary']:
        m=measured[(r['selection'],r['seed'])];difference=m['expanded']-m['base']
        assert abs(difference-r['expanded_minus_base_log_loss'])<1e-12
        if r['seed']!='all':negative+=int(difference<0)
    check('primary_consistency_preserved',negative==a['increment_negative_cells'] and a['consistent_increment_all_six']==(negative==6))
    result=dict(status='passed',checks=len(checks),folds_and_train_only_scalers_verified=True,same_sample_all_seeds_heldout=True,
        original_I_correct_targets_verified=True,all2044_OOF_probabilities_and_choices_verified=True,max_probability_replay_difference=maxdiff,
        all_primary_log_losses_and_choice_HD_counts_verified=True,exact_fit_count=20,no_refitting_in_verifier=True,
        no_final_gate_or_engagement_training=True,source_hashes_verified=True,
        outputs_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.iterdir() if p.is_file() and p.name!='verification.json'})
    (OUT/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='outputs_sha256'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
