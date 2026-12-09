"""Prediction-only crossed failure axes and unfitted observable-signal screen."""
import csv
import hashlib
import io
import json
import math
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from cmose_low_engagement import probabilities
from cmose_training_io import write_csv,save_json_atomic

SOURCE=ROOT/'results/colab_low_stability_v1/cmose_low_stability_controls_v1.zip'
OUT=ROOT/'research/2026-11-30_失败交叉分解'
SEEDS=(42,43,44)
SIGNALS=('binary_confidence_gap','max_four_probability_gap','four_entropy_OF_minus_I','negative_OF_coverage')


def readcsv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def low(p):return float(p[:2].sum())


def entropy(p):return float(-(p[p>0]*np.log(p[p>0])).sum())


def prediction_state(i,o):
    return 'I_low_OF_high' if i and not o else 'OF_low_I_high' if o and not i else 'both_low' if i else 'both_high'


def relation(y,m,a):
    return 'added_FN' if y and m and not a else 'rescued_FN' if y and a and not m else 'added_FP' if not y and a and not m else 'removed_FP' if not y and m and not a else 'both_correct' if m==y and a==y else 'both_wrong'


def failure_type(y,i,o,a):
    if a==y:return 'no_fusion_binary_error'
    if y:return 'A_single_low_lost' if i!=o else 'B_both_high_missed'
    return 'conflict_false_positive' if i!=o else 'both_low_false_positive'


def exact_p(wins,losses):
    n=wins+losses
    return min(1.,2*sum(math.comb(n,k) for k in range(min(wins,losses)+1))/2**n) if n else 1.


def point_f1(y,p):
    pred=p>=.5;tp=np.sum(y & pred);den=np.sum(y)+np.sum(pred)
    return float(2*tp/den) if den else 0.


def main():
    OUT.mkdir(exist_ok=True)
    digest=hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    verified=json.loads((SOURCE.parent/'verification.json').read_bytes())
    assert verified['status']=='passed' and digest==verified['archive_sha256']
    protocol_path=ROOT/'data/protocols/data_evaluation_protocol_v1/cmose_group_disjoint.csv'
    protocol=[r for r in readcsv(protocol_path) if r['split']=='validation'];ids=[r['sample_id'] for r in protocol]
    assert len(ids)==len(set(ids))==1870
    group={r['sample_id']:r['component_id'] for r in protocol};y=np.array([int(r['label_id'])<2 for r in protocol])
    boundary_path=ROOT/'research/2026-11-30_低参与边界核查/validation_boundary_cases.csv'
    quality_path=ROOT/'data/low_stability_v1/quality.csv'
    boundary={r['sample_id']:r for r in readcsv(boundary_path)};quality={r['sample_id']:r for r in readcsv(quality_path)}
    data={};summary=json.loads((SOURCE.parent/'stability.json').read_bytes())
    with zipfile.ZipFile(SOURCE) as outer:
        for seed in SEEDS:
            data[seed]={'best':{},'final':{}}
            with zipfile.ZipFile(io.BytesIO(outer.read(f'seed{seed}.zip'))) as inner:
                for model in ('coupled','i3d','openface'):
                    best=json.loads(inner.read(f'{model}/validation_predictions.json'))
                    epochs=json.loads(inner.read(f'{model}/predictions_by_epoch.json'))
                    assert len(epochs)==30
                    for selection,records in [('best',best),('final',epochs[-1])]:
                        assert [r['sample_id'] for r in records]==ids
                        assert [r['target'] for r in records]==[int(r['label_id']) for r in protocol]
                        data[seed][selection][model]=np.array([probabilities(r) for r in records])
                    del epochs
            for selection in ('best','final'):
                d=data[seed][selection];d['average']=(d['i3d']+d['openface'])/2
    rows=[];conflicts=[]
    for seed in SEEDS:
        for idx,sid in enumerate(ids):
            b=boundary[sid];q=quality[sid];r=dict(seed=seed,sample_id=sid,component_id=group[sid],target=int(protocol[idx]['label_id']),
                four_class_support=b['four_class_support'],published_binary_group_support=b['binary_support'],label_boundary=b['binary_state'],
                HD_unique_top=b['four_class_is_unique_top'],valid_frame_fraction=q['valid_frame_fraction'],
                valid_frames=q['valid_frames'],total_frames=q['total_frames'],notes=b['notes'])
            for selection in ('best','final'):
                d=data[seed][selection];p={m:low(a[idx]) for m,a in d.items()};decision={m:v>=.5 for m,v in p.items()}
                for m,v in p.items():r[f'{selection}_{m}_p_low']=v
                r[f'{selection}_state']=prediction_state(decision['i3d'],decision['openface'])
                r[f'{selection}_failure']=failure_type(bool(y[idx]),decision['i3d'],decision['openface'],decision['average'])
                r[f'{selection}_relation']=relation(bool(y[idx]),decision['coupled'],decision['average'])
                r[f'{selection}_relative_correct_delta']=int(decision['average']==y[idx])-int(decision['coupled']==y[idx])
                if decision['i3d']!=decision['openface']:
                    pi,po=d['i3d'][idx],d['openface'][idx]
                    c=dict(seed=seed,selection=selection,sample_id=sid,component_id=group[sid],target=r['target'],direction=r[f'{selection}_state'],
                        I_correct=int(decision['i3d']==y[idx]),average_picks_I=int(decision['average']==decision['i3d']),
                        label_boundary=b['binary_state'],valid_frame_fraction=float(q['valid_frame_fraction']),
                        binary_confidence_gap=abs(p['i3d']-.5)-abs(p['openface']-.5),
                        max_four_probability_gap=float(pi.max()-po.max()),four_entropy_OF_minus_I=entropy(po)-entropy(pi),
                        negative_OF_coverage=-float(q['valid_frame_fraction']))
                    # With equal group probabilities, choosing the more binary-confident expert is exactly average's decision.
                    if c['binary_confidence_gap']!=0:assert (c['binary_confidence_gap']>0)==bool(c['average_picks_I'])
                    conflicts.append(c)
            r['checkpoint_relative_sensitive']=r['best_relative_correct_delta']!=r['final_relative_correct_delta']
            r['checkpoint_cross_decision_changed']=(r['best_average_p_low']>=.5)!=(r['final_average_p_low']>=.5)
            r['checkpoint_M0_decision_changed']=(r['best_coupled_p_low']>=.5)!=(r['final_coupled_p_low']>=.5)
            if r['best_relation']=='added_FN':
                r['added_FN_final_status']='cross_now_correct' if r['final_average_p_low']>=.5 else 'relative_loss_hidden_by_M0_now_missing' if r['final_coupled_p_low']<.5 else 'still_added_FN'
            else:r['added_FN_final_status']='not_best_added_FN'
            rows.append(r)
    hd=[r for r in rows if r['target']==0];changed44=[r for r in hd if r['seed']==44 and r['best_relation'] in ('added_FN','rescued_FN')]
    write_csv(OUT/'全部验证样本_三轴交叉表.csv',rows,list(rows[0]))
    write_csv(OUT/'HD45_三种子_交叉表.csv',hd,list(hd[0]))
    write_csv(OUT/'seed44_HD损失与挽回_checkpoint标签交叉.csv',changed44,list(changed44[0]))
    write_csv(OUT/'所有专家冲突_固定信号.csv',conflicts,list(conflicts[0]))
    signal_results=[]
    for selection in ('best','final'):
        for seed in SEEDS:
            for direction in ('all','I_low_OF_high','OF_low_I_high'):
                chosen=[r for r in conflicts if r['selection']==selection and r['seed']==seed and (direction=='all' or r['direction']==direction)]
                if not chosen:continue
                target=np.array([r['I_correct'] for r in chosen],dtype=bool);avg=np.array([r['average_picks_I'] for r in chosen],dtype=bool)
                for signal in SIGNALS:
                    score=np.array([r[signal] for r in chosen]);pick=np.where(score==0,avg,score>0)
                    usable_rule=signal!='negative_OF_coverage'
                    correct=pick==target;avgcorrect=avg==target;hdmask=np.array([r['target']==0 for r in chosen])
                    signal_results.append(dict(selection=selection,seed=seed,direction=direction,signal=signal,n=len(chosen),groups=len({r['component_id'] for r in chosen}),
                        I_wins=int(target.sum()),OF_wins=int((~target).sum()),auc=float(roc_auc_score(target,score)) if len(set(target))==2 else None,
                        average_choice_accuracy=float(avgcorrect.mean()),fixed_choice_accuracy=float(correct.mean()) if usable_rule else None,
                        fixed_minus_average_correct=int(correct.sum()-avgcorrect.sum()) if usable_rule else None,
                        fixed_choice_gain=int((correct & ~avgcorrect).sum()) if usable_rule else None,
                        fixed_choice_loss=int((~correct & avgcorrect).sum()) if usable_rule else None,
                        HD_choice_net=int(correct[hdmask].sum()-avgcorrect[hdmask].sum()) if usable_rule else None))
    write_csv(OUT/'固定信号区分性_无拟合.csv',signal_results,list(signal_results[0]))
    hd_summary={}
    for seed in SEEDS:
        chosen=[r for r in hd if r['seed']==seed];counts={}
        for selection in ('best','final'):
            m=sum(r[f'{selection}_coupled_p_low']>=.5 for r in chosen);a=sum(r[f'{selection}_average_p_low']>=.5 for r in chosen)
            win=sum(r[f'{selection}_relation']=='rescued_FN' for r in chosen);loss=sum(r[f'{selection}_relation']=='added_FN' for r in chosen)
            counts[selection]=dict(M0_correct=m,cross_correct=a,net=a-m,wins=win,losses=loss,exact_McNemar_p=exact_p(win,loss),
                added_FN_types=dict(Counter(r[f'{selection}_failure'] for r in chosen if r[f'{selection}_relation']=='added_FN')))
        counts['label_subgroups']={}
        for label_group in ('strict_majority','tie','opposite_majority','HD_unique_top'):
            subset=[r for r in chosen if r['HD_unique_top']=='True'] if label_group=='HD_unique_top' else [r for r in chosen if r['label_boundary']==label_group]
            counts['label_subgroups'][label_group]=dict(n=len(subset),**{f'{selection}_{model}':sum(r[f'{selection}_{model}_p_low']>=.5 for r in subset) for selection in ('best','final') for model in ('coupled','average')})
        counts['best_added_FN_checkpoint_status']=dict(Counter(r['added_FN_final_status'] for r in chosen if r['best_relation']=='added_FN'))
        hd_summary[seed]=counts
    # New conditional uncertainty check: one common group draw across all model seeds.
    names=sorted(set(group.values()));indices={g:np.array([j for j,s in enumerate(ids) if group[s]==g]) for g in names};assert len(names)==259
    probs={s:{m:data[s]['best'][m][:,:2].sum(1) for m in ('coupled','average')} for s in SEEDS}
    point={k:[] for k in ('ap','f1')}
    for s in SEEDS:
        point['ap'].append(average_precision_score(y,probs[s]['average'])-average_precision_score(y,probs[s]['coupled']))
        point['f1'].append(point_f1(y,probs[s]['average'])-point_f1(y,probs[s]['coupled']))
    rng=np.random.default_rng(20261130);draws=[];invalid=0
    for _ in range(2000):
        idx=np.concatenate([indices[names[i]] for i in rng.integers(0,len(names),len(names))]);truth=y[idx]
        if len(set(truth))<2:invalid+=1;continue
        ap=[];f1=[]
        for s in SEEDS:
            ap.append(average_precision_score(truth,probs[s]['average'][idx])-average_precision_score(truth,probs[s]['coupled'][idx]))
            f1.append(point_f1(truth,probs[s]['average'][idx])-point_f1(truth,probs[s]['coupled'][idx]))
        draws.append([float(np.mean(ap)),float(np.mean(f1))])
    boot=dict(method='Shared259 connected-group paired bootstrap; same draw for all3 fixed selected seeds',seed=20261130,requested_draws=2000,valid_draws=len(draws),invalid_draws=invalid,
        metrics={k:dict(point=float(np.mean(point[k])),conditional_percentile95=np.quantile(np.array(draws)[:,j],[.025,.975]).tolist()) for j,k in enumerate(('ap','f1'))},
        limitations=['Conditional on observed seeds and selected best checkpoints.','Does not correct selection/repeated validation use.','Groups are not students; residual person/session dependence may remain.','Not an independent confirmatory interval or full training-run hierarchy.'])
    assert abs(boot['metrics']['ap']['point']-summary['mean_ap_gain'])<1e-12
    assert abs(boot['metrics']['f1']['point']-summary['mean_f1_gain'])<1e-12
    result=dict(status='passed',scope='Existing verified predictions only; no fitted probe/gate, training, threshold tuning or test',archive_sha256=digest,
        rows=len(rows),HD_rows=len(hd),unique_HD=45,HD_summary=hd_summary,bootstrap=boot,unfitted_signal_screen=signal_results,
        unsupported_external_claims=['F1 gain is3.65pp, not3.67pp.','94->95 is +1 total or +1/3 per run;135 are not independent HD.','Nonsignificant McNemar does not establish equivalence.','Checkpoint sensitivity is not proof of selection noise.','No identifiable fixed score is not proof of intrinsic visual information insufficiency.'],
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (SOURCE,protocol_path,boundary_path,quality_path,Path(__file__))})
    save_json_atomic(OUT/'analysis.json',result)
    print(json.dumps(dict(status='passed',HD_summary=hd_summary,bootstrap=boot),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
