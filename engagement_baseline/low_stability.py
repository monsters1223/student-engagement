"""Predeclared prediction-only controls. Never fits a deployment threshold."""
import numpy as np
from sklearn.metrics import precision_recall_curve

from cmose_low_engagement import fuse, probabilities, score

SEEDS=(42,43,44)
PARTNER={42:43,43:44,44:42}
QUALITY=('lt10','10to50','50to90','90to100')


def operating_points(target, probability):
    y=np.asarray(target,dtype=int);p=np.asarray(probability,dtype=float)
    empty={k:None for k in ('R_at_P_0.7','R_at_P_0.8','P_at_R_0.5')}
    if not len(y) or len(set(y))<2:return empty
    if y.shape!=p.shape or not np.isfinite(p).all() or not np.isin(y,[0,1]).all():raise ValueError('Invalid binary predictions')
    precision,recall,threshold=precision_recall_curve(y,p,drop_intermediate=False)
    points=[dict(precision=float(a),recall=float(b),threshold=float(t)) for a,b,t in zip(precision[:-1],recall[:-1],threshold)]
    result={}
    for q in (.7,.8):
        feasible=[r for r in points if r['precision']>=q]
        result[f'R_at_P_{q}']=max(feasible,key=lambda r:(r['recall'],r['precision'],r['threshold'])) if feasible else None
    feasible=[r for r in points if r['recall']>=.5]
    result['P_at_R_0.5']=max(feasible,key=lambda r:(r['precision'],r['recall'],r['threshold'])) if feasible else None
    return result


def curve(records):
    y=[int(r['target']<2) for r in records];p=[float(probabilities(r)[:2].sum()) for r in records]
    precision,recall,t=precision_recall_curve(y,p,drop_intermediate=False)
    return dict(precision=precision.tolist(),recall=recall.tolist(),thresholds=t.tolist(),operating_points=operating_points(y,p))


def quality_bin(value):
    if not np.isfinite(value) or not 0<=value<=1:raise ValueError('Invalid original-frame coverage')
    return 'lt10' if value<.1 else '10to50' if value<.5 else '50to90' if value<.9 else '90to100'


def final_predictions(epochs,expected_epochs=30):
    if len(epochs)!=expected_epochs:raise ValueError('Incomplete fixed-final predictions')
    return epochs[-1]


def stability_conditions(deltas,ensemble_wins):
    if set(deltas)!=set(SEEDS) or set(ensemble_wins)!=set(SEEDS):raise ValueError('All three seeds required')
    return dict(ap_positive_all_three=all(deltas[s]['ap']>0 for s in SEEDS),
        mean_ap_gain_at_least_2pp=float(np.mean([deltas[s]['ap'] for s in SEEDS]))>=.02-1e-12,
        mean_f1_gain_at_least_2pp=float(np.mean([deltas[s]['f1'] for s in SEEDS]))>=.02-1e-12,
        hd_no_seed_loses_more_than_one=all(deltas[s]['hd_count']>=-1 for s in SEEDS),
        cross_above_all_ens2_at_least_two=sum(ensemble_wins.values())>=2)


def ensemble_control(best):
    result={}
    for s,t in PARTNER.items():
        pred=dict(cross=fuse(best[s]['i3d'],best[s]['openface']),
            i3d_ens2=fuse(best[s]['i3d'],best[t]['i3d']),
            of_ens2=fuse(best[s]['openface'],best[t]['openface']),
            m0_ens2=fuse(best[s]['coupled'],best[t]['coupled']))
        scores={k:score(v) for k,v in pred.items()}
        result[s]=dict(partner=t,metrics=scores,cross_ap_above_all=scores['cross']['low']['ap']>max(scores[k]['low']['ap'] for k in ('i3d_ens2','of_ens2','m0_ens2')))
    return result


def stratified(records,quality):
    result={}
    for group in QUALITY:
        selected=[r for r in records if quality_bin(float(quality[r['sample_id']]['valid_frame_fraction']))==group]
        result[group]=score(selected) if selected else None
    for available in (True,False):
        selected=[r for r in records if (quality[r['sample_id']]['i3d_available']=='True')==available]
        result['i3d_available' if available else 'i3d_missing']=score(selected) if selected else None
    return result
