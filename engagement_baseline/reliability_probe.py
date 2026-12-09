"""Small grouped reliability probes; no engagement/gating deployment model."""
import json
import warnings
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parent
CONFIG=ROOT/'configs/cmose_reliability_probe_diagnostic_v1.json'


def config():return json.loads(CONFIG.read_bytes())


def average_probability(rows):
    gap=np.array([float(r['binary_confidence_gap']) for r in rows])
    if not np.isfinite(gap).all() or (np.abs(gap)>.5+1e-12).any():raise ValueError('Invalid binary confidence gap')
    eps=config()['probability_clip']
    return np.clip(.5+gap/2,eps,1-eps)


def features(rows,expanded):
    q=average_probability(rows);direction=[]
    for r in rows:
        if r['direction'] not in ('I_low_OF_high','OF_low_I_high'):raise ValueError('Only actual binary conflicts allowed')
        direction.append(int(r['direction']=='I_low_OF_high'))
    x=np.column_stack((np.log(q/(1-q)),direction))
    if expanded:
        extra=np.array([[float(r[k]) for k in ('max_four_probability_gap','four_entropy_OF_minus_I','valid_frame_fraction')] for r in rows])
        if not np.isfinite(extra).all() or ((extra[:,2]<0)|(extra[:,2]>1)).any():raise ValueError('Invalid observable reliability features')
        x=np.column_stack((x,extra))
    if not np.isfinite(x).all():raise ValueError('Nonfinite features')
    return x


def fold_map(protocol):
    cfg=config();groups=np.array([r['component_id'] for r in protocol]);ids=[r['sample_id'] for r in protocol]
    if len(set(ids))!=len(ids) or len(set(groups))<cfg['folds']:raise ValueError('Unique full-cohort IDs and enough groups required')
    mapping={}
    for fold,(_,test) in enumerate(GroupKFold(cfg['folds']).split(np.zeros((len(protocol),1)),groups=groups)):
        for g in groups[test]:
            if g in mapping and mapping[g]!=fold:raise ValueError('Group overlaps folds')
            mapping[g]=fold
    if set(mapping)!=set(groups):raise ValueError('Incomplete group folds')
    return mapping


def replay(trace,x):
    standardized=(np.asarray(x)-np.array(trace['scaler_mean']))/np.array(trace['scaler_scale'])
    return expit(standardized @ np.array(trace['coefficient']) + trace['intercept'])


def cross_fit(rows,mapping,expanded):
    cfg=config();x=features(rows,expanded);y=np.array([int(r['I_correct']) for r in rows])
    if not np.isin(y,[0,1]).all():raise ValueError('Invalid correctness targets')
    assigned=np.array([mapping[r['component_id']] for r in rows]);prediction=np.full(len(rows),np.nan);coverage=np.zeros(len(rows),dtype=int);trace=[]
    for fold in range(cfg['folds']):
        train=np.flatnonzero(assigned!=fold);test=np.flatnonzero(assigned==fold)
        if not len(test) or len(set(y[train]))!=2:raise ValueError('Invalid fixed fold support; no automatic re-split')
        train_groups={rows[i]['component_id'] for i in train};test_groups={rows[i]['component_id'] for i in test}
        train_ids={rows[i]['sample_id'] for i in train};test_ids={rows[i]['sample_id'] for i in test}
        if train_groups & test_groups or train_ids & test_ids:raise ValueError('Sample/group leakage')
        estimator=make_pipeline(StandardScaler(),LogisticRegression(C=cfg['C'],class_weight=None,solver=cfg['solver'],
            max_iter=cfg['max_iter'],random_state=cfg['random_state'],tol=1e-4))
        with warnings.catch_warnings():
            warnings.simplefilter('error',ConvergenceWarning);estimator.fit(x[train],y[train])
        scaler=estimator.named_steps['standardscaler'];model=estimator.named_steps['logisticregression']
        p=estimator.predict_proba(x[test])[:,1];prediction[test]=p;coverage[test]+=1
        record=dict(fold=fold,expanded=expanded,train_indices=train.tolist(),test_indices=test.tolist(),
            train_groups=sorted(train_groups),heldout_groups=sorted(test_groups),train_unique_ids=len(train_ids),heldout_unique_ids=len(test_ids),
            train_target_counts=np.bincount(y[train],minlength=2).tolist(),heldout_target_counts=np.bincount(y[test],minlength=2).tolist(),
            scaler_samples=int(scaler.n_samples_seen_),scaler_mean=scaler.mean_.tolist(),scaler_scale=scaler.scale_.tolist(),
            coefficient=model.coef_[0].tolist(),intercept=float(model.intercept_[0]),iterations=model.n_iter_.tolist())
        if not np.allclose(replay(record,x[test]),p,atol=1e-14,rtol=0):raise ValueError('Independent fold parameter replay differs')
        if not np.allclose(scaler.mean_,x[train].mean(0),atol=1e-14,rtol=0):raise ValueError('Scaler fit includes heldout values')
        trace.append(record)
    if not np.all(coverage==1) or not np.isfinite(prediction).all():raise ValueError('Incomplete/excess OOF coverage')
    return prediction,trace


def choose(probability,average_choice):
    p=np.asarray(probability,dtype=float);a=np.asarray(average_choice,dtype=int)
    if p.shape!=a.shape or not np.isfinite(p).all() or ((p<0)|(p>1)).any():raise ValueError('Invalid expert correctness probabilities')
    return np.where(p==.5,a,(p>.5).astype(int))


def summarize(target,probability,choice,average_choice,engagement_target):
    y=np.asarray(target,dtype=int);p=np.asarray(probability,dtype=float);choice=np.asarray(choice,dtype=int);avg=np.asarray(average_choice,dtype=int)
    correct=choice==y;original=avg==y;hd=np.asarray(engagement_target)==0
    return dict(n=len(y),I_correct=int(y.sum()),OF_correct=int((1-y).sum()),
        log_loss=float(log_loss(y,p,labels=[0,1])),auc=float(roc_auc_score(y,p)) if len(set(y))==2 else None,
        choice_accuracy=float(correct.mean()),choice_correct=int(correct.sum()),choice_wrong=int((~correct).sum()),
        gains_over_average=int((correct & ~original).sum()),losses_over_average=int((~correct & original).sum()),
        net_over_average=int(correct.sum()-original.sum()),HD_n=int(hd.sum()),HD_choice_correct=int(correct[hd].sum()),
        HD_net_over_average=int(correct[hd].sum()-original[hd].sum()))
