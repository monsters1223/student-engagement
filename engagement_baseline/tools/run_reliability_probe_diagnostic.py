"""Run exactly20 grouped logistic diagnostic fits from frozen conflict records."""
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
import sklearn

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from cmose_training_io import save_json_atomic,write_csv
from reliability_probe import CONFIG,config,average_probability,features,fold_map,cross_fit,choose,summarize

OUT=ROOT/'research/2026-12-01_分组CV可靠性增量诊断'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def run():
    cfg=config();source=ROOT/cfg['input'];previous=source.parent/'verification.json'
    verified=json.loads(previous.read_bytes())
    assert verified['status']=='passed' and sha(source)==verified['outputs_sha256'][source.name]
    protocol_path=ROOT/'data/protocols/data_evaluation_protocol_v1/cmose_group_disjoint.csv'
    protocol=[r for r in read(protocol_path) if r['split']=='validation'];assert len(protocol)==1870
    frozen=json.loads(protocol_path.with_name('frozen.json').read_bytes());assert sha(protocol_path)==frozen['outputs'][protocol_path.name]
    known={r['sample_id']:r for r in protocol};rows=read(source)
    boundary_path=ROOT/'research/2026-11-30_低参与边界核查/validation_boundary_cases.csv'
    boundary={r['sample_id']:r for r in read(boundary_path)}
    assert len(rows)==2044 and len({(r['selection'],r['seed'],r['sample_id']) for r in rows})==2044
    for r in rows:
        expected=known[r['sample_id']]
        assert r['component_id']==expected['component_id'] and r['target']==expected['label_id']
        assert r['selection'] in cfg['selections'] and int(r['seed']) in cfg['seeds']
        assert r['label_boundary']==boundary[r['sample_id']]['binary_state']
        r['HD_unique_top']=boundary[r['sample_id']]['four_class_is_unique_top']
    mapping=fold_map(protocol);assert len(mapping)==259
    OUT.mkdir(exist_ok=True)
    write_csv(OUT/'全验证样本固定折.csv',[dict(sample_id=r['sample_id'],component_id=r['component_id'],fold=mapping[r['component_id']]) for r in protocol],['sample_id','component_id','fold'])
    outputs=[];tables=[];subsets=[];traces={};primary=[];fits=0
    for selection in cfg['selections']:
        selected=[r for r in rows if r['selection']==selection]
        y=np.array([int(r['I_correct']) for r in selected]);truth=np.array([int(r['target']) for r in selected]);avg=np.array([int(r['average_picks_I']) for r in selected])
        p0=average_probability(selected);p1,t1=cross_fit(selected,mapping,False);p2,t2=cross_fit(selected,mapping,True)
        fits+=len(t1)+len(t2);traces[selection]={'base':t1,'expanded':t2}
        allp={'average':p0,'base':p1,'expanded':p2};choices={'average':avg,'base':choose(p1,avg),'expanded':choose(p2,avg)}
        for i,r in enumerate(selected):
            record={k:r[k] for k in ('selection','seed','sample_id','component_id','target','direction','I_correct','label_boundary','HD_unique_top')}
            record['fold']=mapping[r['component_id']]
            for name,p in allp.items():
                record[name+'_I_correct_probability']=float(p[i]);record[name+'_pick_I']=int(choices[name][i]);record[name+'_choice_correct']=int(choices[name][i]==y[i])
            outputs.append(record)
        for seed in ['all',*map(str,cfg['seeds'])]:
            mask=np.array([seed=='all' or r['seed']==seed for r in selected])
            methods={name:summarize(y[mask],p[mask],choices[name][mask],avg[mask],truth[mask]) for name,p in allp.items()}
            for name,m in methods.items():tables.append(dict(selection=selection,seed=seed,method=name,**m))
            primary.append(dict(selection=selection,seed=seed,n=int(mask.sum()),
                expanded_minus_base_log_loss=methods['expanded']['log_loss']-methods['base']['log_loss'],
                base_minus_average_log_loss=methods['base']['log_loss']-methods['average']['log_loss'],
                expanded_minus_average_log_loss=methods['expanded']['log_loss']-methods['average']['log_loss'],
                base_choice_net=methods['base']['net_over_average'],expanded_choice_net=methods['expanded']['net_over_average'],
                base_HD_net=methods['base']['HD_net_over_average'],expanded_HD_net=methods['expanded']['HD_net_over_average']))
            for subset in ('HD','HD_low_group_majority','HD_unique_top','rating_strict_majority','rating_tie','rating_opposite_majority','rating_no_aligned_votes','I_low_OF_high','OF_low_I_high'):
                idx=[]
                for j,r in enumerate(selected):
                    use=(r['target']=='0' if subset=='HD' else r['target']=='0' and r['label_boundary']=='strict_majority' if subset=='HD_low_group_majority' else r['target']=='0' and r['HD_unique_top']=='True' if subset=='HD_unique_top' else r['label_boundary']==subset[len('rating_'):] if subset.startswith('rating_') else r['direction']==subset)
                    if mask[j] and use:idx.append(j)
                for name,p in allp.items():
                    m=summarize(y[idx],p[idx],choices[name][idx],avg[idx],truth[idx]) if idx else None
                    subsets.append(dict(selection=selection,seed=seed,subset=subset,method=name,metrics=m))
    assert fits==20
    actual=[r for r in primary if r['seed']!='all']
    result=dict(version=cfg['version'],status='complete',scope=cfg['scope'],fitted_models=fits,final_all_validation_fit=False,
        rows=len(rows),full_validation_unique_ids=1870,groups=259,
        per_selection_counts={s:{str(seed):sum(r['selection']==s and int(r['seed'])==seed for r in rows) for seed in cfg['seeds']} for s in cfg['selections']},
        primary=primary,consistent_increment_all_six=all(r['expanded_minus_base_log_loss']<0 for r in actual),
        increment_negative_cells=sum(r['expanded_minus_base_log_loss']<0 for r in actual),cells=len(actual),
        tables=tables,subsets=subsets,feature_names={'base':cfg['base_features'],'expanded':cfg['base_features']+cfg['extra_features']},
        environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__),
        config=cfg,source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in (source,previous,protocol_path,boundary_path,CONFIG,ROOT/'reliability_probe.py',Path(__file__))},
        limitations=['Meta-probes fit only training groups within already-studied validation predictions.','Group separation does not undo base-checkpoint selection/repeated development.','Connected groups are not students.','Rows across seeds repeat samples; no independent906/1138-subject claim.','OOF routing is diagnostic, not new engagement AP/F1 or an independent method result.'])
    save_json_atomic(OUT/'analysis.json',result);save_json_atomic(OUT/'fold_models.json',traces)
    write_csv(OUT/'OOF逐例专家选择.csv',outputs,list(outputs[0]));write_csv(OUT/'主要增量结果.csv',primary,list(primary[0]));write_csv(OUT/'各方法_种子指标.csv',tables,list(tables[0]))
    print(json.dumps(dict(status='complete',fits=fits,consistent_increment_all_six=result['consistent_increment_all_six'],primary=primary),ensure_ascii=False,indent=2))


if __name__=='__main__':run()
