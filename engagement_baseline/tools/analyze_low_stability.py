"""Frozen seed42 reference plus verified new seeds: predeclared prediction controls."""
import argparse
import csv
import importlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
runner=importlib.import_module('41_train_low_stability')
engine=runner.engine
pilot=runner.pilot
from cmose_low_engagement import fuse, probabilities, score
from cmose_training_io import save_json_atomic, write_csv
from low_stability import SEEDS, QUALITY, curve, ensemble_control, final_predictions, stability_conditions, stratified
from tools.summarize_emoe_pilot import require, export_archive

DATA_OUTPUTS=('stability.json','main_metrics.csv','ensemble_controls.csv','operating_points.csv','fixed_final.csv','quality_slices.json','pr_curves.json','paired_cases.csv','稳定性与控制分析.md')
PLOT_OUTPUTS=('pr_best.png','pr_best.svg','ap_history.png','ap_history.svg')


def reference_archive():
    cfg=pilot.read_json(ROOT/runner.CONFIG);path=ROOT/cfg['reference_archive']
    require(pilot.sha256(path)==cfg['reference_sha256'],'Pinned seed42 reference archive changed')
    return path


def require_reference_environment(environment):
    with zipfile.ZipFile(reference_archive()) as z:ref=json.loads(z.read('coupled/run.json'))['environment']
    keys=('python','platform','machine','torch','numpy','pandas','cuda','cudnn','gpu','threads','deterministic','tf32','cublas_workspace_config','sklearn')
    different=[k for k in keys if environment[k]!=ref[k]]
    require(not different,'Runtime differs from seed42 reference: '+','.join(different)+'; preserve results and resolve environment before full training')


def quality_table(ids):
    with (ROOT/runner.QUALITY).open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    manifest=pilot.read_json(ROOT/'data/low_stability_v1/quality_manifest.json')
    require(pilot.sha256(ROOT/runner.QUALITY)==manifest['sha256'][runner.QUALITY],'Quality CSV fingerprint differs')
    require(len(rows)==1870 and len({r['sample_id'] for r in rows})==1870,'Quality population differs')
    out={r['sample_id']:r for r in rows}
    require(all(s in out for s in ids),'Missing quality IDs')
    return out


def reference_data(val):
    path=reference_archive();ids=[r['sample_id'] for r in val];best={};final={};histories={};reports={}
    with zipfile.ZipFile(path) as z:
        from tools.summarize_low_engagement import archive_members
        require(set(z.namelist())==archive_members() and len(z.namelist())==26,'Reference inventory differs')
        for name in runner.MODELS:
            report=json.loads(z.read(name+'/validation.json'));sig=report['signature']
            require(sig['seed']==42 and sig['smoke'] is False and report['epochs']==30,'Invalid full seed42 reference')
            for f,sha in report['artifact_sha256'].items():
                import hashlib
                require(hashlib.sha256(z.read(name+'/'+f)).hexdigest()==sha,'Reference artifact changed')
            for f,sha in sig['sources'].items():require(pilot.sha256(ROOT/f)==sha,'Frozen reference source changed: '+f)
            h=json.loads(z.read(name+'/history.json'));p=json.loads(z.read(name+'/validation_predictions.json'))
            all_epochs=json.loads(z.read(name+'/predictions_by_epoch.json'));last=final_predictions(all_epochs)
            require(engine.best_epoch(h)==report['best_epoch'] and p==all_epochs[report['best_epoch']-1],'Reference AP selection differs')
            def selected(rows):
                byid={r['sample_id']:r for r in rows};result=[byid[s] for s in ids]
                require(all(r['target']==int(v['label_id']) for r,v in zip(result,val)),'Reference labels differ')
                return result
            best[name]=selected(p);final[name]=selected(last);histories[name]=h;reports[name]=report
    best['average']=fuse(best['i3d'],best['openface']);final['average']=fuse(final['i3d'],final['openface'])
    return dict(best=best,final=final,history=histories,reports=reports)


def metric_row(seed,model,records,**extra):
    s=score(records);low=s['low']
    return dict(seed=seed,model=model,ap=low['ap'],precision=low['precision'],recall=low['recall'],f1=low['f1'],fp=low['fp'],fn=low['fn'],
        hd_low_recall=s['hd_low_recall'],hd_four_class_recall=s['hd_four_class_recall'],macro_f1=s['four_class']['macro_f1'],**extra)


def analyze(output,smoke=False,reference_only=False,export_runs=True):
    _,_,_,_,val,_,_,_=runner.population(smoke,43)
    data={42:reference_data(val)};quality=quality_table([r['sample_id'] for r in val]);verified={}
    if not reference_only:
        from tools.verify_low_stability_runs import verify
        for seed in (43,44):
            folder=output/str(seed);result,predictions,paired=verify(folder,seed,smoke)
            save_json_atomic(folder/'comparison.json',result)
            reports={m:pilot.read_json(folder/m/'validation.json') for m in runner.MODELS}
            if not smoke:
                for r in reports.values():require_reference_environment(r['signature']['environment'])
            final={m:final_predictions(pilot.read_json(folder/m/'predictions_by_epoch.json'),2 if smoke else 30) for m in runner.MODELS}
            final['average']=fuse(final['i3d'],final['openface'])
            data[seed]=dict(best=predictions,final=final,history={m:pilot.read_json(folder/m/'history.json') for m in runner.MODELS},reports=reports)
            verified[seed]=result['verified_file_sha256']
            hashes=dict(verified[seed]);hashes['comparison.json']=pilot.sha256(folder/'comparison.json')
            if export_runs:export_archive(folder,output/f'seed{seed}.zip',hashes)
    main=[];fixed=[];curves={};quality_result={};deltas={};paired_rows=[]
    for seed,d in data.items():
        curves[seed]={};quality_result[seed]={}
        for name in (*runner.MODELS,'average'):
            main.append(metric_row(seed,name,d['best'][name],best_epoch=d['reports'][name]['best_epoch'] if name!='average' else 'independent expert bests'));fixed.append(metric_row(seed,name,d['final'][name],fixed_epoch=30 if seed==42 or not smoke else 2))
            curves[seed][name]=curve(d['best'][name]);quality_result[seed][name]=stratified(d['best'][name],quality)
        a=score(d['best']['average']);b=score(d['best']['coupled']);hd=sum(r['target']==0 for r in d['best']['coupled'])
        deltas[seed]=dict(ap=a['low']['ap']-b['low']['ap'],f1=a['low']['f1']-b['low']['f1'],hd_count=round((a['hd_low_recall']-b['hd_low_recall'])*hd))
        for base,cross in zip(d['best']['coupled'],d['best']['average']):
            sid=base['sample_id'];true=base['target']<2;bp=float(probabilities(base)[:2].sum());cp=float(probabilities(cross)[:2].sum())
            transition='rescued_FN' if true and bp<.5<=cp else 'added_FN' if true and cp<.5<=bp else 'removed_FP' if not true and cp<.5<=bp else 'added_FP' if not true and bp<.5<=cp else 'unchanged'
            paired_rows.append(dict(seed=seed,sample_id=sid,target=base['target'],quality_bin=__import__('low_stability').quality_bin(float(quality[sid]['valid_frame_fraction'])),
                valid_frame_fraction=quality[sid]['valid_frame_fraction'],coupled_p_low=bp,average_p_low=cp,transition=transition))
    ensembles=ensemble_control({s:d['best'] for s,d in data.items()}) if len(data)==3 else None
    conditions=stability_conditions(deltas,{s:r['cross_ap_above_all'] for s,r in ensembles.items()}) if ensembles and not smoke else None
    summaries={m:{k:dict(mean=float(np.mean([r[k] for r in main if r['model']==m])),sd=float(np.std([r[k] for r in main if r['model']==m],ddof=1)) if len(data)>1 else None) for k in ('ap','f1','precision','recall','hd_low_recall','macro_f1')} for m in (*runner.MODELS,'average')}
    fixed_deltas={s:{k:next(r[k] for r in fixed if r['seed']==s and r['model']=='average')-next(r[k] for r in fixed if r['seed']==s and r['model']=='coupled') for k in ('ap','f1')} for s in data}
    result=dict(version=runner.VERSION,smoke=smoke,reference_only=reference_only,seeds=list(data),
        status='reference_only_pending_new_seeds' if reference_only else 'smoke_only' if smoke else 'complete',
        training_source='Pinned full seed42 reference; new43/44 only',reference_sha256=pilot.sha256(reference_archive()),
        main=main,model_summary=summaries,fixed_final=fixed,fixed_final_deltas=fixed_deltas,ensemble_controls=ensembles,deltas=deltas,conditions=conditions,
        stable_candidate=all(conditions.values()) if conditions is not None else None,
        mean_ap_gain=float(np.mean([r['ap'] for r in deltas.values()])),mean_f1_gain=float(np.mean([r['f1'] for r in deltas.values()])),
        training_curves={s:{m:[dict(epoch=h['epoch'],ap=h['metrics']['overall']['low']['ap']) for h in d['history'][m]] for m in runner.MODELS} for s,d in data.items()},
        quality_counts={g:sum(__import__('low_stability').quality_bin(float(quality[r['sample_id']]['valid_frame_fraction']))==g for r in val) for g in QUALITY},
        quality_deltas={s:{g:dict(ap=(q['average'][g]['low']['ap']-q['coupled'][g]['low']['ap']) if q['average'][g] and q['average'][g]['low']['ap'] is not None else None,
            f1=(q['average'][g]['low']['f1']-q['coupled'][g]['low']['f1']) if q['average'][g] and q['average'][g]['low']['f1'] is not None else None,
            transitions={t:sum(r['seed']==s and r['quality_bin']==g and r['transition']==t for r in paired_rows) for t in ('rescued_FN','added_FN','removed_FP','added_FP')}) for g in QUALITY} for s,q in quality_result.items()},
        verified_new_run_files=verified,analysis_source_sha256={n:pilot.sha256(ROOT/n) for n in runner.CODE},
        caveats=['Validation PR operating points are empirical diagnostics, not independent calibration.','Cyclic ensemble comparisons share models and are not independent repetitions.',
                 'I3D missing stratum is empty under frozen joint-visual inclusion.','Fixed final control does not replace best-AP primary selection.'])
    output.mkdir(parents=True,exist_ok=True)
    for name,value in [('stability.json',result),('quality_slices.json',quality_result),('pr_curves.json',curves)]:save_json_atomic(output/name,value)
    for name,rows in [('main_metrics.csv',main),('fixed_final.csv',fixed),('paired_cases.csv',paired_rows)]:write_csv(output/name,rows,list(rows[0]))
    controls=[]
    if ensembles:
        for s,r in ensembles.items():
            for model,m in r['metrics'].items():
                names=[(s,'i3d'),(s,'openface')] if model=='cross' else [(s,'i3d' if model=='i3d_ens2' else 'openface' if model=='of_ens2' else 'coupled'),(r['partner'],'i3d' if model=='i3d_ens2' else 'openface' if model=='of_ens2' else 'coupled')]
                controls.append(dict(anchor=s,partner=r['partner'],model=model,ap=m['low']['ap'],f1=m['low']['f1'],cross_wins=r['cross_ap_above_all'],
                    parameters=sum(data[t]['reports'][n]['parameter_count'] for t,n in names),training_updates=sum(data[t]['reports'][n]['optimizer_updates'] for t,n in names)))
    write_csv(output/'ensemble_controls.csv',controls,['anchor','partner','model','ap','f1','cross_wins','parameters','training_updates'])
    operating=[]
    for s,models in curves.items():
        for m,c in models.items():
            for name,point in c['operating_points'].items():operating.append(dict(seed=s,model=m,metric=name,available=point is not None,precision=point['precision'] if point else None,recall=point['recall'] if point else None,threshold=point['threshold'] if point else None,diagnostic_only=True))
    write_csv(output/'operating_points.csv',operating,list(operating[0]))
    lines=['# 三seed稳定性与集成控制','',f"状态：{result['status']}；稳定候选：{result['stable_candidate']}。",'',
        '| seed | 模型 | AP | F1@.5 | HD判低召回 |','|---|---|---:|---:|---:|']
    for r in main:lines.append(f"| {r['seed']} | {r['model']} | {r['ap']:.4f} | {r['f1']:.4f} | {r['hd_low_recall']:.4f} |")
    lines+=['',f"联合条件：{conditions}；均值AP增益={result['mean_ap_gain']:.6f}，F1增益={result['mean_f1_gain']:.6f}。",'',
        '| 模型 | AP均值±样本SD | F1均值±样本SD |','|---|---:|---:|']
    for model,s in summaries.items():
        fmt=lambda x:f"{x['mean']:.4f} ± {x['sd']:.4f}" if x['sd'] is not None else f"{x['mean']:.4f} (SD=null)"
        lines.append(f"| {model} | {fmt(s['ap'])} | {fmt(s['f1'])} |")
    lines+=['']+[f"固定末轮 seed{s}：AP差{d['ap']:+.4f}、F1差{d['f1']:+.4f}。" for s,d in fixed_deltas.items()]
    lines+=[
        '同源/耦合双模型集成见ensemble_controls.csv，固定30轮见fixed_final.csv，完整PR与匹配操作点见pr_curves.json和pr_best图。',
        'PR操作点是同一验证集上的经验可行包络，不替换.5主表，不宣称独立校准或部署收益。',
        f"质量层人数：{result['quality_counts']}；每层人数/正负/HD、指标见quality_slices.json，增益/错例转换见stability.json和paired_cases.csv。",
        'I3D缺失层为0，null表示没有该层或指标不可定义；不能证明缺失鲁棒。',
        '若同源对照未通过，跨源超出普通集成的证据不足；不能将差不多唯一归因为方差。',
        '若固定轮次不支持，报告best选模敏感性；不挑epoch/种子/阈值。循环三对并不独立，联合规则为开发筛选，非显著性。']
    (output/'稳定性与控制分析.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--smoke',action='store_true');p.add_argument('--reference-only',action='store_true')
    a=p.parse_args();r=analyze(a.output,a.smoke,a.reference_only);print('Analysis complete:',r['status'],flush=True)
