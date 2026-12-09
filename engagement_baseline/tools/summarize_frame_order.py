"""Verify/export/replay all frame-order epochs and generate paired summaries."""
import argparse
import importlib
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
runner=importlib.import_module('39_train_frame_order');engine=runner.engine;pilot=runner.pilot
from cmose_frame_order import MODES,VERSION,make_model,digest_common,sample_frames,shuffle_within
from cmose_frame_inputs import RAW,FrameInputs,population,verify_cache,verify_source
from cmose_training_io import save_json_atomic
from tools.summarize_emoe_pilot import require,paired_comparison,export_archive


def verify(output,seed,smoke,inputs=None):
    torch.set_num_threads(1)
    cache,ac6,scaler,_,_,sources=pilot.load_inputs();train,val=population(smoke)
    sources.update({n:pilot.sha256(ROOT/n) for n in runner.CODE})
    cfg=dict(pilot.read_json(ROOT/runner.CONFIG),seed=seed)
    if smoke:cfg.update(batch_size=4,max_epochs=2)
    exported=output/'frame_input_metadata.json'
    if inputs is not None:
        meta,_,_=verify_cache(inputs,smoke)
        save_json_atomic(exported,meta)
    meta=pilot.read_json(exported);meta_sha=pilot.sha256(exported)
    require(meta['version']==VERSION and meta['smoke'] is smoke,'Frame metadata version/scope differs')
    require(meta['rows']==[dict(sample_id=r['sample_id'],cache_index=int(r['cache_index']),split=r['split']) for r in train+val], 'Frame cache population differs')
    require(meta['fit_samples']==len(train) and meta['fit_ids_sha256']==pilot.json_digest([r['sample_id'] for r in train]), 'Scaler training identity differs')
    # Source provenance is checked independently, including original raw payload hashes.
    # During returned full audit this is performed once outside this function.
    for name,sha in meta['sources'].items():
        if '/' in name:require(pilot.sha256(ROOT/name)==sha,'Preparation code/protocol changed: '+name)
    require(np.isfinite(meta['mean']).all() and np.isfinite(meta['scale']).all() and (np.asarray(meta['scale'])>0).all(),'Invalid scaler')
    reports={};predictions={};files={};histories={};shared=None;common=None;ordered_initial=None
    selected=pilot.smoke_rows(val,1)
    rawx=np.load(RAW/'features.npy',mmap_mode='r');rawmask=np.load(RAW/'valid_mask.npy',mmap_mode='r');offsets=np.load(RAW/'offsets.npy',mmap_mode='r')
    def replay_batch(rows,variant):
        data=pilot.inputs.cmose_batch(cache,ac6,rows,scaler)
        if variant!='statistics':
            fs=[];ms=[]
            for row in rows:
                i=int(row['cache_index']);a,b=int(offsets[i]),int(offsets[i+1])
                frame,mask,_=sample_frames(rawx[a:b],rawmask[a:b]);fs.append(frame);ms.append(mask)
            masks=np.asarray(ms);frames=(np.asarray(fs,np.float64)-np.asarray(meta['mean'])[None,:,None])/np.asarray(meta['scale'])[None,:,None]
            data['chunks']=torch.from_numpy(np.where(masks[:,None,:],frames,0).astype(np.float32));data['chunk_mask']=torch.from_numpy(masks)
            if variant=='within_shuffle':data['chunks'],_=shuffle_within(data['chunks'],data['chunk_mask'],[r['sample_id'] for r in rows],seed)
        return data
    for variant in MODES:
        folder=output/variant;sig=pilot.read_json(folder/'run.json')
        require(sig['version']==VERSION and sig['variant']==variant and sig['mode']=='ce' and sig['config']==cfg
                and sig['seed']==seed and sig['smoke'] is smoke,'Experiment signature differs')
        require((sig['channels'],sig['length'])==((147,20) if variant=='statistics' else (49,160)),'Declared input shape differs')
        require(sig['sources']==sources and sig['input_metadata_sha256']==meta_sha,'Input/source signature differs')
        invariant={k:v for k,v in sig.items() if k not in ('variant','parameter_count','channels','length')}
        if shared is None:shared=invariant
        require(invariant==shared,'Shared experiment fields differ')
        require(engine.completed(folder,sig),'Incomplete run')
        report=pilot.read_json(folder/'validation.json');history=pilot.read_json(folder/'history.json');epochs=pilot.read_json(folder/'predictions_by_epoch.json')
        require(len(history)==len(epochs)==report['epochs']==cfg['max_epochs'],'Fixed epoch budget differs')
        for e,(h,records) in enumerate(zip(history,epochs)):
            require(h['epoch']==e+1 and [r['sample_id'] for r in records]==[r['sample_id'] for r in val],'Validation epoch/ID order differs')
            losses=[]
            for r,row in zip(records,val):
                z=r['logits'];require(r['target']==int(row['label_id']) and len(z)==4 and all(math.isfinite(v) for v in z),'Labels/logits differ')
                require(r['prediction']==max(range(4),key=lambda i:z[i]) and r['mask']==[True,row['audio_mask']=='True',row['text_mask']=='True']
                        and r['modality_state']==row['modality_state'],'Raw prediction/slice differs')
                peak=max(z);losses.append(peak+math.log(math.fsum(math.exp(v-peak) for v in z))-z[r['target']])
            require(engine.metrics(records)==h['metrics'],'Recomputed metrics differ')
            require(math.isclose(math.fsum(losses)/len(records),h['validation_loss'],rel_tol=3e-6,abs_tol=3e-6),'Validation CE differs')
            ordered=[train[i] for i in np.random.default_rng(seed+e).permutation(len(train))]
            require(h['order_sha256']==pilot.json_digest([r['sample_id'] for r in ordered]),'Train order differs')
            require(h['augmentation_sha256']==pilot.json_digest([[r['sample_id'],-1,-1] for r in ordered]),'Unexpected augmentation')
            require(len(h['steps'])==math.ceil(len(train)/cfg['batch_size']),'Update budget differs')
            for j,s in enumerate(h['steps']):
                n=len(ordered[j*cfg['batch_size']:(j+1)*cfg['batch_size']])
                require(s['batch_size']==n and s['views']==2*n and s['masked_blocks']==0,'Step views/masking differs')
                require(s['loss']==s['raw_ce'] and s['supcon']==0 and all(math.isfinite(s[k]) and s[k]>=0 for k in ('loss','gradient_l2')),'Not ordinary CE or invalid gradients')
            require(h['optimizer_updates']==(e+1)*len(h['steps']) and h['training_views']==(e+1)*2*len(train),'Cumulative budget differs')
            require(math.isfinite(h['seconds']) and h['seconds']>0 and h['peak_cuda_bytes']>=0,'Invalid resource accounting')
            for field,key in [('train_loss','loss'),('train_raw_ce','raw_ce'),('train_supcon','supcon')]:
                require(abs(h[field]-sum(s[key]*s['batch_size'] for s in h['steps'])/len(train))<1e-10,'Mean loss differs')
        best=engine.best_epoch(history);chosen=pilot.read_json(folder/'validation_predictions.json')
        require(report['best_epoch']==best and chosen==epochs[best-1] and report['metrics']==history[best-1]['metrics'],'Selected model differs')
        state=torch.load(folder/'resume.pt',map_location='cpu',weights_only=True);checkpoint=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
        require(state['signature']==sig==checkpoint['signature'] and state['epoch']==cfg['max_epochs'] and state['best_epoch']==best
                and checkpoint['epoch']==best and state['history']==history and state['predictions_by_epoch']==epochs,'Recovery metadata differs')
        require(state['optimizer_updates']==report['optimizer_updates']==history[-1]['optimizer_updates'] and
                state['training_views']==report['training_views']==history[-1]['training_views'],'Final budget differs')
        model=make_model(seed,variant)
        require(digest_common(model)==sig['common_initial_sha256'] if sig['environment']['torch']==str(torch.__version__) else True,'Common initial reconstruction differs')
        if common is None:common=sig['common_initial_sha256']
        require(common==sig['common_initial_sha256'],'Common initial weights differ')
        if sig['environment']['torch']==str(torch.__version__):require(pilot.model_digest(model)==report['initial_sha256'],'Initial reconstruction differs')
        require(sum(p.numel() for p in model.parameters())==sig['parameter_count'],'Parameter count differs')
        if variant=='ordered':ordered_initial=report['initial_sha256']
        if variant=='within_shuffle':require(ordered_initial==report['initial_sha256'],'Ordered/shuffle initial weights differ')
        model.load_state_dict(state['model'],strict=True);model.load_state_dict(checkpoint['model'],strict=True)
        for k,t in checkpoint['model'].items():require(torch.equal(t,state['best_model'][k]) and torch.isfinite(t).all().item()
            and torch.isfinite(state['model'][k]).all().item(),'Nonfinite/mismatched weights')
        require(all(int(s['step'])==report['optimizer_updates'] for s in state['optimizer']['state'].values())
                and len(state['optimizer']['state'])==len(list(model.parameters())),'Optimizer steps differ')
        require(state['projector'] is None and state['best_projector'] is None and checkpoint['projector'] is None
                and state['initial_sha256']==report['initial_sha256'],'Unexpected projection head/initial identity')
        replay,_=engine.evaluate(model,selected,lambda rows:replay_batch(rows,variant),8)
        expected={r['sample_id']:r for r in chosen};delta=0.
        for r in replay:
            ref=expected[r['sample_id']];require(r['prediction']==ref['prediction'],'Replay class differs')
            require(torch.allclose(torch.tensor(r['logits']),torch.tensor(ref['logits']),atol=1e-4,rtol=1e-4),'Replay logits differ')
            delta=max(delta,max(abs(a-b) for a,b in zip(r['logits'],ref['logits'])))
        reports[variant]=report;predictions[variant]=chosen;histories[variant]=history
        for name in (*engine.ARTIFACTS,'validation.json'):files[f'{variant}/{name}']=pilot.sha256(folder/name)
    files['frame_input_metadata.json']=meta_sha
    return dict(version=VERSION,seed=seed,smoke=smoke,train_rows=len(train),validation_rows=len(val),
        variants={v:{k:r[k] for k in ('epochs','best_epoch','optimizer_updates','training_views','metrics')} for v,r in reports.items()},
        ordered_minus_statistics=paired_comparison(predictions['ordered'],predictions['statistics']),
        ordered_minus_within_shuffle=paired_comparison(predictions['ordered'],predictions['within_shuffle']),verified_file_sha256=files)


def aggregate(root,smoke=False):
    comparisons={s:pilot.read_json(root/str(s)/'comparison.json') for s in (42,43,44)}
    require(all(c['version']==VERSION and c['seed']==s and c['smoke'] is smoke and set(c['variants'])==set(MODES)
                for s,c in comparisons.items()),'Aggregate scope/seed inventory differs')
    lines=['# 逐帧输入与段内顺序验证结果','', '开发验证集，三种子全部保留，均值±样本SD。无test。', '',
        '| 输入 | Macro-F1 | HD Precision | HD Recall | HD F1 | 平均HD误报 |','|---|---:|---:|---:|---:|---:|'];summary=dict(smoke=smoke,statistics={},comparisons={})
    for variant in MODES:
        ds=[c['variants'][variant]['metrics']['overall'] for c in comparisons.values()]
        result=dict(macro_f1=[100*d['macro_f1'] for d in ds],per_class=[{k:[100*d['per_class'][i][k] for d in ds] for k in ('precision','recall','f1')} for i in range(4)],
                    HD_FP=[d['per_class'][0]['predicted']-d['confusion_matrix_true_rows'][0][0] for d in ds])
        summary['statistics'][variant]=result;f=result['macro_f1'];hd=result['per_class'][0]
        lines.append(f"| {variant} | {statistics.mean(f):.2f} ± {statistics.stdev(f):.2f}% | "+
            ' | '.join(f"{statistics.mean(hd[k]):.2f}%" for k in ('precision','recall','f1'))+f" | {statistics.mean(result['HD_FP']):.2f} |")
    for old in ('statistics','within_shuffle'):
        deltas=[comparisons[s]['variants']['ordered']['metrics']['overall']['macro_f1']-comparisons[s]['variants'][old]['metrics']['overall']['macro_f1'] for s in comparisons]
        hd=[comparisons[s]['variants']['ordered']['metrics']['overall']['per_class'][0]['f1']-comparisons[s]['variants'][old]['metrics']['overall']['per_class'][0]['f1'] for s in comparisons]
        passed=all(d>0 for d in deltas) and statistics.mean(hd)>=0
        summary['comparisons']['ordered_minus_'+old]=dict(seeds=[42,43,44],macro_f1_deltas=deltas,HD_F1_deltas=hd,candidate=passed)
        lines+=['',f"ordered−{old}总体差值（百分点）："+', '.join(f'{d*100:+.4f}' for d in deltas)+f'；预声明候选条件：{passed}。']
    lines+=['','统计对逐帧有通道数/长度/感受野和参数差异；只有ordered与within_shuffle是匹配的顺序控制。',
        '只前者有证据：支持整体表示；只后者有证据：顺序有作用但当前方案未胜统计基线；均无证据则收束本配置，不扫长度或叠加损失。',
        '不将单配置涨分称信息损失为唯一瓶颈，不将阴性结果称所有逐帧模型无效。各组完整逐类/自然切片/混淆矩阵与参数量、成本分别见comparison.json和run/history.json。']
    if smoke:lines.insert(2,'仅小检查，不是研究成绩。')
    save_json_atomic(root/'summary.json',summary);(root/'逐帧顺序结果分析.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,choices=(42,43,44))
    p.add_argument('--inputs',type=Path);p.add_argument('--smoke',action='store_true');p.add_argument('--archive',type=Path);p.add_argument('--aggregate',action='store_true')
    a=p.parse_args()
    if a.aggregate:aggregate(a.output,a.smoke)
    else:
        if a.seed is None:p.error('--seed required for verification')
        result=verify(a.output,a.seed,a.smoke,a.inputs);save_json_atomic(a.output/'comparison.json',result)
        if a.archive:export_archive(a.output,a.archive,dict(result['verified_file_sha256'],**{'comparison.json':pilot.sha256(a.output/'comparison.json')}))
        print('Verified frame inputs, all CE epochs, matching, weights and eight CPU replay rows/variant.',flush=True)
