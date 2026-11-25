"""Fixed-checkpoint gate replacement diagnosis. No training or checkpoint selection."""
import argparse
import importlib
import json
from pathlib import Path

import torch
from cmose_emoe import CMOSEEMOE
from cmose_training_io import save_json_atomic
from data_protocol import classification_metrics
from tools.summarize_emoe_pilot import paired_comparison, export_archive

pilot = importlib.import_module('27_train_cmose_emoe_pilot')
ROOT = Path(__file__).resolve().parent
CONDITIONS = {'VAT': (True, True), 'VAT_uniform': (True, True), 'V': (False, False)}


@torch.inference_mode()
def run(args):
    environment = pilot.configure(torch.device(args.device))
    manifest = pilot.read_json(ROOT/'diagnosis_inputs/manifest.json')
    for name, sha in manifest['files'].items():
        if pilot.sha256(ROOT/name) != sha:
            raise ValueError('Packaged source/checkpoint changed: '+name)
    cache, ac6, scaler, _, val, sources = pilot.load_inputs()
    rows = [r for r in val if r['audio_mask'] == r['text_mask'] == 'True']
    if len(rows) != 424:
        raise ValueError('Frozen VAT population differs')
    if args.smoke:
        rows = [r for c in range(4) for r in [x for x in rows if int(x['label_id']) == c][:2]]
    args.output.mkdir(parents=True, exist_ok=True)
    result = dict(version='emoe_gate_diagnosis_v1', smoke=args.smoke,
                  environment=environment, sources=sources, input_manifest=manifest,
                  selected_ids=[r['sample_id'] for r in rows], runs={})
    for seed in (42,43,44):
        for mode in ('routed',):
            folder = ROOT/f'diagnosis_inputs/{seed}/{mode}'
            checkpoint = torch.load(folder/'best.pt', map_location='cpu', weights_only=True)
            report = pilot.read_json(folder/'validation.json')
            signature = checkpoint['signature']
            if (signature != report['signature'] or checkpoint['epoch'] != report['best_epoch']
                    or signature['config']['seed'] != seed or signature['mode'] != mode):
                raise ValueError('Checkpoint identity differs')
            if any(signature['sources'][k] != sources[k] for k in pilot.CODE):
                raise ValueError('Model or input implementation differs from trained checkpoint')
            model = CMOSEEMOE().to(args.device).eval()
            model.load_state_dict(checkpoint['model'], strict=True)
            reference = {r['sample_id']:r for r in pilot.read_json(folder/'validation_predictions.json')}
            records, metrics = {}, {}
            for condition, (audio,text) in CONDITIONS.items():
                def batch(selected):
                    data = pilot.inputs.cmose_batch(cache,ac6,selected,scaler)
                    # Explicitly remove observations, preserving selected IDs and natural state.
                    for name, keep in [('audio',audio),('text',text)]:
                        if not keep:
                            data[name] = torch.zeros_like(data[name])
                            data[name+'_mask'] = torch.zeros_like(data[name+'_mask'])
                    return {k:v.to(args.device) for k,v in data.items()}
                pred, loss = pilot.evaluate(model,batch,rows,32,'uniform' if condition == 'VAT_uniform' else mode)
                records[condition] = pred
                metrics[condition] = dict(validation_loss=loss,
                    fusion=classification_metrics([r['target'] for r in pred],[r['prediction'] for r in pred]),
                    visual_expert=classification_metrics([r['target'] for r in pred],[r['expert_predictions'][0] for r in pred]))
                if condition == 'VAT':
                    for r in pred:
                        ref = reference[r['sample_id']]
                        if any(r[k] != ref[k] for k in ('target','prediction','expert_predictions','mask')):
                            raise ValueError('Unchanged input replay differs from exported predictions')
                        if max(abs(a-b) for a,b in zip(r['weights'],ref['weights'])) > 1e-5:
                            raise ValueError('Unchanged routing replay differs')
                elif [r['expert_predictions'][0] for r in pred] != [r['expert_predictions'][0] for r in records['VAT']]:
                    raise ValueError('Visual expert changed under context masking')
                print(seed,mode,condition,metrics[condition]['fusion']['macro_f1'],flush=True)
            visual = [dict(r,prediction=r['expert_predictions'][0]) for r in records['VAT']]
            comparisons = {c:dict(vs_full=paired_comparison(pred,records['VAT']),
                                   vs_visual_expert=paired_comparison(pred,visual)) for c,pred in records.items()}
            for full,equal in zip(records['VAT'],records['VAT_uniform']):
                if full['expert_predictions'] != equal['expert_predictions']:
                    raise ValueError('Expert outputs changed under gate replacement')
                if any(abs(w-1/3)>1e-6 for w in equal['weights']):
                    raise ValueError('Counterfactual weights are not uniform')
            name = f'{seed}/{mode}'
            result['runs'][name] = dict(best_epoch=checkpoint['epoch'],metrics=metrics,
                comparisons=comparisons,checkpoint_sha256=pilot.sha256(folder/'best.pt'),full_replay_matches=True)
            (args.output/name).mkdir(parents=True,exist_ok=True)
            save_json_atomic(args.output/name/'predictions.json',records)
    save_json_atomic(args.output/'comparison.json',result)
    hashes = {p.relative_to(args.output).as_posix():pilot.sha256(p)
              for p in args.output.rglob('*.json')}
    export_archive(args.output,args.archive,hashes)
    print('Verified three checkpoints and three gate/input conditions; diagnosis exported.',flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    if args.device=='cpu' and not args.smoke:
        p.error('Use Colab GPU for full validation diagnosis')
    run(args)
