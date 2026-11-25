import importlib
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch


class RecoveryTests(unittest.TestCase):
    def test_all_arms_shared_init_tail_budget_and_interruption(self):
        root=Path(__file__).resolve().parents[1]
        self.assertTrue((root/'37_train_visual_contrastive.py').is_file(),'ABC runner missing')
        r=importlib.import_module('37_train_visual_contrastive')
        torch.set_num_threads(1);torch.manual_seed(7)
        data=dict(chunks=torch.randn(5,147,20),i3d=torch.randn(5,1024),chunk_mask=torch.ones(5,20,dtype=torch.bool),
                  labels=torch.arange(5)%4,audio_mask=torch.zeros(5,dtype=torch.bool),text_mask=torch.zeros(5,dtype=torch.bool))
        rows=[dict(sample_id=str(i),idx=i,modality_state='no_speech_marked') for i in range(5)]
        def batch(selected):return {k:v[[x['idx'] for x in selected]].clone() for k,v in data.items()}
        def model():
            torch.manual_seed(42)
            return r.pilot.inputs.CMOSEPilot(dict(hidden_dim=64,levels=3,kernel_size=3,dropout=.2),'visual')
        cfg=dict(seed=42,batch_size=4,max_epochs=3,learning_rate=.001,weight_decay=.001,
                 augmentation_probability=.5,temperature=.1,supcon_weight=.1)
        reports={};histories={}
        with tempfile.TemporaryDirectory(dir=root/'results') as tmp:
            for mode in r.MODES:
                sig=dict(device='cpu',mode=mode,config=cfg)
                a,b=Path(tmp)/(mode+'a'),Path(tmp)/(mode+'b')
                for p in (a,b):p.mkdir();r.save_json_atomic(p/'run.json',sig)
                trained=model();initial={k:v.clone() for k,v in trained.state_dict().items()}
                expected=r.fit(a,sig,trained,rows,rows,batch)
                self.assertFalse(torch.equal(initial['head.weight'],trained.state_dict()['head.weight']))
                self.assertTrue(any(not torch.equal(v,trained.state_dict()[k]) for k,v in initial.items() if k.startswith('visual.')))
                def changed_context(selected):
                    d=batch(selected);n=len(selected)
                    d['audio']=torch.full((n,6),float('nan'));d['text']=torch.full((n,768),float('nan'))
                    d['audio_mask']=~d['audio_mask'];d['text_mask']=~d['text_mask'];return d
                p,_=r.evaluate(trained,rows,batch,4);q,_=r.evaluate(trained,rows,changed_context,4)
                self.assertEqual([v['logits'] for v in p],[v['logits'] for v in q])
                real=r.save_checkpoint
                def interrupt(path,state):
                    if path.name=='resume.pt' and state['epoch']==2:raise RuntimeError('interrupted before commit')
                    real(path,state)
                with patch.object(r,'save_checkpoint',interrupt):
                    with self.assertRaisesRegex(RuntimeError,'interrupted before commit'):
                        r.fit(b,sig,model(),rows,rows,batch)
                actual=r.fit(b,sig,model(),rows,rows,batch)
                self.assertEqual(expected['metrics'],actual['metrics'])
                x=torch.load(a/'resume.pt',weights_only=True);y=torch.load(b/'resume.pt',weights_only=True)
                for key in ('model','best_model'):
                    self.assertTrue(all(torch.equal(v,y[key][k]) for k,v in x[key].items()))
                for key in ('projector','best_projector'):
                    self.assertEqual(x[key] is None,mode!='aug_supcon')
                    if x[key] is not None:self.assertTrue(all(torch.equal(v,y[key][k]) for k,v in x[key].items()))
                for key in ('optimizer','rng_cpu'):
                    if key=='rng_cpu':self.assertTrue(torch.equal(x[key],y[key]))
                    else:
                        for i,s in x[key]['state'].items():
                            self.assertTrue(all(torch.equal(v,y[key]['state'][i][k]) for k,v in s.items()))
                h=r.pilot.read_json(a/'history.json');other=r.pilot.read_json(b/'history.json')
                self.assertEqual(x['history'],h)
                for one,two in zip(h,other):
                    for field in ('seconds','peak_cuda_bytes'):one.pop(field);two.pop(field)
                self.assertEqual(h,other)
                self.assertEqual(actual['optimizer_updates'],6)
                self.assertEqual(actual['training_views'],30)
                self.assertEqual(actual['epochs'],3)
                self.assertTrue(r.completed(b,sig))
                reports[mode]=actual;histories[mode]=h
                (b/'best.pt').write_bytes(b'corrupt')
                with self.assertRaisesRegex(ValueError,'artifact changed'):r.completed(b,sig)
            self.assertEqual(len({v['initial_sha256'] for v in reports.values()}),1)
            self.assertEqual([h['order_sha256'] for h in histories['ce']],[h['order_sha256'] for h in histories['aug_supcon']])
            self.assertEqual([h['augmentation_sha256'] for h in histories['aug_ce']],[h['augmentation_sha256'] for h in histories['aug_supcon']])

    def test_selection_preserves_earliest_exact_tie(self):
        root=Path(__file__).resolve().parents[1]
        self.assertTrue((root/'37_train_visual_contrastive.py').is_file(),'ABC runner missing')
        r=importlib.import_module('37_train_visual_contrastive')
        h=[dict(metrics=dict(overall=dict(macro_f1=f,balanced_accuracy=b))) for f,b in [(.4,.5),(.5,.6),(.5,.7),(.5,.7)]]
        self.assertEqual(r.best_epoch(h),3)


if __name__=='__main__':unittest.main()
