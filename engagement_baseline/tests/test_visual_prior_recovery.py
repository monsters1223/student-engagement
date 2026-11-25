import importlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch

runner=importlib.import_module('35_train_visual_prior')


class RecoveryTests(unittest.TestCase):
    def test_dropout_tail_recovery_and_visual_only_inference(self):
        torch.set_num_threads(1);torch.manual_seed(8)
        data=dict(chunks=torch.randn(9,147,20),i3d=torch.randn(9,1024),chunk_mask=torch.ones(9,20,dtype=torch.bool),
            audio=torch.randn(9,6),text=torch.randn(9,768),audio_mask=torch.tensor([True,False]*4+[False]),
            text_mask=torch.tensor([True,False]*4+[False]),labels=torch.arange(9)%4)
        rows=[dict(sample_id=str(i),idx=i,modality_state='observed' if i%2==0 else 'no_speech_marked') for i in range(9)]
        def batch(selected):return {k:v[[r['idx'] for r in selected]].clone() for k,v in data.items()}
        def model():
            torch.manual_seed(42)
            return runner.pilot.inputs.CMOSEPilot(dict(hidden_dim=64,levels=3,kernel_size=3,dropout=.2),'visual')
        sig=dict(device='cpu',mode='la',config=dict(seed=42,batch_size=4,max_epochs=5,patience=2,
            learning_rate=.001,weight_decay=.001,class_counts=[237,1477,5650,816],tau=1.))
        with tempfile.TemporaryDirectory(dir=runner.ROOT/'results') as tmp:
            a,b=Path(tmp)/'a',Path(tmp)/'b'
            for folder in (a,b):folder.mkdir();runner.save_json_atomic(folder/'run.json',sig)
            baseline=model();initial={k:v.clone() for k,v in baseline.state_dict().items()}
            expected=runner.fit(a,sig,baseline,rows,rows[:8],batch)
            original=runner.save_checkpoint
            def stop(path,state):
                if path.name=='resume.pt' and state['epoch']==2:raise RuntimeError('controlled interruption')
                original(path,state)
            with patch.object(runner,'save_checkpoint',stop):
                with self.assertRaisesRegex(RuntimeError,'controlled interruption'):
                    runner.fit(b,sig,model(),rows,rows[:8],batch)
            actual=runner.fit(b,sig,model(),rows,rows[:8],batch)
            self.assertEqual(expected['metrics'],actual['metrics'])
            self.assertEqual(runner.pilot.read_json(a/'history.json'),runner.pilot.read_json(b/'history.json'))
            x=torch.load(a/'resume.pt',weights_only=True);y=torch.load(b/'resume.pt',weights_only=True)
            for key in ('model','best_model'):
                self.assertTrue(all(torch.equal(v,y[key][k]) for k,v in x[key].items()))
            for i,state in x['optimizer']['state'].items():
                self.assertTrue(all(torch.equal(v,y['optimizer']['state'][i][k]) for k,v in state.items()))
            self.assertEqual(actual['optimizer_updates'],9)
            self.assertEqual((actual['epochs'],actual['best_epoch']),(3,1))
            self.assertFalse(torch.equal(initial['head.weight'],x['model']['head.weight']))
            self.assertTrue(any(not torch.equal(v,x['model'][k]) for k,v in initial.items() if k.startswith('visual.')))
            m=model().eval();m.load_state_dict(x['best_model'])
            ref,_=runner.evaluate(m,rows[:8],batch,8)
            with torch.inference_mode():direct=m(batch(rows[:8]))
            torch.testing.assert_close(torch.tensor([r['logits'] for r in ref]),direct,rtol=0,atol=0)
            self.assertEqual([r['prediction'] for r in ref],direct.argmax(1).tolist())
            def modified(selected):
                d=batch(selected);d['audio'].fill_(float('nan'));d['text'].fill_(float('nan'))
                d['audio_mask']=~d['audio_mask'];d['text_mask']=~d['text_mask'];return d
            other,_=runner.evaluate(m,rows[:8],modified,8)
            self.assertEqual([r['logits'] for r in ref],[r['logits'] for r in other])
            self.assertTrue(runner.completed(b,sig))
            (b/'best.pt').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError,'artifact changed'):runner.completed(b,sig)
    def test_selection_tie(self):
        history=[dict(metrics=dict(overall=dict(macro_f1=f,balanced_accuracy=b))) for f,b in [(.4,.5),(.5,.6),(.5,.7),(.5,.7)]]
        self.assertEqual(runner.best_epoch(history),3)


if __name__=='__main__':unittest.main()
