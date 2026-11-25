"""Exercise the frozen recovery fixture with the weighted objective installed."""
from functools import partial
from cmose_emoe_weighted import class_weights, weighted_emoe_loss
import importlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

trainer = importlib.import_module('30_train_cmose_emoe_weighted')


class WeightedRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.original_loss = trainer.pilot.emoe_loss
        trainer.pilot.emoe_loss = partial(weighted_emoe_loss, class_weight=class_weights([237,1477,5650,816]))

    def tearDown(self):
        trainer.pilot.emoe_loss = self.original_loss

    def test_selection_uses_balanced_accuracy_then_earliest(self):
        history = [{'diagnostics': {'overall': {'macro_f1': f, 'balanced_accuracy': b}}}
                   for f,b in [(.4,.6),(.5,.4),(.5,.6),(.5,.6),(.49,.9)]]
        self.assertEqual(trainer.selected_epoch(history), 3)

    def test_patience_stops_after_worse_epoch_and_preserves_best_predictions(self):
        rows = [dict(sample_id=str(i)) for i in range(4)]
        predictions = [dict(sample_id=str(i),target=i,prediction=i,mask=[True,False,False],
                            weights=[1.,0.,0.],expert_predictions=[i,None,None],
                            modality_state='no_speech_marked') for i in range(4)]
        worse = [dict(r,prediction=(r['target']+1)%4) for r in predictions]
        cfg = dict(seed=42,max_epochs=5,patience=1,batch_size=4,learning_rate=.001,weight_decay=.001)
        sig = dict(config=cfg,device='cpu',mode='uniform')
        steps = [dict(batch_size=4,raw={'total':1.},weighted={'fused_ce':1.})]
        with tempfile.TemporaryDirectory(dir=trainer.ROOT/'results') as tmp:
            folder = Path(tmp)
            trainer.save_json_atomic(folder/'run.json',sig)
            with patch.object(trainer.pilot,'train_steps',return_value=steps), \
                 patch.object(trainer.pilot,'evaluate',side_effect=[(predictions,.1),(worse,2.)]):
                result = trainer.fit(folder,sig,rows,rows,None)
            self.assertEqual((result['epochs'],result['best_epoch']), (2,1))
            self.assertEqual(trainer.pilot.read_json(folder/'validation_predictions.json'),predictions)
            resume = torch.load(folder/'resume.pt',weights_only=True)
            self.assertEqual(resume['bad_epochs'],1)

    def test_interrupted_epoch_replays_exactly_and_exports_best(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        data = dict(chunks=torch.randn(9,147,20), i3d=torch.randn(9,1024),
                    chunk_mask=torch.ones(9,20,dtype=torch.bool),
                    audio=torch.randn(9,6), text=torch.randn(9,768),
                    audio_mask=torch.tensor([True,False,True,False,True,False,True,False,False]),
                    text_mask=torch.tensor([True,False,True,False,True,False,True,False,False]),
                    labels=torch.arange(9)%4)
        rows = [dict(sample_id=str(i), modality_state='audio_and_text_observed' if i%2==0 and i<8 else 'no_speech_marked',
                     idx=i) for i in range(9)]
        def batch(selected):
            idx = [r['idx'] for r in selected]
            return {k:v[idx].clone() for k,v in data.items()}
        cfg = dict(seed=42,max_epochs=3,patience=3,batch_size=4,learning_rate=.001,weight_decay=.001)
        sig = dict(config=cfg,device='cpu',mode='routed')
        with tempfile.TemporaryDirectory(dir=trainer.ROOT/'results') as tmp:
            base, resumed = Path(tmp)/'base', Path(tmp)/'resumed'
            for folder in (base,resumed):
                folder.mkdir()
                trainer.save_json_atomic(folder/'run.json',sig)
            trainer.pilot.configure(torch.device('cpu'))
            expected = trainer.fit(base,sig,rows,rows[:8],batch)
            original = trainer.checkpoint
            calls = []
            def fail_before_second_commit(path,state):
                if path.name=='resume.pt':
                    calls.append(state['epoch'])
                    if state['epoch']==2:
                        raise RuntimeError('controlled interruption')
                original(path,state)
            trainer.pilot.configure(torch.device('cpu'))
            with patch.object(trainer,'checkpoint',fail_before_second_commit):
                with self.assertRaisesRegex(RuntimeError,'controlled interruption'):
                    trainer.fit(resumed,sig,rows,rows[:8],batch)
            trainer.pilot.configure(torch.device('cpu'))
            actual = trainer.fit(resumed,sig,rows,rows[:8],batch)
            for key in ('diagnostics','best_epoch','validation_loss','updates','initial_state_sha256'):
                self.assertEqual(actual[key],expected[key])
            self.assertEqual(trainer.pilot.read_json(base/'history.json'),
                             trainer.pilot.read_json(resumed/'history.json'))
            a=torch.load(base/'resume.pt',weights_only=True)
            b=torch.load(resumed/'resume.pt',weights_only=True)
            for key in ('model','best_model'):
                self.assertTrue(all(torch.equal(v,b[key][k]) for k,v in a[key].items()))
            for param,state in a['optimizer']['state'].items():
                self.assertTrue(all(torch.equal(v,b['optimizer']['state'][param][k]) for k,v in state.items()))
            self.assertEqual(actual['updates'],9)
            self.assertTrue(trainer.verified_complete(resumed,sig))
            (resumed/'best.pt').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'artifact changed'):
                trainer.verified_complete(resumed,sig)


if __name__ == '__main__':
    unittest.main()
