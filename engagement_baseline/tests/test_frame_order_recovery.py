import importlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch

class FrameRecoveryTests(unittest.TestCase):
    def test_frame_tail_dropout_recovery_and_fixed_budget(self):
        r=importlib.import_module('39_train_frame_order');m=importlib.import_module('cmose_frame_order')
        torch.set_num_threads(1);torch.manual_seed(9)
        rows=[dict(idx=i,sample_id=str(i),modality_state='no_speech_marked') for i in range(5)]
        data=dict(chunks=torch.randn(5,49,160),i3d=torch.randn(5,1024),chunk_mask=torch.ones(5,160,dtype=torch.bool),
                  labels=torch.arange(5)%4,audio_mask=torch.zeros(5,dtype=torch.bool),text_mask=torch.zeros(5,dtype=torch.bool))
        def batch(selected):return {k:v[[x['idx'] for x in selected]].clone() for k,v in data.items()}
        cfg=dict(seed=42,batch_size=4,max_epochs=2,learning_rate=.001,weight_decay=.001,augmentation_probability=0.,supcon_weight=0.)
        sig=dict(device='cpu',mode='ce',variant='ordered',config=cfg)
        with tempfile.TemporaryDirectory(dir=r.ROOT/'results') as tmp:
            a,b=Path(tmp)/'a',Path(tmp)/'b'
            for d in (a,b):d.mkdir();r.save_json_atomic(d/'run.json',sig)
            expected=r.engine.fit(a,sig,m.make_model(42,'ordered'),rows,rows,batch)
            real=r.engine.save_checkpoint
            def interrupted(path,state):
                if path.name=='resume.pt' and state['epoch']==2:raise RuntimeError('interruption')
                real(path,state)
            with patch.object(r.engine,'save_checkpoint',interrupted):
                with self.assertRaisesRegex(RuntimeError,'interruption'):
                    r.engine.fit(b,sig,m.make_model(42,'ordered'),rows,rows,batch)
            actual=r.engine.fit(b,sig,m.make_model(42,'ordered'),rows,rows,batch)
            x=torch.load(a/'resume.pt',weights_only=True);y=torch.load(b/'resume.pt',weights_only=True)
            self.assertEqual(expected['metrics'],actual['metrics']);self.assertEqual(actual['optimizer_updates'],4)
            self.assertEqual(actual['training_views'],20)
            self.assertTrue(all(torch.equal(v,y['model'][k]) for k,v in x['model'].items()))
            for k,v in x['optimizer']['state'].items():
                self.assertTrue(all(torch.equal(t,y['optimizer']['state'][k][name]) for name,t in v.items()))
            self.assertEqual(x['history'],r.pilot.read_json(a/'history.json'))

if __name__=='__main__':unittest.main()
