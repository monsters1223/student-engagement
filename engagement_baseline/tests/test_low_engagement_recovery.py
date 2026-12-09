import importlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch


class LowRecoveryTests(unittest.TestCase):
    def test_tail_batch_interruption_and_artifact_protection(self):
        root=Path(__file__).resolve().parents[1]
        self.assertTrue((root/'40_train_low_engagement.py').is_file(), 'Low runner missing')
        r=importlib.import_module('40_train_low_engagement');torch.set_num_threads(1)
        torch.manual_seed(8)
        data=dict(chunks=torch.randn(5,147,20),i3d=torch.randn(5,1024),chunk_mask=torch.ones(5,20,dtype=torch.bool),labels=torch.arange(5)%4)
        rows=[dict(sample_id=str(i),idx=i,modality_state='x',audio_mask='False',text_mask='False') for i in range(5)]
        def batch(selected):return {k:v[[x['idx'] for x in selected]].clone() for k,v in data.items()}
        cfg=dict(seed=42,batch_size=4,max_epochs=3,learning_rate=.001,weight_decay=.001)
        with tempfile.TemporaryDirectory(dir=root/'results') as tmp:
            for name in r.MODELS:
                sig=dict(device='cpu',model=name,config=cfg)
                a,b=Path(tmp)/(name+'a'),Path(tmp)/(name+'b')
                for p in (a,b):p.mkdir();r.save_json_atomic(p/'run.json',sig)
                expected=r.fit(a,sig,r.make_model(42,name),rows,rows,batch)
                real=r.save_checkpoint
                def interrupt(path,state):
                    if path.name=='resume.pt' and state['epoch']==2:raise RuntimeError('incomplete epoch')
                    real(path,state)
                with patch.object(r,'save_checkpoint',interrupt):
                    with self.assertRaisesRegex(RuntimeError,'incomplete epoch'):r.fit(b,sig,r.make_model(42,name),rows,rows,batch)
                actual=r.fit(b,sig,r.make_model(42,name),rows,rows,batch)
                self.assertEqual(expected['metrics'],actual['metrics'])
                x=torch.load(a/'resume.pt',weights_only=True);y=torch.load(b/'resume.pt',weights_only=True)
                for key in ('model','best_model'):
                    self.assertTrue(all(torch.equal(v,y[key][k]) for k,v in x[key].items()))
                self.assertTrue(torch.equal(x['rng_cpu'],y['rng_cpu']))
                for i,s in x['optimizer']['state'].items():
                    self.assertTrue(all(torch.equal(v,y['optimizer']['state'][i][k]) for k,v in s.items()))
                self.assertEqual(actual['optimizer_updates'],6);self.assertEqual(actual['training_views'],30)
                self.assertTrue(r.completed(b,sig))
                with (b/'validation_predictions.json').open('ab') as f:f.write(b' ')
                with self.assertRaisesRegex(ValueError,'artifact changed'):r.completed(b,sig)
            unrelated=Path(tmp)/'unrelated';unrelated.mkdir();(unrelated/'best.pt').write_bytes(b'keep')
            with self.assertRaises(ValueError):r.guard_directory(unrelated,dict())
            self.assertEqual((unrelated/'best.pt').read_bytes(),b'keep')


if __name__=='__main__':unittest.main()
