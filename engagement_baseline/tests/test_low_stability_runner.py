import importlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch


class StabilityRunnerTests(unittest.TestCase):
    def test_seed43_restores_and_retains_seeded_order(self):
        r=importlib.import_module('41_train_low_stability');e=r.engine;torch.set_num_threads(1)
        root=Path(__file__).resolve().parents[1]
        torch.manual_seed(9);x=torch.randn(5,1024);labels=torch.arange(5)%4
        rows=[dict(sample_id=str(i),idx=i,audio_mask='False',text_mask='False',modality_state='x') for i in range(5)]
        def batch(selected):
            ids=[a['idx'] for a in selected];return dict(i3d=x[ids],labels=labels[ids])
        cfg=dict(seed=43,batch_size=4,max_epochs=3,learning_rate=.001,weight_decay=.001)
        sig=dict(device='cpu',model='i3d',config=cfg)
        with tempfile.TemporaryDirectory(dir=root/'results') as tmp:
            a,b=Path(tmp)/'a',Path(tmp)/'b'
            for p in (a,b):p.mkdir();e.save_json_atomic(p/'run.json',sig)
            e.fit(a,sig,r.make_model(43,'i3d'),rows,rows,batch)
            save=e.save_checkpoint
            def interrupt(path,state):
                if path.name=='resume.pt' and state['epoch']==2:raise RuntimeError('interrupted')
                save(path,state)
            with patch.object(e,'save_checkpoint',interrupt):
                with self.assertRaises(RuntimeError):e.fit(b,sig,r.make_model(43,'i3d'),rows,rows,batch)
            e.fit(b,sig,r.make_model(43,'i3d'),rows,rows,batch)
            one=torch.load(a/'resume.pt',weights_only=True);two=torch.load(b/'resume.pt',weights_only=True)
            self.assertTrue(all(torch.equal(v,two['model'][k]) for k,v in one['model'].items()))
            self.assertEqual(one['predictions_by_epoch'],two['predictions_by_epoch'])
            expected=[rows[i]['sample_id'] for i in np.random.default_rng(43).permutation(5)]
            self.assertEqual(one['history'][0]['order_sha256'],r.pilot.json_digest(expected))
        self.assertNotEqual(r.pilot.model_digest(r.make_model(43,'i3d')),r.pilot.model_digest(r.make_model(44,'i3d')))

    def test_reference_environment_mismatch_is_rejected(self):
        from tools.analyze_low_stability import reference_archive,require_reference_environment
        with zipfile.ZipFile(reference_archive()) as z:env=json.loads(z.read('coupled/run.json'))['environment']
        require_reference_environment(env)
        with self.assertRaisesRegex(ValueError,'Runtime differs'):require_reference_environment({**env,'torch':'different'})


if __name__=='__main__':unittest.main()
