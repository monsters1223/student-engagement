import importlib.util
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from unittest.mock import patch
import hashlib
import json
from daisee_visual import TemporalHead, freeze_encoder, extract_frames, save_feature, load_feature, seed_all


class DAiSEETests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.temp_root=Path(__file__).resolve().parents[1]/'results/daisee_local_checks'
        self.temp_root.mkdir(parents=True,exist_ok=True)

    def test_freeze_buffers_and_chunked_features(self):
        encoder = freeze_encoder(torch.nn.Sequential(torch.nn.Conv2d(3, 512, 1),
            torch.nn.BatchNorm2d(512), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten()))
        before = {k:v.clone() for k,v in encoder.state_dict().items()}
        frames = torch.randn(32, 3, 4, 4)
        a = extract_frames(encoder, frames, 'cpu', 5)
        b = extract_frames(encoder, frames, 'cpu', 8)
        np.testing.assert_allclose(a,b,rtol=1e-5,atol=1e-6)
        self.assertEqual(a.shape,(32,512))
        for k,v in encoder.state_dict().items():
            self.assertTrue(torch.equal(v,before[k]))
        self.assertFalse(any(p.requires_grad for p in encoder.parameters()))

    def test_cache_rejects_different_source_and_corruption(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as t:
            path=Path(t)/'one.npz'
            x=np.zeros((32,512),np.float32)
            save_feature(path,x,{'sample_id':'one','source':'a'})
            np.testing.assert_array_equal(load_feature(path,{'sample_id':'one','source':'a'}),x)
            with self.assertRaises(ValueError):load_feature(path,{'sample_id':'one','source':'b'})
            path.write_bytes(b'corrupt')
            with self.assertRaises(ValueError):load_feature(path,{'sample_id':'one','source':'a'})

    def test_decode_count_mismatch_rejected(self):
        import daisee_visual as v
        class Archive:
            def read(self,name):return b'video'
        class Capture:
            def __init__(self,*args):self.n=0
            def grab(self):self.n+=1;return self.n<=2
            def retrieve(self):return True,np.zeros((4,4,3),np.uint8)
            def release(self):pass
        row={'sample_id':'fake','zip_member':'x','sha256':hashlib.sha256(b'video').hexdigest(),
             'frame_indices_32':json.dumps([0,1]*16),'decoded_frames':'3','extension':'.avi'}
        with patch('cv2.VideoCapture',Capture):
            with self.assertRaisesRegex(ValueError,'Decoded count differs'):
                v.decode_clip(Archive(),row,self.temp_root)

    def test_training_resume_and_same_initialization(self):
        spec=importlib.util.spec_from_file_location('train_daisee',Path(__file__).resolve().parents[1]/'25_train_daisee_colab.py')
        m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
        rng=np.random.default_rng(4)
        x=rng.normal(size=(8,32,512)).astype(np.float32)
        y=np.array([0,1,2,2,2,3,3,3])
        rows=[{'sample_id':str(i),'label_id':str(v)} for i,v in enumerate(y)]
        vrows=[{**r,'sample_id':'v'+r['sample_id']} for r in rows]
        config={'batch_size':4,'epochs':3,'patience':5,'lr':.001,'weight_decay':.001,'dropout':.2}
        with tempfile.TemporaryDirectory(dir=self.temp_root) as t:
            root=Path(t)
            for mode in ['ce','weighted','sampler']:
                full=m.train_run(x,y,rows,x,y,vrows,config,mode,42,root/(mode+'full'),'cpu',{'source':'test'})
                m.train_run(x,y,rows,x,y,vrows,config,mode,42,root/(mode+'resume'),'cpu',{'source':'test'},stop_after=1)
                resumed=m.train_run(x,y,rows,x,y,vrows,config,mode,42,root/(mode+'resume'),'cpu',{'source':'test'})
                self.assertEqual(full,resumed)
                full_ck=torch.load(root/(mode+'full')/'last.pt',weights_only=False)
                resume_ck=torch.load(root/(mode+'resume')/'last.pt',weights_only=False)
                self.assertEqual(full_ck['history'],resume_ck['history'])
                for key in full_ck['model']:
                    self.assertTrue(torch.equal(full_ck['model'][key],resume_ck['model'][key]))
                    self.assertTrue(torch.equal(full_ck['best_state'][key],resume_ck['best_state'][key]))
                with self.assertRaises(ValueError):
                    m.train_run(x,y,rows,x,y,vrows,config,mode,43,root/(mode+'full'),'cpu',{'source':'test'})
            ck=[torch.load(root/(mode+'full')/'last.pt',weights_only=False) for mode in ['ce','weighted','sampler']]
            self.assertEqual(len({s['identity']['initial_state_sha256'] for s in ck}),1)


if __name__=='__main__':unittest.main()
