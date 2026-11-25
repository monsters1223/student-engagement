import importlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch

trainer=importlib.import_module('34_train_context_gate03')


class Fixed03RecoveryTests(unittest.TestCase):
    def test_tail_epoch_recovery_early_stop_and_all_V_skip(self):
        torch.set_num_threads(1);torch.manual_seed(5)
        data=dict(chunks=torch.randn(9,147,20),i3d=torch.randn(9,1024),chunk_mask=torch.ones(9,20,dtype=torch.bool),
                  audio=torch.randn(9,6),text=torch.randn(9,768),audio_mask=torch.tensor([True,False]*4+[False]),
                  text_mask=torch.tensor([True,False]*4+[False]),labels=torch.arange(9)%4)
        rows=[dict(sample_id=str(i),idx=i,modality_state='observed' if i%2==0 and i<8 else 'no_speech_marked') for i in range(9)]
        def batch(selected):return {k:v[[r['idx'] for r in selected]].clone() for k,v in data.items()}
        def model():
            torch.manual_seed(42)
            ref=trainer.pilot.inputs.CMOSEPilot(dict(hidden_dim=64,levels=3,kernel_size=3,dropout=.2),'visual')
            return trainer.ContextGate(ref,'third')
        sig=dict(device='cpu',mode='third',config=dict(seed=42,batch_size=4,max_epochs=5,patience=2,learning_rate=.001,weight_decay=.001))
        with tempfile.TemporaryDirectory(dir=trainer.ROOT/'results') as tmp:
            a,b=Path(tmp)/'a',Path(tmp)/'b'
            for folder in (a,b):folder.mkdir();trainer.save_json_atomic(folder/'run.json',sig)
            first=model();frozen={k:v.clone() for k,v in first.reference.state_dict().items()}
            expected=trainer.fit(a,sig,first,rows,rows[:8],batch)
            original=trainer.save_checkpoint
            def interrupt(path,state):
                if path.name=='resume.pt' and state['epoch']==2:raise RuntimeError('controlled interruption')
                original(path,state)
            with patch.object(trainer,'save_checkpoint',interrupt):
                with self.assertRaisesRegex(RuntimeError,'controlled interruption'):
                    trainer.fit(b,sig,model(),rows,rows[:8],batch)
            actual=trainer.fit(b,sig,model(),rows,rows[:8],batch)
            self.assertEqual(actual['metrics'],expected['metrics'])
            self.assertEqual(trainer.pilot.read_json(a/'history.json'),trainer.pilot.read_json(b/'history.json'))
            x=torch.load(a/'resume.pt',weights_only=True);y=torch.load(b/'resume.pt',weights_only=True)
            for key in ('model','best_model'):
                self.assertTrue(all(torch.equal(v,y[key][k]) for k,v in x[key].items()))
            for i,state in x['optimizer']['state'].items():
                self.assertTrue(all(torch.equal(v,y['optimizer']['state'][i][k]) for k,v in state.items()))
            for k,v in frozen.items():self.assertTrue(torch.equal(v,x['model']['reference.'+k]))
            self.assertTrue(trainer.completed(b,sig))
            (b/'best.pt').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError,'artifact changed'):trainer.completed(b,sig)
            noctx=Path(tmp)/'noctx';noctx.mkdir();trainer.save_json_atomic(noctx/'run.json',sig)
            only=[rows[i] for i in (1,3,5,7)]
            report=trainer.fit(noctx,sig,model(),only,rows[:8],batch)
            self.assertEqual(report['optimizer_updates'],0)
            self.assertEqual((report['epochs'],report['best_epoch']),(3,1))


if __name__=='__main__':unittest.main()
