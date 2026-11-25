"""Bundle six audited checkpoints and masking inference code."""
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import build_emoe_multiepoch_colab as base
PATCH='cmose_emoe_gate_diagnosis_patch_v1.zip'


def build():
    payload={n:(ROOT/n).read_bytes() for n in (*base.PILOT_FILES,'32_diagnose_emoe_gate.py')}
    old=ROOT/'results/colab_emoe_multiepoch_comparison_v1/cmose_emoe_multiepoch_comparison_v1.zip'
    supplemental=ROOT/'results/colab_emoe_multiseed_comparison_v1/cmose_emoe_multiseed_comparison_v1.zip'
    origins={}
    with zipfile.ZipFile(supplemental) as outer:
        for seed in (42,43,44):
            raw=old.read_bytes() if seed==42 else outer.read(f'seed{seed}.zip')
            origins[str(seed)]=hashlib.sha256(raw).hexdigest()
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                comparison=json.loads(archive.read('comparison.json'))
                for mode in ('routed',):
                    for name in ('best.pt','validation.json','validation_predictions.json'):
                        data=archive.read(f'{mode}/{name}')
                        assert hashlib.sha256(data).hexdigest()==comparison['verified_file_sha256'][f'{mode}/{name}']
                        payload[f'diagnosis_inputs/{seed}/{mode}/{name}']=data
    manifest=dict(origins=origins,files={n:hashlib.sha256(b).hexdigest() for n,b in payload.items()})
    payload['diagnosis_inputs/manifest.json']=json.dumps(manifest,indent=2).encode()
    patch=base.COLAB/PATCH
    with zipfile.ZipFile(patch.with_suffix('.partial'),'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name,data in payload.items():z.writestr(name,data)
    patch.with_suffix('.partial').replace(patch)
    base.PATCH=PATCH
    nb=base.notebook(base.digest(base.COLAB/base.BASE),base.digest(patch))
    cells=nb['cells'][:3]
    cells[0]['source']=['# EMOE 固定模型门控替换诊断\n',
        '上传 cmose_emoe_gate_diagnosis_patch_v1.zip 至 My Drive 根目录，保留 cmose_colab_bundle_v1.zip。补丁已含三个路由最佳模型，无需上传旧结果。\n',
        '种子42/43/44的routed；对同一批424条VAT验证样本比较原学习门控、强制均匀门控和仅V输入。仅改变推理门控并不等价于训练等权模型。无训练、无重新选模、无测试集评价。人工遮蔽不等同于自然缺失，结果只用于诊断。\n']
    cells[1]['source']=[s.replace('cmose_emoe_multiepoch_v1','cmose_emoe_gate_diagnosis_v1') for s in cells[1]['source']]
    def code(s):cells.append(dict(cell_type='code',metadata={},source=s.splitlines(True),outputs=[],execution_count=None))
    code('''def run_stage(stage):
    if stage not in ('smoke','diagnosis'): raise ValueError(stage)
    flag=['--smoke'] if stage=='smoke' else []
    subprocess.run([sys.executable,'32_diagnose_emoe_gate.py','--device',DEVICE,
                    '--output',str(STORE/stage),'--archive',str(STORE/('gate_'+stage+'.zip')),*flag],cwd=project,check=True)
run_stage('smoke')
''')
    code("run_stage('diagnosis')")
    code('''result=json.loads((STORE/'diagnosis/comparison.json').read_text())
for name,r in result['runs'].items():
    print(name,{c:round(d['fusion']['macro_f1']*100,2) for c,d in r['metrics'].items()})
from google.colab import files
files.download(str(STORE/'gate_diagnosis.zip'))
''')
    nb['cells']=cells
    (base.COLAB/'cmose_emoe_gate_diagnosis_v1.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    print(patch,patch.stat().st_size,base.digest(patch))


if __name__=='__main__':build()
