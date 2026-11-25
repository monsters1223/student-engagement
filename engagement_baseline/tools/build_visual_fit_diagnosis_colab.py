"""Bundle six audited visual best models for a single train/validation diagnosis."""
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import build_emoe_multiepoch_colab as base
PATCH='cmose_visual_fit_diagnosis_patch_v1.zip'


def build():
    files=(*base.PILOT_FILES,'35_train_visual_prior.py','visual_prior.py','configs/cmose_visual_prior_v1.json',
           'tools/summarize_visual_prior.py','36_diagnose_visual_fit.py')
    payload={n:(ROOT/n).read_bytes() for n in files}
    source=ROOT/'results/colab_visual_prior_comparison_v1/cmose_visual_prior_comparison_v1.zip'
    with zipfile.ZipFile(source) as outer:
        for seed in (42,43,44):
            with zipfile.ZipFile(io.BytesIO(outer.read(f'seed{seed}.zip'))) as z:
                verified=json.loads(z.read('comparison.json'))['verified_file_sha256']
                for mode in ('ce','la'):
                    for name in ('best.pt','validation.json','validation_predictions.json'):
                        data=z.read(f'{mode}/{name}')
                        assert hashlib.sha256(data).hexdigest()==verified[f'{mode}/{name}']
                        payload[f'visual_fit_inputs/{seed}/{mode}/{name}']=data
    manifest=dict(source_archive_sha256=base.digest(source),files={n:hashlib.sha256(b).hexdigest() for n,b in payload.items()})
    payload['visual_fit_inputs/manifest.json']=json.dumps(manifest,indent=2).encode()
    patch=base.COLAB/PATCH
    with zipfile.ZipFile(patch.with_suffix('.partial'),'w',compression=zipfile.ZIP_DEFLATED) as z:
        for n,b in payload.items():z.writestr(n,b)
    patch.with_suffix('.partial').replace(patch)
    base.PATCH=PATCH
    nb=base.notebook(base.digest(base.COLAB/base.BASE),base.digest(patch));cells=nb['cells'][:3]
    cells[0]['source']=['# 已有视觉模型：训练集/验证集逐类诊断\n',
        '上传cmose_visual_fit_diagnosis_patch_v1.zip至My Drive根目录，保留cmose_colab_bundle_v1.zip。已含六个最佳模型，不需旧权重。\n',
        '只在已选定的CE/LA最佳模型上分别推理train8180和validation1870，无训练、调参、重新选模或测试集评价。检查HD在训练集是否学会及其泛化差距。\n']
    cells[1]['source']='''from pathlib import Path
from google.colab import drive
import hashlib,json,os,shutil,subprocess,sys,tempfile,zipfile
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import torch
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
print('Inference device',DEVICE,'Torch',torch.__version__)
drive.mount('/content/drive')
DRIVE=Path('/content/drive/MyDrive');WORK=Path('/content')
STORE=DRIVE/'cmose_visual_fit_diagnosis_v1'/DEVICE
'''.splitlines(True)
    def add(s):cells.append(dict(cell_type='code',metadata={},source=s.splitlines(True),outputs=[],execution_count=None))
    add('''def run_stage(stage):
    if stage not in ('smoke','diagnosis'):raise ValueError(stage)
    flag=['--smoke'] if stage=='smoke' else []
    subprocess.run([sys.executable,'36_diagnose_visual_fit.py','--device',DEVICE,'--output',str(STORE/stage),
                    '--archive',str(STORE/('visual_fit_'+stage+'.zip')),*flag],cwd=project,check=True)
run_stage('smoke')
''')
    add("run_stage('diagnosis')")
    add('''result=json.loads((STORE/'diagnosis/comparison.json').read_text())
for name,r in result['runs'].items():
    print(name,{split:r[split]['metrics']['overall']['per_class'][0] for split in ('train','validation')})
from google.colab import files
files.download(str(STORE/'visual_fit_diagnosis.zip'))
''')
    nb['cells']=cells
    (base.COLAB/'cmose_visual_fit_diagnosis_v1.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    print(PATCH,patch.stat().st_size,base.digest(patch))


if __name__=='__main__':build()
