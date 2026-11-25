"""Package six visual-only CE/LA runs; no pretrained reference files required."""
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import build_emoe_multiepoch_colab as base
PATCH='cmose_visual_prior_patch_v1.zip'


def build():
    base.PATCH=PATCH
    base.FILES=(*base.PILOT_FILES,'35_train_visual_prior.py','visual_prior.py',
        'configs/cmose_visual_prior_v1.json','tools/summarize_visual_prior.py')
    sha=base.write_patch()
    nb=base.notebook(base.digest(base.COLAB/base.BASE),sha)
    cells=nb['cells'][:3]
    cells[0]['source']=['# 视觉类别学习：普通CE与训练期logit adjustment\n',
        '上传cmose_visual_prior_patch_v1.zip到My Drive根目录，保留cmose_colab_bundle_v1.zip。无需旧视觉权重。\n',
        '六组：42/43/44 × ce/la。从相同随机初始化训练同一视觉编码器和四分类头，普通CE与tau=1训练期先验调整；推理用raw logits。只用train/validation，不评价测试。\n',
        '固定max30、patience5、batch32、AdamW lr/wd .001；以整体Macro-F1/BA/最早轮次选模。使用train8180的类别先验，不作强度搜索。\n']
    cells[1]['source']='''from pathlib import Path
from google.colab import drive
import hashlib, json, os, shutil, subprocess, sys, tempfile, zipfile
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import torch
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Device:', DEVICE, 'Torch:', torch.__version__)
if DEVICE == 'cuda': print(torch.cuda.get_device_name(0))
else: print('当前为CPU，完整训练可能较慢；可以改用GPU运行时。')
drive.mount('/content/drive')
DRIVE=Path('/content/drive/MyDrive')
WORK=Path('/content')
STORE=DRIVE/'cmose_visual_prior_v1'/DEVICE
'''.splitlines(True)
    def add(code):cells.append(dict(cell_type='code',metadata={},source=code.splitlines(True),outputs=[],execution_count=None))
    add('''seeds=[42,43,44]
modes=['ce','la']
def run_stage(stage):
    if stage not in ('smoke','training'): raise ValueError(stage)
    flag=['--smoke'] if stage=='smoke' else []
    for seed in seeds:
        output=STORE/stage/str(seed)
        for mode in modes:
            print(stage,seed,mode,flush=True)
            subprocess.run([sys.executable,'35_train_visual_prior.py','--seed',str(seed),'--mode',mode,
                '--device',DEVICE,'--output',str(output),*flag],cwd=project,check=True)
        subprocess.run([sys.executable,'tools/summarize_visual_prior.py','--seed',str(seed),'--output',str(output),
            '--archive',str(STORE/stage/f'seed{seed}.zip'),*flag],cwd=project,check=True)
run_stage('smoke')
''')
    cells.append(dict(cell_type='markdown',metadata={},source=['小检查完成后运行完整训练。GPU与CPU分别保存；环境变化不可接续同一组，保留旧结果并更换STORE空目录重跑。训练中断后从首单元顺序执行，恢复最近完成轮次。LA只在训练loss中加log先验，验证和预测不再校正。音频/文本可用性仅用于切片报告，视觉模型不使用它们。\n']))
    add("run_stage('training')")
    add('''for seed in seeds:
    result=json.loads((STORE/'training'/str(seed)/'comparison.json').read_text())
    for mode,r in result['modes'].items():
        print(seed,mode,'best',r['best_epoch'],'F1',r['metrics']['overall']['macro_f1'],
              'HD',r['metrics']['overall']['per_class'][0])
archive=STORE/'cmose_visual_prior_comparison_v1.zip'
partial=archive.with_suffix('.partial')
with zipfile.ZipFile(partial,'w',compression=zipfile.ZIP_STORED) as z:
    for seed in seeds:z.write(STORE/'training'/f'seed{seed}.zip',f'seed{seed}.zip')
partial.replace(archive)
from google.colab import files
files.download(str(archive))
''')
    nb['cells']=cells
    (base.COLAB/'cmose_visual_prior_v1.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    print(PATCH,sha)


if __name__=='__main__':build()
