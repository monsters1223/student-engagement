"""Build the approved low-engagement pilot notebook and source patch."""
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import build_emoe_multiepoch_colab as base

PATCH='cmose_low_engagement_patch_v1.zip'
NOTEBOOK='cmose_low_engagement_v1.ipynb'


def build():
    base.PATCH=PATCH
    base.FILES=tuple(dict.fromkeys((*base.PILOT_FILES,'40_train_low_engagement.py','cmose_low_engagement.py',
        'cmose_visual.py','18_prepare_baseline_inputs.py','data_protocol.py',
        'configs/baseline_pilot_v1.json','configs/cmose_low_engagement_pilot_v1.json',
        'research/2026-11-30_低参与边界核查/validation_boundary_cases.csv',
        'tools/summarize_low_engagement.py','tools/audit_low_engagement_download.py',
        'colab/CMOSE低参与独立分支pilot说明.md')))
    sha=base.write_patch();nb=base.notebook(base.digest(base.COLAB/base.BASE),sha);cells=nb['cells'][:3]
    cells[0]['source']=['# CMOSE低参与度：独立视觉分支pilot\n',
        '上传cmose_low_engagement_patch_v1.zip到My Drive根目录，保留cmose_colab_bundle_v1.zip。打开GPU运行时顺序执行，无需旧权重。\n',
        'seed42：耦合CE、I3D-only、OpenFace-only各30完整轮，随后固定等权概率平均。主指标低参与AP，统一0.5操作点。\n',
        '不加新loss/gate/增强，不用test；这次验证能力与互补，不保证涨分。\n']
    cells[1]['source']='''from pathlib import Path
from google.colab import drive
import hashlib, json, os, shutil, subprocess, sys, tempfile, zipfile
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import torch
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
print('Device:',DEVICE,'Torch:',torch.__version__)
if DEVICE=='cuda': print(torch.cuda.get_device_name(0))
else: print('CPU只允许小检查；完整训练请切换GPU。')
drive.mount('/content/drive')
DRIVE=Path('/content/drive/MyDrive')
WORK=Path('/content')
STORE=DRIVE/'cmose_low_engagement_pilot_v1'/DEVICE
'''.splitlines(True)
    # Keep the already checked base+patch extraction cell, changing only its temp prefix.
    cells[2]['source']=[s.replace('cmose_emoe_epochs_','cmose_low_pilot_') for s in cells[2]['source']]
    def add(kind,code):
        c=dict(cell_type=kind,metadata={},source=code.splitlines(True))
        if kind=='code':c.update(outputs=[],execution_count=None)
        cells.append(c)
    add('code','''models=['coupled','i3d','openface']
def run_stage(stage):
    if stage not in ('smoke','training'): raise ValueError(stage)
    if stage=='training' and DEVICE!='cuda':
        raise RuntimeError('完整训练请先切换Colab GPU，并从头顺序运行。')
    if stage=='training':
        subprocess.run([sys.executable,'tools/summarize_low_engagement.py','--output',str(STORE/'smoke'),'--smoke','--require-device',DEVICE],cwd=project,check=True)
    flag=['--smoke'] if stage=='smoke' else []
    output=STORE/stage
    for model in models:
        print(stage,model,flush=True)
        subprocess.run([sys.executable,'40_train_low_engagement.py','--model',model,'--device',DEVICE,'--output',str(output),*flag],cwd=project,check=True)
    archive=STORE/('smoke_evidence.zip' if stage=='smoke' else 'cmose_low_engagement_pilot_v1.zip')
    subprocess.run([sys.executable,'tools/summarize_low_engagement.py','--output',str(output),'--archive',str(archive),*flag],cwd=project,check=True)
run_stage('smoke')
''')
    add('markdown','''小检查仅8train/16val/2轮，不是研究成绩。下一单元启动三模型各30轮完整训练。
中断后从头顺序执行可恢复最近完整轮。环境/GPU/源码改变会拒绝混用；保留旧结果并为整组改用空STORE，不修改训练参数。
''')
    add('code',"run_stage('training')")
    add('code',"print((STORE/'training'/'低参与pilot结果分析.md').read_text(encoding='utf-8'))\nprint('配对案例：',STORE/'training'/'paired_cases.csv')")
    add('code','''archive=STORE/'cmose_low_engagement_pilot_v1.zip'
print('结果已保存在Drive：',archive)
from google.colab import files
files.download(str(archive))
''')
    nb['cells']=cells
    (base.COLAB/NOTEBOOK).write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    print(PATCH,sha,flush=True)


if __name__=='__main__':build()
