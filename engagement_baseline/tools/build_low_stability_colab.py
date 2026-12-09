"""Build six-run confirmation package with immutable full seed42 reference."""
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import build_emoe_multiepoch_colab as base

PATCH='cmose_low_stability_patch_v1.zip'
NOTEBOOK='cmose_low_stability_v1.ipynb'


def build():
    # Read the existing patch inventory, do not regenerate or mutate the frozen v1 delivery.
    import zipfile
    with zipfile.ZipFile(base.COLAB/'cmose_low_engagement_patch_v1.zip') as z:previous=tuple(z.namelist())
    base.PATCH=PATCH
    base.FILES=tuple(dict.fromkeys((*previous,'41_train_low_stability.py','low_stability.py','configs/cmose_low_stability_v1.json',
        'data/low_stability_v1/quality.csv','data/low_stability_v1/quality_manifest.json','references/low_stability_v1/seed42.zip',
        'tools/verify_low_stability_runs.py','tools/analyze_low_stability.py','tools/plot_low_stability.py',
        'tools/export_low_stability.py','tools/audit_low_stability_download.py','tools/audit_low_engagement_return_v1.py',
        'colab/CMOSE低参与三种子与集成控制说明.md')))
    sha=base.write_patch();nb=base.notebook(base.digest(base.COLAB/base.BASE),sha);cells=nb['cells'][:3]
    cells[0]['source']=['# CMOSE低参与：43/44稳定性＋集成控制\n',
        '上传cmose_low_stability_patch_v1.zip至My Drive根目录，保留cmose_colab_bundle_v1.zip。新补丁含已核验42，绝不重训。\n',
        '选择与seed42匹配的Tesla T4运行时。只新增43/44 × coupled/i3d/openface六次30轮；冻结模型/CE/AP选模/.5操作点。\n',
        '固定循环同源ens2、完整PR/经验操作点、末轮30及原始质量分层。不加SAFE或使用test。\n']
    cells[1]['source']='''from pathlib import Path
from google.colab import drive
import hashlib, json, os, shutil, subprocess, sys, tempfile, zipfile
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import torch
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
PLOT_PYTHON=sys.executable
print('Device:',DEVICE,'Torch:',torch.__version__)
if DEVICE=='cuda': print(torch.cuda.get_device_name(0))
else: print('CPU仅允许小检查；完整训练需匹配seed42的GPU环境。')
drive.mount('/content/drive')
DRIVE=Path('/content/drive/MyDrive');WORK=Path('/content')
STORE=DRIVE/'cmose_low_stability_v1'/DEVICE
'''.splitlines(True)
    cells[2]['source']=[s.replace('cmose_emoe_epochs_','cmose_low_stability_') for s in cells[2]['source']]
    def add(kind,code):
        c=dict(cell_type=kind,metadata={},source=code.splitlines(True))
        if kind=='code':c.update(outputs=[],execution_count=None)
        cells.append(c)
    add('code','''def run_stage(stage):
    if stage not in ('smoke','training'): raise ValueError(stage)
    if stage=='training' and DEVICE!='cuda': raise RuntimeError('完整训练需Colab GPU；请从头顺序执行。')
    if stage=='training':
        subprocess.run([sys.executable,'tools/verify_low_stability_runs.py','--output',str(STORE/'smoke'),'--gate',DEVICE],cwd=project,check=True)
    output=STORE/stage;flag=['--smoke'] if stage=='smoke' else []
    for seed in (43,44):
        for model in ('coupled','i3d','openface'):
            print(stage,seed,model,flush=True)
            subprocess.run([sys.executable,'41_train_low_stability.py','--seed',str(seed),'--model',model,'--device',DEVICE,'--output',str(output),*flag],cwd=project,check=True)
    subprocess.run([sys.executable,'tools/analyze_low_stability.py','--output',str(output),*flag],cwd=project,check=True)
    subprocess.run([PLOT_PYTHON,'tools/plot_low_stability.py','--output',str(output)],cwd=project,check=True)
    archive=STORE/('smoke_controls.zip' if stage=='smoke' else 'cmose_low_stability_controls_v1.zip')
    subprocess.run([sys.executable,'tools/export_low_stability.py','--output',str(output),'--archive',str(archive),*flag],cwd=project,check=True)
run_stage('smoke')
''')
    add('markdown','''小检查仅8train/16val/2轮，六个新模型的结果不是研究成绩。seed42是冻结完整参考，仅为测试管线裁取相同16条验证样本；smoke不产生稳定性通过/失败结论。
下一单元完整训练六模型。中断后从头执行可恢复完整epoch；环境或来源变化会拒绝复用，保留现有目录。不要换seed/阈值/轮次补结果。
''')
    add('code',"run_stage('training')")
    add('code',"print((STORE/'training'/'稳定性与控制分析.md').read_text(encoding='utf-8'))\nfrom IPython.display import Image, display\ndisplay(Image(filename=str(STORE/'training'/'pr_best.png')))\ndisplay(Image(filename=str(STORE/'training'/'ap_history.png')))")
    add('code',"archive=STORE/'cmose_low_stability_controls_v1.zip'\nprint('已保存在Drive：',archive)\nfrom google.colab import files\nfiles.download(str(archive))")
    nb['cells']=cells
    (base.COLAB/NOTEBOOK).write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    print(PATCH,sha,flush=True)


if __name__=='__main__':build()
