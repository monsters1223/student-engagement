"""Build the approved nine-run visual A/B/C Colab package."""
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import build_emoe_multiepoch_colab as base

PATCH='cmose_visual_contrastive_patch_v1.zip'
NOTEBOOK='cmose_visual_contrastive_v1.ipynb'


def build():
    base.PATCH=PATCH
    base.FILES=tuple(dict.fromkeys((*base.PILOT_FILES,'37_train_visual_contrastive.py','visual_contrastive.py',
        'configs/cmose_visual_contrastive_v1.json','configs/baseline_pilot_v1.json',
        '18_prepare_baseline_inputs.py','cmose_visual.py',
        'tools/summarize_visual_contrastive.py','tools/summarize_visual_contrastive_results.py',
        'colab/CMOSE视觉ABC控制变量比较说明.md')))
    sha=base.write_patch()
    nb=base.notebook(base.digest(base.COLAB/base.BASE),sha);cells=nb['cells'][:3]
    cells[0]['source']=['# CMOSE视觉A/B/C：增强与联合监督对比学习\n',
        '将cmose_visual_contrastive_patch_v1.zip上传My Drive根目录，保留cmose_colab_bundle_v1.zip。无需旧模型。\n',
        '42/43/44 × ce/aug_ce/aug_supcon共九组。固定30完整轮，无早停；batch32原样本/64视图，每组7680更新。\n',
        '增强p=.5遮一个有效OpenFace块，I3D不变；C为CE+.1SupCon，温度.1。原始验证输入，Macro-F1/BA/最早轮次选模。不使用test。\n',
        'A也是双原视图普通CE，需要重训；不拿历史CE替代。额外投影计算单独报告。完整训练由用户在Colab GPU执行。\n']
    cells[1]['source']='''from pathlib import Path
from google.colab import drive
import hashlib, json, os, shutil, subprocess, sys, tempfile, zipfile
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import torch
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Device:', DEVICE, 'Torch:', torch.__version__)
if DEVICE == 'cuda': print(torch.cuda.get_device_name(0))
else: print('当前CPU只允许小检查；完整训练请切换GPU。')
drive.mount('/content/drive')
DRIVE=Path('/content/drive/MyDrive')
WORK=Path('/content')
STORE=DRIVE/'cmose_visual_contrastive_v1'/DEVICE
'''.splitlines(True)
    def add(code):cells.append(dict(cell_type='code',metadata={},source=code.splitlines(True),outputs=[],execution_count=None))
    add('''seeds=[42,43,44]
modes=['ce','aug_ce','aug_supcon']
def run_stage(stage):
    if stage not in ('smoke','training'): raise ValueError(stage)
    if stage=='training' and DEVICE!='cuda':
        raise RuntimeError('完整训练请先切换Colab GPU运行时，再从头运行笔记本。')
    if stage=='training':
        for seed in seeds:
            subprocess.run([sys.executable,'tools/summarize_visual_contrastive.py','--seed',str(seed),
                '--output',str(STORE/'smoke'/str(seed)),'--smoke'],cwd=project,check=True)
    flag=['--smoke'] if stage=='smoke' else []
    for seed in seeds:
        output=STORE/stage/str(seed)
        for mode in modes:
            print(stage,seed,mode,flush=True)
            subprocess.run([sys.executable,'37_train_visual_contrastive.py','--seed',str(seed),'--mode',mode,
                '--device',DEVICE,'--output',str(output),*flag],cwd=project,check=True)
        subprocess.run([sys.executable,'tools/summarize_visual_contrastive.py','--seed',str(seed),'--output',str(output),
            '--archive',str(STORE/stage/f'seed{seed}.zip'),*flag],cwd=project,check=True)
run_stage('smoke')
''')
    cells.append(dict(cell_type='markdown',metadata={},source=[
        '小检查每组8条train、16条validation、2轮，单独存储，不是研究成绩。以下单元才启动九组完整训练。\n',
        '每轮完成验证后保存恢复点；中断后从首单元顺序执行，恢复最近完整轮。环境/GPU/源码变化会拒绝混用，应保留旧结果并为整组另选空STORE。不要改温度、增强或损失权重。\n']))
    add("run_stage('training')")
    add('''subprocess.run([sys.executable,'tools/summarize_visual_contrastive_results.py','--root',str(STORE/'training')],cwd=project,check=True)
print((STORE/'training'/'视觉ABC结果分析.md').read_text(encoding='utf-8'))
archive=STORE/'cmose_visual_contrastive_comparison_v1.zip'
partial=archive.with_suffix('.partial')
with zipfile.ZipFile(partial,'w',compression=zipfile.ZIP_STORED) as z:
    for seed in seeds: z.write(STORE/'training'/f'seed{seed}.zip',f'seed{seed}.zip')
partial.replace(archive)
print('已保存',archive)
from google.colab import files
files.download(str(archive))
''')
    nb['cells']=cells
    (base.COLAB/NOTEBOOK).write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    print(PATCH,sha)


if __name__=='__main__':build()
