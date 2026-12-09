"""Package raw OpenFace sources plus the independent frame-order Colab patch."""
import json
import sys
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from tools import build_emoe_multiepoch_colab as base
from cmose_frame_inputs import SOURCE_FILES,verify_source

PATCH='cmose_frame_order_patch_v1.zip'
SOURCE='cmose_frame_order_sources_v1.zip'
NOTEBOOK='cmose_frame_order_v1.ipynb'


def build():
    expected_sources=verify_source()
    source=base.COLAB/SOURCE
    # Reuse only after every contained source hash is checked against original metadata.
    names={f'data/cmose_cache/openface_v1/{n}' for n in SOURCE_FILES}
    reuse=False
    if source.exists():
        with zipfile.ZipFile(source) as z:
            reuse=len(z.namelist())==len(names) and set(z.namelist())==names and all(
                __import__('hashlib').sha256(z.read('data/cmose_cache/openface_v1/'+n)).hexdigest()==h for n,h in expected_sources.items())
    if not reuse:
        partial=source.with_suffix('.zip.partial')
        with zipfile.ZipFile(partial,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for n in SOURCE_FILES:z.write(ROOT/'data/cmose_cache/openface_v1'/n,'data/cmose_cache/openface_v1/'+n)
        partial.replace(source)
    # Carry unchanged CE engine and its fingerprint dependencies; leave previous delivery untouched.
    previous=base.COLAB/'cmose_visual_contrastive_patch_v1.zip'
    with zipfile.ZipFile(previous) as z:previous_files=z.namelist()
    base.PATCH=PATCH
    base.FILES=tuple(dict.fromkeys((*previous_files,'38_prepare_frame_order.py','39_train_frame_order.py',
        'cmose_frame_order.py','cmose_frame_inputs.py','configs/cmose_frame_order_v1.json',
        'tools/summarize_frame_order.py','colab/CMOSE逐帧输入与段内顺序验证说明.md')))
    patch_hash=base.write_patch();source_hash=base.digest(source)
    nb=base.notebook(base.digest(base.COLAB/base.BASE),patch_hash);cells=nb['cells'][:3]
    cells[0]['source']=['# CMOSE逐帧输入与段内顺序验证\n',
        'My Drive根目录保留cmose_colab_bundle_v1.zip，上传cmose_frame_order_patch_v1.zip和cmose_frame_order_sources_v1.zip。无需旧权重或上一轮补丁。\n',
        'statistics / ordered / within_shuffle × 42/43/44共9组。全部普通双视图CE，无增强/对比/上下文。固定30完整轮，batch32，每组7680更新。\n',
        '先小样本准备及GPU检查，再完整train/validation缓存准备及训练；不对test构建逐帧输入。CPU只允许smoke。\n',
        '逐帧49×160，统计147×20；帧序对照保持每段同一观测值集合与缺失位置。统计对逐帧并非等参数/等计算比较，不能直接断言信息损失为唯一瓶颈。\n']
    cells[1]['source']='''from pathlib import Path
from google.colab import drive
import hashlib, json, os, shutil, subprocess, sys, tempfile, zipfile
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import torch
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
print('Device',DEVICE,'Torch',torch.__version__)
if DEVICE=='cuda':print(torch.cuda.get_device_name(0))
else:print('CPU仅运行小检查，完整训练请切换GPU。')
drive.mount('/content/drive')
DRIVE=Path('/content/drive/MyDrive')
WORK=Path('/content')
STORE=DRIVE/'cmose_frame_order_v1'/DEVICE
'''.splitlines(True)
    def add(code):cells.append(dict(cell_type='code',metadata={},source=code.splitlines(True),outputs=[],execution_count=None))
    add(f'''source_name={SOURCE!r}
source_hash={source_hash!r}
local_source=workdir/source_name
shutil.copyfile(DRIVE/source_name,local_source)
if file_sha(local_source)!=source_hash:raise ValueError('逐帧来源ZIP版本不匹配')
with zipfile.ZipFile(local_source) as z:
    expected_names={sorted(names)!r}
    if set(z.namelist())!=set(expected_names) or len(z.namelist())!=len(expected_names):raise ValueError('来源包成员异常')
    z.extractall(project)
print('逐帧来源包已校验')
''')
    add('''seeds=[42,43,44]
variants=['statistics','ordered','within_shuffle']
def run_stage(stage):
    if stage not in ('smoke','training'):raise ValueError(stage)
    if stage=='training' and DEVICE!='cuda':raise RuntimeError('完整准备和训练需要Colab GPU运行时；CPU只允许小检查。')
    if stage=='training':
        for seed in seeds:
            subprocess.run([sys.executable,'tools/summarize_frame_order.py','--output',str(STORE/'smoke'/str(seed)),
                '--seed',str(seed),'--inputs',str(STORE/'inputs/smoke'),'--smoke'],cwd=project,check=True)
    flag=['--smoke'] if stage=='smoke' else []
    inputs=STORE/'inputs'/stage
    subprocess.run([sys.executable,'38_prepare_frame_order.py','--output',str(inputs),*flag],cwd=project,check=True)
    for seed in seeds:
        output=STORE/stage/str(seed)
        for variant in variants:
            print(stage,seed,variant,flush=True)
            subprocess.run([sys.executable,'39_train_frame_order.py','--seed',str(seed),'--variant',variant,
                '--device',DEVICE,'--inputs',str(inputs),'--output',str(output),*flag],cwd=project,check=True)
        subprocess.run([sys.executable,'tools/summarize_frame_order.py','--output',str(output),'--seed',str(seed),
            '--inputs',str(inputs),'--archive',str(STORE/stage/f'seed{seed}.zip'),*flag],cwd=project,check=True)
run_stage('smoke')
''')
    cells.append(dict(cell_type='markdown',metadata={},source=[
        '小检查每组8条train/16条validation/2轮，使用独立smoke归一化，不是研究成绩。通过后运行以下单元，在Colab准备完整8180/1870缓存并只拟合train scaler，再训练九组。\n',
        '结果与输入缓存保存在Drive；中断后从头运行笔记本即可复用校验通过缓存并恢复最近完整epoch。环境/源码/配置变化需保留原目录并为整组选择新空STORE。\n']))
    add("run_stage('training')")
    add('''subprocess.run([sys.executable,'tools/summarize_frame_order.py','--output',str(STORE/'training'),'--aggregate'],cwd=project,check=True)
print((STORE/'training/逐帧顺序结果分析.md').read_text(encoding='utf-8'))
archive=STORE/'cmose_frame_order_comparison_v1.zip'
partial=archive.with_suffix('.partial')
with zipfile.ZipFile(partial,'w',compression=zipfile.ZIP_STORED) as z:
    for seed in seeds:z.write(STORE/'training'/f'seed{seed}.zip',f'seed{seed}.zip')
partial.replace(archive)
from google.colab import files
print('已保存',archive)
files.download(str(archive))
''')
    nb['cells']=cells
    (base.COLAB/NOTEBOOK).write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    print('Built',PATCH,patch_hash,'source',source.stat().st_size,source_hash,flush=True)

if __name__=='__main__':build()
