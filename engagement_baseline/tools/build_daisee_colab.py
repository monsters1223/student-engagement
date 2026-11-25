"""Build the small reproducible DAiSEE Colab delivery, without videos/weights."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def build():
    files=['daisee_visual.py','24_prepare_daisee_features.py','25_train_daisee_colab.py',
           'cmose_standard_controls.py','data_protocol.py','configs/daisee_visual_v1.json',
           'tools/verify_daisee_results.py','colab/DAiSEE_Colab使用说明.md',
           'DAiSEE_第三步_Colab视觉训练方案_v1.md',
           'data/protocols/data_evaluation_protocol_v1/frozen.json',
           'data/protocols/data_evaluation_protocol_v1/daisee_main.csv']
    hashes={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in files}
    manifest={'version':'daisee_visual_bundle_v1','files':hashes}
    output=ROOT/'colab/daisee_visual_bundle_v1.zip'
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as z:
        for n in files:z.write(ROOT/n,'daisee_colab/'+n)
        z.writestr('daisee_colab/bundle_manifest.json',json.dumps(manifest,indent=2))
    bundle_hash=hashlib.sha256(output.read_bytes()).hexdigest()
    cells=[]
    def md(s):cells.append({'cell_type':'markdown','metadata':{},'source':s.splitlines(True)})
    def code(s):cells.append({'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':s.splitlines(True)})
    md('''# DAiSEE：固定视觉特征与9组类别平衡对照
先选择“运行时 → 更改运行时类型 → GPU”。先完成小样本检查，再运行完整实验。

数据快捷方式：My Drive/DAiSEE.zip。另将 daisee_visual_bundle_v1.zip 上传至 My Drive 根目录。
原始数据不修改；测试集不提取、不评价。此为固定ImageNet表征上的时序分类基线，并非端到端视频模型或新方法结果。

按单元格顺序运行。断线后重新运行前面的设置单元格；Drive缓存和完成轮次可复用。''')
    code('''from google.colab import drive
drive.mount('/content/drive')
from pathlib import Path
import os, sys, json, hashlib, shutil, zipfile, subprocess
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
DRIVE = Path('/content/drive/MyDrive')
SOURCE_ZIP = DRIVE/'DAiSEE.zip'
BUNDLE = DRIVE/'daisee_visual_bundle_v1.zip'
WORK = Path('/content/daisee_colab')
STORE = DRIVE/'daisee_visual_v1'
STORE.mkdir(exist_ok=True)
def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024), b''): h.update(chunk)
    return h.hexdigest()
def run(script, *args):
    subprocess.run([sys.executable, str(WORK/script), *map(str,args)], cwd=WORK, check=True)
if not SOURCE_ZIP.is_file():
    raise FileNotFoundError('无法读取 /content/drive/MyDrive/DAiSEE.zip。请确认快捷方式目标权限和Drive挂载；无需重新上传15GB数据。')
if not BUNDLE.is_file(): raise FileNotFoundError('请上传小代码包 daisee_visual_bundle_v1.zip 到 My Drive 根目录')
print('ZIP bytes:', SOURCE_ZIP.stat().st_size)
''')
    code(f'''EXPECTED_BUNDLE_SHA256 = {bundle_hash!r}
if digest(BUNDLE) != EXPECTED_BUNDLE_SHA256: raise ValueError('代码包版本不符，请使用与此笔记本配套的ZIP')
with zipfile.ZipFile(BUNDLE) as z:
    for n in z.namelist():
        target = (Path('/content')/n).resolve()
        if not target.is_relative_to(WORK): raise ValueError('Unsafe code bundle path')
    z.extractall('/content')
manifest = json.loads((WORK/'bundle_manifest.json').read_text())
for name, expected in manifest['files'].items():
    if digest(WORK/name) != expected: raise ValueError('代码包文件指纹不符: '+name)
import torch, torchvision, cv2, numpy as np
from packaging.version import Version
if Version(torch.__version__.split('+')[0]) < Version('2.5.1'): raise RuntimeError('需要 PyTorch >= 2.5.1；请使用较新的Colab GPU运行时')
if Version(torchvision.__version__.split('+')[0]) < Version('0.20.1'): raise RuntimeError('需要 torchvision >= 0.20.1')
if not torch.cuda.is_available(): raise RuntimeError('请切换到GPU运行时')
print('GPU:',torch.cuda.get_device_name(0))
print('Versions:',torch.__version__,torchvision.__version__,cv2.__version__,np.__version__)
print('不自动重装Torch；实际依赖版本会写入来源记录，恢复时必须一致。')
''')
    md('## 将原ZIP复制到Colab本地磁盘\n只复制一次，不完整解压视频。需要本地空闲空间容纳约15.33GB源包，另留4GiB余量。源包哈希核验可能需要数分钟；这一步尚未训练。')
    code('''LOCAL_ZIP = Path('/content/DAiSEE.zip')
EXPECTED_SIZE = 15325839041
EXPECTED_ZIP_SHA256 = 'e2b4db9c11625daa4a3969a403873e2853523da10fe44b147c573f744914b4b2'
if SOURCE_ZIP.stat().st_size != EXPECTED_SIZE: raise ValueError('源ZIP大小与已审计版本不同')
if not LOCAL_ZIP.exists():
    partial = LOCAL_ZIP.with_suffix('.zip.partial')
    required = EXPECTED_SIZE - (partial.stat().st_size if partial.exists() else 0) + 4*1024**3
    # Interrupted partial files are overwritten; reserve full copy space after removing only this known partial.
    if partial.exists(): partial.unlink()
    if shutil.disk_usage('/content').free < EXPECTED_SIZE + 4*1024**3: raise RuntimeError('Colab本地磁盘空间不足')
    print('正在复制原ZIP到Colab本地磁盘…', flush=True)
    shutil.copyfile(SOURCE_ZIP, partial)
    if digest(partial) != EXPECTED_ZIP_SHA256: raise ValueError('原ZIP指纹不符，不使用该数据版本')
    partial.replace(LOCAL_ZIP)
else:
    if LOCAL_ZIP.stat().st_size != EXPECTED_SIZE or digest(LOCAL_ZIP) != EXPECTED_ZIP_SHA256:
        raise ValueError('Colab本地已有ZIP与冻结源不同，请检查路径')
print('本地ZIP及SHA256核验通过')
''')
    md('## 先运行GPU小检查\n8条训练、16条验证，涵盖四类；9个小运行各2轮、每轮2次更新。只验证流程，不能作为完整数据成绩。首次下载显式ImageNet预训练权重；实际完整权重SHA256记录到缓存。')
    code('''run('24_prepare_daisee_features.py', '--archive', LOCAL_ZIP, '--cache', STORE/'smoke_features', '--smoke')
run('25_train_daisee_colab.py', '--cache', STORE/'smoke_features', '--output', STORE/'smoke_results', '--smoke')
run('tools/verify_daisee_results.py', '--output', STORE/'smoke_results', '--smoke')
print('GPU小检查通过。请查看上述输出，再运行后续完整实验。')
''')
    md('## 完整训练与验证特征缓存\n冻结ResNet-18，按固定32帧输出32×512特征，每视频一个可恢复分片。结果写Drive，断线后复用已核验分片。只处理5357条train及1429条validation。')
    code('''smoke_report = json.loads((STORE/'smoke_results/verification.json').read_text())
if smoke_report.get('status') != 'passed': raise RuntimeError('请先完成GPU小检查')
run('24_prepare_daisee_features.py', '--archive', LOCAL_ZIP, '--cache', STORE/'full_features')
''')
    md('## 完整9组训练\nCE、加权CE、平衡采样 × 种子42/43/44；batch32，每轮168次更新，上限30轮，patience5。训练时可从Drive的last.pt恢复到最后完整轮次，最佳轮次单独保存。验证分布保持自然分布。')
    code('''run('25_train_daisee_colab.py', '--cache', STORE/'full_features', '--output', STORE/'full_results')
run('tools/verify_daisee_results.py', '--output', STORE/'full_results')
summary = json.loads((STORE/'full_results/summary.json').read_text())
for r in summary['aggregation']:
    f = r['macro_f1']
    print(r['mode'], f"Macro-F1: {100*f['mean']:.2f} ± {100*f['sample_sd']:.2f}%")
''')
    md('## 下载结果供本地独立复核\n导出代码来源、缓存身份、完整验证预测、训练历史、最佳和恢复检查点。特征缓存保留在Drive，不放入下载包。')
    code('''result_root = STORE/'full_results'
report = json.loads((result_root/'verification.json').read_text())
if report.get('status') != 'passed': raise RuntimeError('完整结果尚未通过核验')
shutil.copyfile(WORK/'bundle_manifest.json', result_root/'bundle_manifest.json')
shutil.copyfile(WORK/'configs/daisee_visual_v1.json', result_root/'model_config.json')
for name in ['identity.json','complete.json']:
    shutil.copyfile(STORE/'full_features'/name, result_root/('features_'+name))
archive = shutil.make_archive('/content/daisee_visual_comparison_v1', 'zip', root_dir=result_root)
from google.colab import files
files.download(archive)
print('结果已打包；Drive中的缓存和训练检查点继续保留。')
''')
    nb={'nbformat':4,'nbformat_minor':5,'metadata':{'colab':{'name':'daisee_visual_v1.ipynb'},
        'accelerator':'GPU','kernelspec':{'name':'python3','display_name':'Python 3'},'language_info':{'name':'python'}},'cells':cells}
    path=ROOT/'colab/daisee_visual_v1.ipynb';path.write_text(json.dumps(nb,indent=2,ensure_ascii=False),encoding='utf-8')
    for i,c in enumerate(cells):
        if c['cell_type']=='code':compile(''.join(c['source']),f'cell{i}','exec')
    report={'bundle_sha256':bundle_hash,'bundle_bytes':output.stat().st_size,'files':len(files),
            'notebook_code_cells_compiled':sum(c['cell_type']=='code' for c in cells)}
    (ROOT/'colab/daisee_delivery_verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':build()
