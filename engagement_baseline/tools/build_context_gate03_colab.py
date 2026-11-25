"""Build versioned frozen-reference context-strength experiment delivery."""
import hashlib
import json
import sys
import zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import build_emoe_multiepoch_colab as base
PATCH='cmose_context_gate03_patch_v1.zip'


def build():
    files=(*base.PILOT_FILES,'34_train_context_gate03.py','cmose_context_gate03.py',
           'configs/cmose_context_gate03_v1.json','tools/summarize_context_gate03.py')
    payload={n:(ROOT/n).read_bytes() for n in files}
    refs={}
    for seed in (42,43,44):
        folder=ROOT/f'results/colab_group_disjoint_comparison_v1/{seed}/visual'
        report=json.loads((folder/'validation.json').read_text())
        staged=json.loads((ROOT/f'results/colab_standard_controls_comparison_v1/{seed}/staged_ce/validation.json').read_text())
        origin=staged['signature']['reference_provenance']
        assert origin['signature']==report['signature'] and origin['best_epoch']==report['best_epoch']
        predictions=(folder/'validation_predictions.json').read_bytes()
        payload[f'context_gate_inputs/{seed}/validation_predictions.json']=predictions
        refs[str(seed)]=dict(sha256=origin['best_sha256'],signature=report['signature'],epoch=report['best_epoch'],
            prediction_sha256=hashlib.sha256(predictions).hexdigest(),reference_epochs=report['epochs'],
            reference_updates=report['updates'],reference_macro_f1=report['validation']['macro_f1'])
    payload['context_gate_inputs/references.json']=json.dumps(refs,indent=2).encode()
    patch=base.COLAB/PATCH
    with zipfile.ZipFile(patch.with_suffix('.partial'),'w',compression=zipfile.ZIP_DEFLATED) as z:
        for n,b in payload.items():z.writestr(n,b)
    patch.with_suffix('.partial').replace(patch)
    base.PATCH=PATCH
    nb=base.notebook(base.digest(base.COLAB/base.BASE),base.digest(patch))
    cells=nb['cells'][:3]
    cells[0]['source']=['# 视觉参照：固定0.3强度控制\n',
        '上传cmose_context_gate03_patch_v1.zip至My Drive根目录，保留cmose_colab_bundle_v1.zip。选择GPU，顺序执行。\n',
        '种子42/43/44 × 固定g=0.3，共3组第二阶段训练。复用已有视觉最佳权重，视觉模型不重训。普通融合CE，max30、patience5、batch32、AdamW lr/wd .001。整体验证Macro-F1/BA/最早轮次选模，无测试评价。\n',
        '这是借鉴样本级门控的候选结构，不是完整EMOE，也不预设新颖性。已有full/half/learned结果保留，本次只补固定0.3，不搜索其他强度。\n']
    cells[1]['source']=[s.replace('cmose_emoe_multiepoch_v1','cmose_context_gate03_v1') for s in cells[1]['source']]
    def add(code):cells.append(dict(cell_type='code',metadata={},source=code.splitlines(True),outputs=[],execution_count=None))
    add('''# 复用历史视觉最佳权重，先校验全部三个，再启动训练。
REFERENCE_STORE = DRIVE/'cmose_experiment_results'
refs=json.loads((project/'context_gate_inputs/references.json').read_text())
for seed in (42,43,44):
    source=REFERENCE_STORE/f'group_disjoint_visual_seed{seed}_multiepoch_v1'/'best.pt'
    if not source.is_file():
        raise FileNotFoundError(f'缺少已有视觉权重：{source}。若移动过旧目录，请修改REFERENCE_STORE；无需重新训练。')
    local=project/f'context_gate_inputs/{seed}/best.pt'
    shutil.copyfile(source,local)
    if file_sha(local)!=refs[str(seed)]['sha256']:
        raise ValueError(f'seed{seed}视觉权重与已归档实验不匹配，请使用原best.pt')
print('三个视觉参照已核验。')
''')
    add('''seeds=[42,43,44]
modes=['third']
def run_stage(stage):
    if stage not in ('smoke','training'): raise ValueError(stage)
    flag=['--smoke'] if stage=='smoke' else []
    for seed in seeds:
        output=STORE/stage/str(seed)
        for mode in modes:
            print(stage,seed,mode,flush=True)
            subprocess.run([sys.executable,'34_train_context_gate03.py','--seed',str(seed),'--mode',mode,
                            '--device',DEVICE,'--output',str(output),*flag],cwd=project,check=True)
        subprocess.run([sys.executable,'tools/summarize_context_gate03.py','--seed',str(seed),'--output',str(output),
                        '--archive',str(STORE/stage/f'seed{seed}.zip'),*flag],cwd=project,check=True)
run_stage('smoke')
''')
    cells.append(dict(cell_type='markdown',metadata={},source=['小检查通过后运行训练。每轮原子保存，断开后从首单元顺序运行恢复最近完成轮次；环境/GPU或来源变化拒绝混用，请保留旧结果并更换STORE空目录重跑。固定门0.3，不含熵/蒸馏/类别权重。无上下文样本严格保持视觉输出；全批无上下文时跳过优化器更新并记录。\n']))
    add("run_stage('training')")
    add('''for seed in seeds:
    result=json.loads((STORE/'training'/str(seed)/'comparison.json').read_text())
    for mode,r in result['modes'].items():
        print(seed,mode,'best',r['best_epoch'],'F1',r['metrics']['overall']['fusion']['macro_f1'],
              'VAT',r['metrics']['VAT']['fusion']['macro_f1'])
archive=STORE/'cmose_context_gate03_comparison_v1.zip'
partial=archive.with_suffix('.partial')
with zipfile.ZipFile(partial,'w',compression=zipfile.ZIP_STORED) as z:
    for seed in seeds:z.write(STORE/'training'/f'seed{seed}.zip',f'seed{seed}.zip')
partial.replace(archive)
from google.colab import files
files.download(str(archive))
''')
    nb['cells']=cells
    (base.COLAB/'cmose_context_gate03_v1.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    print(PATCH,patch.stat().st_size,base.digest(patch))


if __name__=='__main__':build()
