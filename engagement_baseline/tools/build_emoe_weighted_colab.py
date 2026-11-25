"""Package the two-seed replication without changing the frozen seed-42 delivery."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import build_emoe_multiepoch_colab as base
PATCH='cmose_emoe_weighted_patch_v1.zip'
def build():
    base.PATCH=PATCH
    base.FILES=(*base.PILOT_FILES,'30_train_cmose_emoe_weighted.py','cmose_emoe_weighted.py','configs/cmose_emoe_weighted_v1.json','tools/summarize_emoe_weighted.py',
                *(f'results/colab_group_disjoint_comparison_v1/{seed}/visual/{name}' for seed in (42,43,44) for name in ('validation.json','validation_predictions.json')))
    sha=base.write_patch()
    nb=base.notebook(base.digest(base.COLAB/base.BASE),sha)
    cells=nb['cells'][:3]
    cells[0]['source']=['# EMOE 类别加权监督对照\n','上传 cmose_emoe_weighted_patch_v1.zip 至 My Drive 根目录，保留 cmose_colab_bundle_v1.zip。选择 GPU，顺序执行。\n','六次训练：42/43/44 × uniform/routed 的类别加权 CE。每轮 train 8180、validation 1870；batch32、AdamW lr/wd 0.001、最多30轮、patience5。按验证 Macro-F1、平衡准确率、最早轮次选模。无测试集评价。已有普通 CE 结果保留；本次六组仅改变类别监督权重。\n','中断后重新顺序运行，恢复最近完整轮次。环境/GPU改变会拒绝混用，请保留旧结果并更换 STORE 目录重跑整组。\n']
    cells[1]['source']=[s.replace('cmose_emoe_multiepoch_v1','cmose_emoe_weighted_v1') for s in cells[1]['source']]
    def add(code): cells.append(dict(cell_type='code',metadata={},source=code.splitlines(True),outputs=[],execution_count=None))
    add("""seeds = [42,43,44]
modes = ['uniform','routed']
def run_stage(stage):
    if stage not in ('smoke','training'): raise ValueError(stage)
    for seed in seeds:
        output = STORE/stage/str(seed)
        flag = ['--smoke'] if stage == 'smoke' else []
        for mode in modes:
            print(stage, seed, mode, flush=True)
            subprocess.run([sys.executable,'30_train_cmose_emoe_weighted.py','--seed',str(seed),'--mode',mode,'--device',DEVICE,'--output',str(output),*flag],cwd=project,check=True)
        subprocess.run([sys.executable,'tools/summarize_emoe_weighted.py','--seed',str(seed),'--output',str(output),*flag,'--archive',str(STORE/stage/f'seed{seed}.zip')],cwd=project,check=True)
run_stage('smoke')
""")
    cells.append(dict(cell_type='markdown',metadata={},source=['小检查完成后运行完整训练。融合与有效专家使用相同训练类别权重，批目标按样本权重和归一化；验证仍使用普通CE。每组每轮保存各类预测数、模态子集指标、专家及路由诊断。结果与历史同种子视觉基线比较；内部视觉专家与独立视觉基线分别解释。\n']))
    add("run_stage('training')")
    add("""for seed in seeds:
    comparison = json.loads((STORE/'training'/str(seed)/'comparison.json').read_text())
    for mode,r in comparison['modes'].items():
        d=r['diagnostics']
        print(seed,mode,'best epoch',r['best_epoch'],'Macro-F1',d['overall']['macro_f1'],'VAT',d['by_mask']['V+A+T']['macro_f1'])
result_zip=STORE/'cmose_emoe_weighted_comparison_v1.zip'
partial=result_zip.with_suffix('.zip.partial')
with zipfile.ZipFile(partial,'w',compression=zipfile.ZIP_STORED) as archive:
    for seed in seeds: archive.write(STORE/'training'/f'seed{seed}.zip',f'seed{seed}.zip')
partial.replace(result_zip)
from google.colab import files
files.download(str(result_zip))
""")
    nb['cells']=cells
    target=base.COLAB/'cmose_emoe_weighted_v1.ipynb'
    target.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    print(PATCH,sha)
if __name__=='__main__': build()
