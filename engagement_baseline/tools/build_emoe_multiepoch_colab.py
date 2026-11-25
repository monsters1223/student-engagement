"""Build the complete-training-set, seed-42 EMOE Colab delivery."""
import json
import sys
from pathlib import Path
from textwrap import dedent
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.build_emoe_pilot_colab import BASE, COLAB, FILES as PILOT_FILES, digest

PATCH = 'cmose_emoe_multiepoch_patch_v1.zip'
REFERENCE = 'results/colab_group_disjoint_comparison_v1/42/visual/'
FILES = (*PILOT_FILES, '28_train_cmose_emoe_multiepoch.py',
         'configs/cmose_emoe_multiepoch_v1.json', 'tools/summarize_emoe_multiepoch.py',
         REFERENCE+'validation.json', REFERENCE+'validation_predictions.json')


def write_patch():
    target = COLAB/PATCH
    partial = target.with_suffix('.zip.partial')
    with zipfile.ZipFile(partial, 'w') as archive:
        for name in FILES:
            entry = zipfile.ZipInfo(name, (2026,11,20,0,0,0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, (ROOT/name).read_bytes())
    partial.replace(target)
    return digest(target)


def notebook(base_hash, patch_hash):
    cells = []
    def add(kind, content):
        cell = dict(cell_type=kind, metadata={}, source=dedent(content).strip().splitlines(True))
        if kind == 'code':
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add('markdown', '''
        # CMOSE · EMOE 完整训练集多轮开发对照

        将 `cmose_emoe_multiepoch_patch_v1.zip` 上传到 My Drive 根目录，保留 `cmose_colab_bundle_v1.zip`，选择 GPU 运行时后顺序运行。

        固定 seed 42；四组分别为等权融合、学习路由、路由加平衡、完整 EMOE。每轮遍历 8,180 条训练样本，验证集 1,870 条。batch 32、AdamW lr=0.001、weight decay=0.001、最多 30 轮、连续 5 轮无提升早停。按验证 Macro-F1、Balanced Accuracy、最早轮次选模。训练沿用普通 CE，未加入类别重加权或采样。

        本轮用于诊断完整预算下的学习行为。正式结论仍需种子 42/43/44，测试集本轮不评价。
    ''')
    add('code', '''
        from pathlib import Path
        from google.colab import drive
        import hashlib, json, os, shutil, subprocess, sys, tempfile, zipfile
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('请在「运行时 → 更改运行时类型」中选择 GPU。')
        print('GPU', torch.cuda.get_device_name(0), 'Torch', torch.__version__)
        drive.mount('/content/drive')
        DRIVE = Path('/content/drive/MyDrive')
        WORK = Path('/content')
        STORE = DRIVE/'cmose_emoe_multiepoch_v1'
        DEVICE = 'cuda'
    ''')
    add('code', f'''
        expected = { {BASE:base_hash, PATCH:patch_hash}!r}
        workdir = Path(tempfile.mkdtemp(prefix='cmose_emoe_epochs_', dir=WORK))
        project = workdir/'cmose_colab'
        def file_sha(path):
            h = hashlib.sha256()
            with path.open('rb') as stream:
                for chunk in iter(lambda: stream.read(4*1024**2), b''):
                    h.update(chunk)
            return h.hexdigest()
        for filename, folder in [('{BASE}',workdir), ('{PATCH}',project)]:
            source = DRIVE/filename
            if not source.is_file():
                raise FileNotFoundError(f'My Drive 根目录缺少 {{filename}}')
            local = workdir/filename
            shutil.copyfile(source, local)
            if file_sha(local) != expected[filename]:
                raise ValueError(f'请使用配套版本的 ZIP：{{filename}}')
            with zipfile.ZipFile(local) as archive:
                archive.extractall(folder)
        STORE.mkdir(parents=True, exist_ok=True)
        print('两个包已校验，结果目录', STORE)
    ''')
    add('markdown', '''
        ## 先做 GPU 小检查

        四组各用 8 条训练、16 条验证样本运行 2 轮，并核验每轮预测、选模和检查点。它们单独保存到 smoke 目录，不参与正式结果。
    ''')
    add('code', '''
        modes = ['uniform', 'routed', 'balance', 'full']
        def run_stage(stage):
            if stage not in ('smoke','training'):
                raise ValueError(stage)
            output = STORE/stage
            flag = ['--smoke'] if stage == 'smoke' else []
            for mode in modes:
                print(f'{stage} · {mode}', flush=True)
                subprocess.run([sys.executable, '28_train_cmose_emoe_multiepoch.py',
                                '--output', str(output), '--mode', mode, '--device', DEVICE, *flag],
                               cwd=project, check=True)
            args = [sys.executable, 'tools/summarize_emoe_multiepoch.py', '--output', str(output), *flag]
            if stage == 'training':
                args.extend(['--archive', str(STORE/'cmose_emoe_multiepoch_comparison_v1.zip')])
            subprocess.run(args, cwd=project, check=True)
        run_stage('smoke')
    ''')
    add('markdown', '''
        ## 四组完整训练集对照

        路由平衡约束模态权重；它不等同于类别平衡。full 在 balance 上加入蒸馏，以观察小预算中较弱的蒸馏作用在多轮训练中是否改变。

        每轮完整验证后原子保存恢复点。运行时中断后，重新运行本笔记本即可从最近完成的一轮继续，未完成的一轮重跑。已完成的设置核验后复用。环境版本、GPU 型号、代码或配置变化会拒绝混用；保留原结果并使用新的 STORE 目录重跑整组，不覆盖旧目录。
    ''')
    add('code', "run_stage('training')")
    add('code', '''
        import matplotlib.pyplot as plt
        histories = {m: json.loads((STORE/'training'/m/'history.json').read_text()) for m in modes}
        fig, axes = plt.subplots(4,3,figsize=(15,14),constrained_layout=True)
        for row, mode in enumerate(modes):
            h = histories[mode]
            epochs = [r['epoch'] for r in h]
            for label, getter in [('Overall',lambda d:d['overall']),
                                  ('V',lambda d:d['by_mask']['V']),
                                  ('VAT',lambda d:d['by_mask']['V+A+T'])]:
                axes[row,0].plot(epochs,[getter(r['diagnostics'])['macro_f1'] for r in h],label=label)
            for c, label in enumerate(['HD','DE','EG','HE']):
                axes[row,1].plot(epochs,[r['diagnostics']['overall']['per_class'][c]['recall'] for r in h],label=label)
                axes[row,2].plot(epochs,[r['diagnostics']['overall']['per_class'][c]['predicted'] for r in h],label=label)
            for col,title in enumerate(['Macro-F1','Recall by class','Predicted count']):
                axes[row,col].set_title(f'{mode}: {title}')
                axes[row,col].set_xlabel('Epoch')
                axes[row,col].legend()
        fig.savefig(STORE/'learning_curves.png',dpi=160)
        plt.show()
        result = json.loads((STORE/'training'/'comparison.json').read_text())
        for mode, r in result['modes'].items():
            d = r['diagnostics']
            print(f"{mode:8} best={r['best_epoch']} / {r['epochs']}  "
                  f"F1={d['overall']['macro_f1']:.4f}  "
                  f"V={d['by_mask']['V']['macro_f1']:.4f}  VAT={d['by_mask']['V+A+T']['macro_f1']:.4f}")
        print('历史独立视觉 CE Macro-F1:',result['historical_visual']['full_validation']['macro_f1'])
        print('历史基线具有相同划分和种子，模型头及初始化与本轮不同；不视为严格单因素消融。')
    ''')
    add('code', '''
        from google.colab import files
        result_zip = STORE/'cmose_emoe_multiepoch_comparison_v1.zip'
        print('已保存', result_zip)
        files.download(str(result_zip))
    ''')
    return dict(nbformat=4, nbformat_minor=4,
                metadata=dict(accelerator='GPU', kernelspec=dict(display_name='Python 3',language='python',name='python3')),
                cells=cells)


if __name__ == '__main__':
    patch_hash = write_patch()
    (COLAB/'cmose_emoe_multiepoch_v1.ipynb').write_text(
        json.dumps(notebook(digest(COLAB/BASE),patch_hash),ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    print(PATCH, patch_hash)
