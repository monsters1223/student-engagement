"""DAiSEE 表征瓶颈判别性实验：端到端微调 vs 冻结特征。

用途：判断 2026-11-18 诊断（冻结 ImageNet 全局池化特征无泛化信号）是否成立。
这是诊断脚本，不是研究结果。它只跑 train/validation 的分层子集，
不接触 test，不选最终模型，产物不能写进论文结果表。

用法（Colab GPU）：
    python probe_daisee_finetune.py --zip /content/drive/MyDrive/DAiSEE.zip \
        --out /content/drive/MyDrive/daisee_probe_v1 --train-n 2000 --val-n 500 --epochs 3

只做流程自检（小样本、1 轮、CPU 也能跑）：
    python probe_daisee_finetune.py --smoke

判据：3 轮后验证 Macro-F1 明显高于冻结基线的 28.15，则瓶颈在表征；
      若仍在 30 附近，则瓶颈在标签噪声或任务本身。
"""
import argparse
import csv
import json
import random
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import daisee_visual as dv


FROZEN_BASELINE_MACRO_F1 = 0.2815


def stratified(rows, n, seed):
    """按类别分层抽样，每类至少 1 条；保持类别比例。"""
    rng = random.Random(seed)
    by_class = {}
    for r in rows:
        by_class.setdefault(int(r['label_id']), []).append(r)
    picked = []
    total = len(rows)
    for label in sorted(by_class):
        group = by_class[label][:]
        rng.shuffle(group)
        take = max(1, round(n * len(group) / total))
        picked.extend(group[:min(take, len(group))])
    rng.shuffle(picked)
    return picked


class ClipSet(torch.utils.data.Dataset):
    """每个 worker 各自持有一个 ZipFile，避免多进程共用句柄。"""

    def __init__(self, zip_path, rows):
        self.zip_path = str(zip_path)
        self.rows = rows
        self._archive = None
        self._pid = None

    def _zip(self):
        import os
        if self._archive is None or self._pid != os.getpid():
            self._archive = zipfile.ZipFile(self.zip_path)
            self._pid = os.getpid()
        return self._archive

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        frames = dv.decode_clip(self._zip(), row)
        return frames, int(row['label_id'])


class FinetuneNet(nn.Module):
    """逐帧编码后做时间均值，再去分类。解冻编码器是唯一自变量。"""

    def __init__(self, dropout=0.2):
        super().__init__()
        from torchvision.models import resnet18, ResNet18_Weights
        backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(512, 4)

    def forward(self, clip):
        b, t, c, h, w = clip.shape
        feats = self.backbone(clip.reshape(b * t, c, h, w))
        feats = feats.reshape(b, t, -1).mean(1)
        return self.head(self.drop(feats))


def metrics(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    per_class, f1s = [], []
    for label in range(4):
        tp = int(((y_pred == label) & (y_true == label)).sum())
        fp = int(((y_pred == label) & (y_true != label)).sum())
        fn = int(((y_pred != label) & (y_true == label)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        f1s.append(f1)
        per_class.append({'label': label, 'support': int((y_true == label).sum()),
                          'predicted': int((y_pred == label).sum()),
                          'precision': p, 'recall': r, 'f1': f1})
    return {'n': int(len(y_true)), 'accuracy': float((y_true == y_pred).mean()),
            'macro_f1': float(np.mean(f1s)), 'per_class': per_class}


def evaluate(model, loader, device):
    model.eval()
    ys, ps = [], []
    with torch.inference_mode():
        for clip, label in loader:
            logits = model(clip.to(device, non_blocking=True))
            ps.extend(logits.argmax(1).cpu().tolist())
            ys.extend(label.tolist())
    return metrics(ys, ps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--zip', default='/content/drive/MyDrive/DAiSEE.zip')
    ap.add_argument('--out', default='/content/drive/MyDrive/daisee_probe_v1')
    ap.add_argument('--train-n', type=int, default=2000)
    ap.add_argument('--val-n', type=int, default=500)
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--batch-clips', type=int, default=4)
    ap.add_argument('--lr-backbone', type=float, default=3e-4)
    ap.add_argument('--lr-head', type=float, default=3e-3)
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--smoke', action='store_true', help='16/8 条、1 轮、CPU')
    args = ap.parse_args()

    if args.smoke:
        args.train_n, args.val_n, args.epochs, args.batch_clips = 16, 8, 1, 2
        args.workers = 0

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dv.seed_all(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train_rows = dv.manifest_rows('train')
    val_rows = dv.manifest_rows('validation')
    if len(train_rows) == 0 or len(val_rows) == 0:
        raise SystemExit('Empty split from frozen protocol manifest')

    train_sub = stratified(train_rows, args.train_n, args.seed)
    val_sub = stratified(val_rows, args.val_n, args.seed + 1)

    archive = zipfile.ZipFile(args.zip)  # 仅用于启动前校验可读
    print('zip entries:', len(archive.namelist()), flush=True)
    archive.close()
    train_loader = torch.utils.data.DataLoader(
        ClipSet(args.zip, train_sub), batch_size=args.batch_clips, shuffle=True,
        num_workers=args.workers, pin_memory=(device.type == 'cuda'))
    val_loader = torch.utils.data.DataLoader(
        ClipSet(args.zip, val_sub), batch_size=args.batch_clips, shuffle=False,
        num_workers=args.workers, pin_memory=(device.type == 'cuda'))

    model = FinetuneNet().to(device)
    optimizer = torch.optim.AdamW([
        {'params': model.backbone.parameters(), 'lr': args.lr_backbone},
        {'params': model.head.parameters(), 'lr': args.lr_head},
    ], weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))
    criterion = nn.CrossEntropyLoss()

    cfg = {k: v for k, v in vars(args).items()}
    cfg.update({'train_subset': len(train_sub), 'val_subset': len(val_sub),
                'device': str(device), 'torch': torch.__version__,
                'encoder': 'resnet18_imagenet1k_v1_unfrozen',
                'protocol': 'train/validation only, test not used',
                'train_class_counts': {str(k): sum(1 for r in train_sub if int(r['label_id']) == k)
                                       for k in range(4)},
                'val_class_counts': {str(k): sum(1 for r in val_sub if int(r['label_id']) == k)
                                     for k in range(4)}})
    dv.atomic_json(out / 'probe_config.json', cfg)

    history, best = [], {'macro_f1': -1.0, 'epoch': -1}
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for step, (clip, label) in enumerate(train_loader, 1):
            clip = clip.to(device, non_blocking=True)
            label = label.to(device, non_blocking=True)
            with torch.autocast('cuda', enabled=(device.type == 'cuda')):
                loss = criterion(model(clip), label)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.item())
            if step % 20 == 0:
                print(f'epoch {epoch} step {step}/{len(train_loader)} loss {np.mean(losses[-20:]):.4f}', flush=True)
        val = evaluate(model, val_loader, device)
        record = {'epoch': epoch, 'train_loss': float(np.mean(losses)), 'val': val}
        history.append(record)
        print(f"epoch {epoch} train_loss {record['train_loss']:.4f} "
              f"val_f1 {val['macro_f1']:.4f} val_acc {val['accuracy']:.4f}", flush=True)
        if val['macro_f1'] > best['macro_f1']:
            best = {'macro_f1': val['macro_f1'], 'epoch': epoch, 'accuracy': val['accuracy']}
        dv.atomic_json(out / 'probe_history.json', history)

    summary = {'frozen_baseline_macro_f1': FROZEN_BASELINE_MACRO_F1,
               'finetune_best': best,
               'delta_points': (best['macro_f1'] - FROZEN_BASELINE_MACRO_F1) * 100,
               'verdict': ('representation_bottleneck_confirmed'
                           if best['macro_f1'] >= 0.40 else
                           'inconclusive_check_label_noise_or_task'),
               'boundary': 'diagnostic subset, train/validation only, not a paper result'}
    dv.atomic_json(out / 'probe_summary.json', summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
