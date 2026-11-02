"""按CMOSE公式重建的视觉主干。未公开的结构参数由配置明确给定。"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm


def load_numbered(filename, name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parent / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def chunk_statistics(features, valid_mask, chunks=20):
    """原时间轴上分块；短序列循环重复；只对有效帧算min/max/var。"""
    x = np.asarray(features, dtype=np.float64)
    valid = np.asarray(valid_mask, dtype=bool)
    if x.ndim != 2 or x.shape[1] != 49 or not len(x) or valid.shape != (len(x),):
        raise ValueError("需要非空[N,49]特征和[N]掩码")
    if not isinstance(chunks, int) or isinstance(chunks, bool) or not 1 <= chunks <= 250:
        raise ValueError("分块数必须为1至250的整数")
    if not np.isfinite(x[valid]).all():
        raise ValueError("有效帧包含非有限值")
    indices = np.arange(len(x))
    if len(x) < 250:
        indices = np.tile(indices, 250 // len(x) + 1)
    output = np.zeros((147, chunks), dtype=np.float32)
    counts = np.zeros(chunks, dtype=np.int32)
    for t, idx in enumerate(np.array_split(indices, chunks)):
        selected = x[idx[valid[idx]]]
        counts[t] = len(selected)
        if len(selected):
            statistics = np.concatenate((selected.min(0), selected.max(0), selected.var(0, ddof=0)))
            with np.errstate(over='ignore', invalid='ignore'):
                output[:, t] = statistics
    if not np.isfinite(output).all():
        raise ValueError("分块统计发生float32溢出")
    return output, counts


def fit_normalization(chunks, masks, i3d):
    """调用方只传训练数据；每个通道仅使用有效时间块。"""
    x, mask, low = np.asarray(chunks, dtype=np.float64), np.asarray(masks, dtype=bool), np.asarray(i3d, dtype=np.float64)
    if x.ndim != 3 or mask.shape != (len(x), x.shape[2]) or low.shape != (len(x), 1024) or not len(x):
        raise ValueError("标准化输入形状异常")
    if not mask.any(axis=1).all() or not np.isfinite(x).all() or not np.isfinite(low).all():
        raise ValueError("训练输入无有效块或非有限")
    valid_values = x.transpose(0, 2, 1)[mask]
    result = {}
    for name, values in (("chunks", valid_values), ("i3d", low)):
        mean, scale = values.mean(0), values.std(0)
        scale[scale == 0] = 1
        result[name + '_mean'], result[name + '_scale'] = mean.tolist(), scale.tolist()
    result['fit_sample_count'] = len(x)
    result['fit_valid_chunk_count'] = int(mask.sum())
    return result


def normalize_inputs(chunks, masks, i3d, scaler):
    x = (np.asarray(chunks, dtype=np.float64) - np.asarray(scaler['chunks_mean'])[None, :, None]) / np.asarray(scaler['chunks_scale'])[None, :, None]
    x = np.where(np.asarray(masks, dtype=bool)[:, None, :], x, 0).astype(np.float32)
    low = ((np.asarray(i3d, dtype=np.float64) - scaler['i3d_mean']) / scaler['i3d_scale']).astype(np.float32)
    if not np.isfinite(x).all() or not np.isfinite(low).all():
        raise ValueError("标准化产生非有限值")
    return x, low


class CausalConv(nn.Module):
    def __init__(self, incoming, outgoing, kernel_size, dilation):
        super().__init__()
        self.left_padding = (kernel_size - 1) * dilation
        self.conv = weight_norm(nn.Conv1d(incoming, outgoing, kernel_size, dilation=dilation))

    def forward(self, x):
        return self.conv(F.pad(x, (self.left_padding, 0)))


class TemporalBlock(nn.Module):
    def __init__(self, incoming, outgoing, kernel_size, dilation, dropout):
        super().__init__()
        self.network = nn.Sequential(CausalConv(incoming, outgoing, kernel_size, dilation), nn.ReLU(), nn.Dropout(dropout), CausalConv(outgoing, outgoing, kernel_size, dilation), nn.ReLU(), nn.Dropout(dropout))
        self.residual = nn.Conv1d(incoming, outgoing, 1) if incoming != outgoing else nn.Identity()

    def forward(self, x):
        return F.relu(self.network(x) + self.residual(x))


class VisualBackbone(nn.Module):
    def __init__(self, hidden_dim=64, levels=3, kernel_size=3, dropout=0.2):
        super().__init__()
        if hidden_dim < 1 or levels < 1 or kernel_size < 1 or not 0 <= dropout < 1:
            raise ValueError("非法主干配置")
        self.tcn = nn.Sequential(*[TemporalBlock(147 if i == 0 else hidden_dim, hidden_dim, kernel_size, 2 ** i, dropout) for i in range(levels)])
        self.attention_query = nn.Sequential(nn.Linear(1024, hidden_dim), nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim))
        self.i3d_projection = nn.Sequential(nn.Linear(1024, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
        self.output_dim = 2 * hidden_dim

    def forward(self, chunks, i3d, chunk_mask):
        if chunks.ndim != 3 or chunks.shape[1] != 147 or i3d.shape != (len(chunks), 1024) or chunk_mask.shape != (len(chunks), chunks.shape[2]):
            raise ValueError("视觉输入形状异常")
        if chunk_mask.dtype != torch.bool or not chunk_mask.any(dim=1).all():
            raise ValueError("每个样本必须至少有一个有效块，掩码应为bool")
        # 显式屏蔽空块，保证调用方传入的空块值不影响相邻卷积。
        temporal = self.tcn(chunks.masked_fill(~chunk_mask[:, None, :], 0))
        query = self.attention_query(i3d)
        attention_logits = torch.einsum('bc,bct->bt', query, temporal)
        attention = torch.softmax(attention_logits.masked_fill(~chunk_mask, -torch.inf), dim=1)
        high = torch.einsum('bct,bt->bc', temporal, attention)
        embedding = torch.cat((self.i3d_projection(i3d), high), dim=1)
        return embedding, attention


class NormedScore(nn.Module):
    def __init__(self, incoming):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(incoming))
        nn.init.uniform_(self.weight, -1, 1)

    def forward(self, embedding):
        return F.normalize(embedding, dim=1) @ F.normalize(self.weight, dim=0)


def scores_to_labels(scores):
    # 相等时划入更高等级；包括-1、1端点。
    return torch.bucketize(scores.contiguous(), scores.new_tensor([-0.5, 0., 0.5]), right=True)


class VisualModel(nn.Module):
    def __init__(self, config, head='score'):
        super().__init__()
        self.backbone = VisualBackbone(**config)
        if head not in ('score', 'ce'):
            raise ValueError("head仅支持score或ce")
        self.head_kind = head
        self.head = NormedScore(self.backbone.output_dim) if head == 'score' else nn.Linear(self.backbone.output_dim, 4)

    def forward(self, chunks, i3d, chunk_mask):
        embedding, attention = self.backbone(chunks, i3d, chunk_mask)
        return self.head(embedding), embedding, attention
