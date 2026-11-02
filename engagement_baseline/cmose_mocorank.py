"""MoCoRank的显式实现：损失归约、margin梯度和池策略分别配置。"""
from __future__ import annotations

import copy

import torch
from torch import nn
from torch.nn import functional as F


def _labels(labels, length):
    if labels.shape != (length,) or labels.dtype != torch.long or not ((labels >= 0) & (labels < 4)).all():
        raise ValueError('标签必须是长度匹配的long型0/1/2/3')


def multi_margin_loss(scores, labels, embeddings, pool_scores, pool_labels, pool_embeddings,
                      reduction='pair_mean', detach_margin=True):
    """pair_mean对应论文全配对均值；gap_mean_sum对应作者代码按距离分组均值之和。"""
    if scores.ndim != 1 or pool_scores.ndim != 1 or not len(scores) or not len(pool_scores):
        raise ValueError('scores和pool_scores应为非空向量')
    _labels(labels, len(scores)); _labels(pool_labels, len(pool_scores))
    if embeddings.ndim != 2 or pool_embeddings.shape != (len(pool_scores), embeddings.shape[1]) or len(embeddings) != len(scores):
        raise ValueError('embedding形状不匹配')
    if not all(torch.isfinite(x).all() for x in (scores, embeddings, pool_scores, pool_embeddings)):
        raise ValueError('损失输入包含非有限数值')
    # 引用池永远是常量。detach_margin只控制当前在线embedding是否参与margin梯度。
    reference_scores, reference_embeddings = pool_scores.detach(), pool_embeddings.detach()
    query_embeddings = embeddings.detach() if detach_margin else embeddings
    cosine = F.normalize(query_embeddings, dim=1) @ F.normalize(reference_embeddings, dim=1).T
    gap_signed = labels[:, None] - pool_labels[None, :]
    gaps = gap_signed.abs()
    difference = scores[:, None] - reference_scores[None, :]
    margins = 0.5 * (gaps.to(scores.dtype) - 1) + 0.25 * (cosine.clamp(-1, 1) + 1)
    losses = torch.where(gaps == 0, difference.abs(), F.relu(margins - difference * gap_signed.sign()))
    if reduction == 'pair_mean':
        return losses.mean()
    if reduction == 'gap_mean_sum':
        return torch.stack([losses[gaps == gap].mean() for gap in range(4) if (gaps == gap).any()]).sum()
    raise ValueError('未知损失归约')


class ScorePool(nn.Module):
    """可保存/恢复的FIFO；支持未满、回绕、尾批及超过容量的批次。"""
    def __init__(self, capacity, embedding_dim):
        super().__init__()
        if capacity < 1 or embedding_dim < 1:
            raise ValueError('池容量和embedding维度必须为正')
        self.capacity = int(capacity)
        self.register_buffer('scores', torch.zeros(capacity))
        self.register_buffer('labels', torch.zeros(capacity, dtype=torch.long))
        self.register_buffer('embeddings', torch.zeros(capacity, embedding_dim))
        self.register_buffer('sample_ids', torch.full((capacity,), -1, dtype=torch.long))
        self.register_buffer('pointer', torch.zeros((), dtype=torch.long))
        self.register_buffer('count', torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def enqueue(self, scores, labels, embeddings, sample_ids):
        n = len(scores)
        _labels(labels, n)
        if scores.shape != (n,) or embeddings.shape != (n, self.embeddings.shape[1]) or sample_ids.shape != (n,) or sample_ids.dtype != torch.long:
            raise ValueError('FIFO输入形状或ID类型错误')
        if not torch.isfinite(scores).all() or not torch.isfinite(embeddings).all():
            raise ValueError('FIFO禁止非有限数值')
        if not n:
            return
        kept = min(n, self.capacity)
        start = (int(self.pointer) + n - kept) % self.capacity
        indices = (torch.arange(kept, device=self.scores.device) + start) % self.capacity
        for destination, source in ((self.scores, scores), (self.labels, labels), (self.embeddings, embeddings), (self.sample_ids, sample_ids)):
            destination[indices] = source[-kept:].detach()
        self.pointer.fill_((int(self.pointer) + n) % self.capacity)
        self.count.fill_(min(self.capacity, int(self.count) + n))

    def snapshot(self):
        n = int(self.count)
        if not n:
            raise ValueError('ScorePool尚未初始化')
        start = int(self.pointer) if n == self.capacity else 0
        indices = (torch.arange(n, device=self.scores.device) + start) % self.capacity
        return tuple(value[indices].detach().clone() for value in (self.scores, self.labels, self.embeddings, self.sample_ids))


class MomentumRanker(nn.Module):
    def __init__(self, online, capacity=2048, momentum=0.999, reduction='pair_mean', detach_margin=True):
        super().__init__()
        if not 0 <= momentum < 1:
            raise ValueError('动量必须在[0,1)')
        self.online = online
        self.key = copy.deepcopy(online).requires_grad_(False).eval()
        self.pool = ScorePool(capacity, online.backbone.output_dim)
        self.momentum = momentum
        self.reduction = reduction
        self.detach_margin = detach_margin

    def train(self, mode=True):
        super().train(mode)
        self.key.eval()  # key的dropout不能被外层train()重新打开。
        return self

    @torch.no_grad()
    def update_key(self):
        for target, source in zip(self.key.parameters(), self.online.parameters()):
            target.mul_(self.momentum).add_(source, alpha=1 - self.momentum)
        # 当前主干无BN；对未来新增的非参数缓冲区明确采用复制策略。
        for target, source in zip(self.key.buffers(), self.online.buffers()):
            target.copy_(source)

    def loss_and_pending(self, inputs, labels, sample_ids):
        """先EMA、再q/k前向；loss只引用旧池，返回预更新key的待入池三元组。"""
        self.update_key()
        scores, embedding, _ = self.online(*inputs)
        with torch.no_grad():
            key_scores, key_embedding, _ = self.key(*inputs)
        reference_scores, reference_labels, reference_embeddings, _ = self.pool.snapshot()
        loss = multi_margin_loss(scores, labels, embedding, reference_scores, reference_labels,
                                 reference_embeddings, self.reduction, self.detach_margin)
        pending = (key_scores.detach(), labels.detach(), key_embedding.detach(), sample_ids.detach())
        return loss, pending


def balanced_initial_indices(train_labels, capacity, generator):
    """只接收训练标签；每类等额有放回抽样，按随机排列入池。返回训练局部索引。"""
    _labels(train_labels, len(train_labels))
    if capacity < 4 or capacity % 4:
        raise ValueError('四类平衡初始化要求pool容量为4的倍数')
    selected = []
    for label in range(4):
        candidates = torch.nonzero(train_labels == label).flatten()
        if not len(candidates):
            raise ValueError('训练数据缺少一个类别')
        draw = torch.randint(len(candidates), (capacity // 4,), generator=generator)
        selected.append(candidates[draw])
    values = torch.cat(selected)
    return values[torch.randperm(capacity, generator=generator)]
