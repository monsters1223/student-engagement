"""Isolated audit of public CMOSE MoCoRank behavior, not a recovered backbone.

Only MoCoRank (no second loss) is supported. Source quirks are intentional:
group means, eps=1e-8, artificial pool, parameter-only EMA, inherited train(),
enqueue before backward, and skipped nondivisible batches.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
PIN = '23a56b73af5c99a9c463a15483ed5444f9f22907'
REFERENCE = ROOT / 'data/cmose_audit/author_reference_v1'
PINNED_HASHES = {
    'loss.py': '7390fb8f3a4c3da1907a0f0353c26738e124d6c9edd7b08afab5558677c35aac',
    'train.py': 'c76912dfeaf758d1ad3512ef427860ef2977206823af68e424ed3cdaa66bb90d',
    'main.py': '8128204d4a0534fc57d94748eda296531aa9a2784cd110ca5c3768a62c9f186b',
}


def verify_reference(reference=REFERENCE):
    reference = Path(reference)
    manifest = json.loads((reference / 'manifest.json').read_text(encoding='utf-8'))
    if manifest['pin'] != PIN:
        raise ValueError('Unexpected author commit')
    snapshot = next(s for s in manifest['snapshots'] if s['commit'] == PIN)
    checked = {}
    for item in snapshot['files']:
        relative = Path(item['path'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Unsafe reference path')
        content = (reference / PIN / relative).read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        if len(content) != item['bytes'] or digest != item['sha256']:
            raise ValueError(f'Author reference modified: {relative}')
        checked[item['path']] = digest
    if any(checked.get(name) != digest for name, digest in PINNED_HASHES.items()):
        raise ValueError('Reference does not contain the pinned source files')
    return checked


def load_author_classes(backbone_factory=None):
    """Execute original class ASTs without their unavailable top-level imports.

    ResnetTCN is deliberately injected for controlled mechanism tests. No claim
    is made that this replaces the missing OpenFace/I3D author backbone.
    """
    verify_reference()
    namespace = {'torch': torch, 'nn': nn, 'F': F, 'np': np, 'sys': sys,
                 'ResnetTCN': backbone_factory}
    for filename, classname in [('loss.py', 'MultiMarginLoss'), ('train.py', 'MultiEngagementPredictor')]:
        path = REFERENCE / PIN / filename
        module = ast.parse(path.read_bytes(), filename=str(path))
        selected = [node for node in module.body if isinstance(node, ast.ClassDef) and node.name == classname]
        if len(selected) != 1:
            raise ValueError(f'Missing author class: {classname}')
        exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['MultiMarginLoss'], namespace['MultiEngagementPredictor']


def source_multi_margin_loss(scores, labels, embeddings, pool_scores, pool_labels, pool_embeddings):
    """Independent port for author tol=.5, flexible_margin=True; old pool constant."""
    gap_signed = labels[:, None] - pool_labels
    gap = gap_signed.abs()
    target = gap_signed.sign()
    difference = scores[:, None] - pool_scores
    with torch.no_grad():
        similarity = F.cosine_similarity(embeddings[:, None], pool_embeddings, dim=-1, eps=1e-8)
        similarity = (similarity + 1) / 2
    loss = 0
    for distance in range(4):
        mask = gap == distance
        if not mask.any():
            continue
        score1 = difference[mask]
        if distance == 0:
            loss = loss + F.l1_loss(score1, torch.zeros_like(score1))
        else:
            score2 = similarity[mask] * .5 * target[mask]
            loss = loss + F.margin_ranking_loss(score1, score2, target[mask], margin=.5 * distance - .5)
    return loss


class SourceCompatibleRanker(nn.Module):
    def __init__(self, online, embedding_dim=128):
        super().__init__()
        self.model_q = online
        self.model_k = copy.deepcopy(online).requires_grad_(False).eval()
        self.m = .999
        size = 2048
        order = torch.randperm(size)
        labels = torch.arange(4).repeat_interleave(size // 4)
        self.register_buffer('queue', (labels.float() / 2 - .75)[order][None])
        self.register_buffer('queue_label', labels[order])
        self.register_buffer('queue_lstm', torch.zeros(size, embedding_dim))
        self.register_buffer('queue_ptr', torch.zeros(1, dtype=torch.long))

    def forward(self, x):
        score, feature = self.model_q(x)
        with torch.no_grad():
            key_score, key_feature = self.model_k(x)
        return score, feature, key_score, key_feature

    def _momentum_update_key_encoder(self):
        # Keep expression order identical, including rounding and buffer policy.
        for source, destination in zip(self.model_q.parameters(), self.model_k.parameters()):
            destination.data = destination.data * self.m + source.data * (1.0 - self.m)

    def _dequeue_and_enqueue_queue(self, keys, keys_lstm, keys_label):
        n, size, ptr = keys.shape[0], self.queue.shape[1], int(self.queue_ptr)
        if size % n:
            return
        # Intentionally no general FIFO wrap fix; original assumes constant batch.
        self.queue_lstm[ptr:ptr+n, :] = keys_lstm
        self.queue[:, ptr:ptr+n] = keys.T
        self.queue_label[ptr:ptr+n] = keys_label
        self.queue_ptr[0] = (ptr+n) % size

    def training_step(self, x, label, video=None):
        self._momentum_update_key_encoder()
        score, feature, key_score, key_feature = self.forward(x)
        loss = source_multi_margin_loss(score[:, 0], label, feature, self.queue[0],
                                        self.queue_label, self.queue_lstm)
        self._dequeue_and_enqueue_queue(key_score, key_feature, label)
        return loss, 0
