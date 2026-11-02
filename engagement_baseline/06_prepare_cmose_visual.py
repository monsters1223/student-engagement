"""第五步：论文式分块统计+I3D联合缓存；原04缓存和原始文件不变。"""
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

from cmose_visual import chunk_statistics, load_numbered

cache04 = load_numbered('04_prepare_cmose_openface.py', 'cache04_visual')
audit02 = load_numbered('02_inspect_cmose.py', 'audit02_visual')
ROOT = Path(__file__).resolve().parent
PROTOCOLS = {
    'official_available_joint_visual': 'official_available_openface',
    'full_csv_overlap_filtered_joint_visual': 'full_csv_overlap_filtered',
}


def validate_cache(directory, meta):
    for name, info in meta['files'].items():
        path = directory / name
        if Path(name).name != name or path.stat().st_size != info['bytes'] or cache04.sha256_file(path) != info['sha256']:
            raise ValueError(f'视觉缓存文件校验失败：{name}')


def prepare(source, raw, output, report, config_path):
    source, raw, output, report, config_path = [Path(p).resolve() for p in (source, raw, output, report, config_path)]
    for destination in (output, report):
        if destination == source or source in destination.parents or destination == raw or raw in destination.parents:
            raise ValueError('输出不能写入原缓存或原数据')
    if output == report or output in report.parents or report in output.parents:
        raise ValueError('报告和缓存目录必须分开')
    config = json.loads(config_path.read_text(encoding='utf-8'))
    expected = json.loads((ROOT / 'configs/cmose_visual_v1.json').read_text(encoding='utf-8'))
    if config != expected:
        raise ValueError('本脚本只支持已固定的visual_v1配置')
    source_meta = json.loads((source / 'cache_metadata.json').read_text(encoding='utf-8'))
    if source_meta['status'] != 'complete':
        raise ValueError('04缓存尚未完成')
    print('[1/4] 校验04缓存、配置及I3D来源。', flush=True)
    cache04.validate_cache(source, source_meta)
    raw_json = raw / 'final_data_1.json'
    fingerprints = {p.name: cache04.sha256_file(p) for p in (source / 'cache_metadata.json', raw_json, config_path, Path(__file__), ROOT / 'cmose_visual.py', ROOT / '02_inspect_cmose.py', ROOT / '04_prepare_cmose_openface.py')}
    if fingerprints[raw_json.name] != source_meta['input_fingerprints']['source_label_json_sha256']:
        raise ValueError('I3D文件与04来源不一致')
    meta_path = output / 'metadata.json'
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        if meta['status'] != 'complete' or meta['fingerprints'] != fingerprints:
            raise ValueError('已有视觉缓存与本次代码/输入不一致，请指定新--cache-dir')
        validate_cache(output, meta)
        write_reports(output, report, meta)
        print('完整视觉缓存校验通过，已复用。', flush=True)
        return meta
    if output.exists() and any(output.iterdir()):
        raise ValueError('视觉缓存目录已有未完成内容，请指定新目录')
    samples = cache04.read_csv(source / 'cached_manifest.csv')
    by_id = {row['sample_id']: i for i, row in enumerate(samples)}
    if len(by_id) != len(samples):
        raise ValueError('样本ID重复')
    n = len(samples)
    i3d = np.zeros((n, 1024), dtype=np.float32)
    available = np.zeros(n, dtype=bool)
    seen = set()
    for sample_id, value in audit02.iter_json_object(raw_json):
        if sample_id not in by_id or sample_id in seen:
            raise ValueError('I3D样本键有缺失、多余或重复')
        seen.add(sample_id)
        i = by_id[sample_id]
        row = samples[i]
        if audit02.SPLITS[value['split']] != row['split'] or audit02.LABELS[value['label']] != int(row['label_id']):
            raise ValueError(f'I3D样本标签/划分不一致：{sample_id}')
        vector = np.asarray(value['embeds'], dtype=np.float64)
        if vector.shape == (0,):
            continue
        if vector.shape != (1024,) or not np.isfinite(vector).all():
            raise ValueError(f'I3D向量异常：{sample_id}')
        with np.errstate(over='ignore'):
            i3d[i] = vector
        if not np.isfinite(i3d[i]).all():
            raise ValueError('I3D float32溢出')
        available[i] = True
    if seen != set(by_id) or cache04.sha256_file(raw_json) != fingerprints[raw_json.name]:
        raise ValueError('I3D键不齐全或源文件发生变化')
    output.mkdir(parents=True, exist_ok=True)
    cache04.save_json_atomic(output / 'build_status.json', {'status': 'building'})
    print('[2/4] 按原时间轴计算每块min/max/variance。', flush=True)
    chunks = np.empty((n, 147, config['chunks']), dtype=np.float32)
    counts = np.empty((n, config['chunks']), dtype=np.int32)
    x = np.load(source / 'features.npy', mmap_mode='r')
    valid = np.load(source / 'valid_mask.npy', mmap_mode='r')
    offsets = np.load(source / 'offsets.npy', mmap_mode='r')
    try:
        for i, row in enumerate(samples):
            a, b = int(offsets[i]), int(offsets[i + 1])
            chunks[i], counts[i] = chunk_statistics(x[a:b], valid[a:b], config['chunks'])
            row['i3d_available'] = int(available[i])
            row['valid_chunk_count'] = int((counts[i] > 0).sum())
            row['joint_visual_available'] = int(available[i] and counts[i].any())
            row['joint_exclusion_reason'] = ';'.join(reason for reason, missing in [('no_valid_openface_frames', not counts[i].any()), ('missing_i3d', not available[i])] if missing)
    finally:
        for array in (x, valid, offsets):
            array._mmap.close()
    joint = available & (counts > 0).any(axis=1)
    values = {'chunks': chunks, 'chunk_valid_counts': counts, 'i3d': i3d, 'i3d_available': available, 'joint_available': joint}
    for name in ('labels', 'split_codes'):
        values[name] = np.load(source / (name + '.npy'), allow_pickle=False)
    protocol_counts = {}
    for name, parent in PROTOCOLS.items():
        indices = np.load(source / ('indices_' + parent + '.npy'), allow_pickle=False)
        indices = indices[joint[indices]]
        values['indices_' + name] = indices
        protocol_counts[name] = dict(Counter(samples[int(i)]['split'] for i in indices))
        selected = set(indices.tolist())
        for i, row in enumerate(samples):
            row[name] = int(i in selected)
    print('[3/4] 保存视觉缓存、联合可用索引和排除原因。', flush=True)
    for name, value in values.items():
        cache04.save_npy(output / (name + '.npy'), value)
    cache04.write_csv(output / 'manifest.csv', samples, list(samples[0]))
    files = {path.name: {'bytes': path.stat().st_size, 'sha256': cache04.sha256_file(path)} for path in sorted(output.iterdir()) if path.suffix in ('.npy', '.csv')}
    meta = {'status': 'complete', 'fingerprints': fingerprints, 'config': config, 'sample_count': n, 'missing_i3d_count': int((~available).sum()), 'joint_available_count': int(joint.sum()), 'protocol_counts': protocol_counts, 'files': files, 'limits': ['本地选择T/TCN参数', '分块统计来源为04 float32缓存', '联合可用协议不同于05视觉协议', '无MoCoRank和正式测试成绩']}
    print('[4/4] 校验新缓存并保存完成标记。', flush=True)
    validate_cache(output, meta)
    cache04.save_json_atomic(meta_path, meta)
    cache04.save_json_atomic(output / 'build_status.json', {'status': 'complete'})
    write_reports(output, report, meta)
    print(json.dumps(protocol_counts, ensure_ascii=False), flush=True)
    return meta


def write_reports(output, report, meta):
    report.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(output / 'manifest.csv', report / 'manifest.csv')
    cache04.save_json_atomic(report / 'report.json', meta)
    lines = ['# CMOSE视觉主干输入缓存', '', f"原始样本{meta['sample_count']}；I3D缺失{meta['missing_i3d_count']}；联合可用{meta['joint_available_count']}。", '', '| 协议 | train | validation | test |', '|---|---:|---:|---:|']
    for name, counts in meta['protocol_counts'].items():
        lines.append(f"| {name} | {counts.get('train', 0)} | {counts.get('validation', 0)} | {counts.get('test', 0)} |")
    lines += ['', '输入为[B,147,20]分块统计、[B,1024] I3D、[B,20]有效块标记。', '空I3D行存储占位0但不进入联合可用协议；训练必须使用显式indices，不能直接使用全部行。', '此步骤不拟合标准化、不训练模型。T及空块处理等本地选择见论文实现清单。', '后续与MLP公平比较需在相同联合可用样本上重跑MLP。', '']
    (report / 'summary.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-cache', type=Path, default=ROOT / 'data/cmose_cache/openface_v1')
    parser.add_argument('--raw-dir', type=Path, default=ROOT / 'data/cmose_raw_data')
    parser.add_argument('--cache-dir', type=Path, default=ROOT / 'data/cmose_cache/visual_v1')
    parser.add_argument('--report-dir', type=Path, default=ROOT / 'data/cmose_audit/visual_cache')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/cmose_visual_v1.json')
    args = parser.parse_args()
    prepare(args.source_cache, args.raw_dir, args.cache_dir, args.report_dir, args.config)


if __name__ == '__main__':
    main()
