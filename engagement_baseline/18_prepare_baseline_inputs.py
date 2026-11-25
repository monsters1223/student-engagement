"""Build train-only scalers and verify real batches for the frozen pilot."""
import argparse
import hashlib
import csv
import json
import random
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / 'data/protocols/data_evaluation_protocol_v1'
OUTPUT = ROOT / 'data/cmose_cache/pilot_inputs_v1'
CONFIG = ROOT / 'configs/baseline_pilot_v1.json'


def rows(name, split):
    with (PROTOCOL / (name + '.csv')).open(encoding='utf-8-sig', newline='') as stream:
        return [row for row in csv.DictReader(stream) if row['split'] == split]


def prepare_scalers(cache, raw_ac, protocol):
    from cmose_audio_text import fit_masked_scaler
    from cmose_visual import fit_normalization
    indices = np.array([int(row['cache_index']) for row in rows(protocol, 'train')])
    batch = cache.batch(indices)
    visual = fit_normalization(batch['visual_chunks'], batch['visual_chunk_valid_counts'] > 0, batch['i3d'])
    mean, scale = fit_masked_scaler(raw_ac[indices], batch['audio_mask'], np.ones(len(indices), bool))
    return {'visual': visual, 'audio_mean': mean.tolist(), 'audio_scale': scale.tolist(),
            'train_indices': indices.tolist(), 'audio_fit_count': int(batch['audio_mask'].sum())}


def cmose_batch(cache, raw_ac, selected, scaler):
    from cmose_audio_text import apply_masked_scaler
    from cmose_visual import normalize_inputs
    indices = [int(row['cache_index']) for row in selected]
    raw = cache.batch(indices)
    if raw['sample_id'] != [row['sample_id'] for row in selected]:
        raise ValueError('CMOSE cache ID mismatch')
    if not np.array_equal(raw['labels'], [int(row['label_id']) for row in selected]):
        raise ValueError('CMOSE cache label mismatch')
    mask = raw['visual_chunk_valid_counts'] > 0
    chunks, i3d = normalize_inputs(raw['visual_chunks'], mask, raw['i3d'], scaler['visual'])
    audio = apply_masked_scaler(raw_ac[indices], raw['audio_mask'], scaler['audio_mean'], scaler['audio_scale'])
    return {key: torch.from_numpy(value) for key, value in {
        'chunks': chunks, 'i3d': i3d, 'chunk_mask': mask, 'audio': audio,
        'text': raw['bert_masked'], 'audio_mask': raw['audio_mask'],
        'text_mask': raw['text_mask'], 'labels': raw['labels']}.items()}


class CMOSEPilot(nn.Module):
    def __init__(self, backbone, mode):
        super().__init__()
        from cmose_visual import VisualBackbone
        self.visual = VisualBackbone(**backbone)
        self.audio = nn.Linear(6, 128) if 'ac6' in mode else None
        self.text = nn.Linear(768, 128) if 'bert' in mode else None
        self.head = nn.Linear(128, 4)

    def forward(self, batch):
        visual, _ = self.visual(batch['chunks'], batch['i3d'], batch['chunk_mask'])
        if self.audio is not None:
            visual = visual + self.audio(batch['audio']) * batch['audio_mask'][:, None]
        if self.text is not None:
            visual = visual + self.text(batch['text']) * batch['text_mask'][:, None]
        return self.head(visual)


class DAiSEEPilot(nn.Module):
    def __init__(self):
        super().__init__()
        layers = [nn.AvgPool2d(4)]
        incoming = 3
        for width in [16, 32, 64]:
            layers.extend([nn.Conv2d(incoming, width, 3, stride=2, padding=1),
                           nn.GroupNorm(4, width), nn.ReLU()])
            incoming = width
        self.encoder = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1))
        self.head = nn.Linear(64, 4)

    def forward(self, frames):
        features = self.encoder(frames.flatten(0, 1))
        return self.head(features.reshape(len(frames), frames.shape[1], 64).mean(1))


def daisee_clip(archive, row):
    import cv2
    payload = archive.read(row['zip_member'])
    if hashlib.sha256(payload).hexdigest() != row['sha256']:
        raise ValueError('DAiSEE member differs from audit')
    indices = json.loads(row['frame_indices_32'])
    wanted = set(indices)
    images = {}
    with tempfile.TemporaryDirectory(dir=OUTPUT) as directory:
        path = Path(directory) / ('clip' + row['extension'])
        path.write_bytes(payload)
        capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
        try:
            count = 0
            while capture.grab():
                if count in wanted:
                    ok, image = capture.retrieve()
                    if not ok:
                        raise ValueError('Cannot retrieve requested frame')
                    height, width = image.shape[:2]
                    ratio = 256 / min(height, width)
                    image = cv2.resize(image, (round(width * ratio), round(height * ratio)),
                                       interpolation=cv2.INTER_LINEAR)
                    top = (image.shape[0] - 224) // 2
                    left = (image.shape[1] - 224) // 2
                    images[count] = image[top:top+224, left:left+224, ::-1]
                count += 1
        finally:
            capture.release()
    if count != float(row['decoded_frames']) or set(images) != wanted:
        raise ValueError('DAiSEE decoded frame count differs from frozen protocol')
    frames = np.stack([images[index] for index in indices]).astype(np.float32) / 255
    frames = (frames - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)
    return torch.from_numpy(frames.transpose(0, 3, 1, 2).copy())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["cmose", "daisee"])
    dataset = parser.parse_args().dataset
    config = json.loads(CONFIG.read_text())
    frozen = json.loads((PROTOCOL / 'frozen.json').read_text())
    for name, digest in frozen['outputs'].items():
        if sha256(PROTOCOL / name) != digest:
            raise ValueError(f'Changed protocol file: {name}')
    random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    torch.set_num_threads(config['torch_threads'])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report = {'protocol_sha256': sha256(PROTOCOL/'frozen.json'), 'config_sha256': sha256(CONFIG),
              'implementation_sha256': sha256(__file__), 'torch': str(torch.__version__)}
    with torch.no_grad():
        if dataset == "cmose":
            from cmose_audio_text import AudioTextCache
            cache = AudioTextCache(ROOT/'data/cmose_cache/audio_text_v1', ROOT/'data/cmose_cache/visual_v1')
            raw_ac = np.load(cache.root/'ac6_released.npy', mmap_mode='r', allow_pickle=False)
            for protocol in ['cmose_main', 'cmose_group_disjoint']:
                scaler = prepare_scalers(cache, raw_ac, protocol)
                path = OUTPUT / (protocol + '_scaler.json')
                path.write_text(json.dumps(scaler, allow_nan=False), encoding='utf-8')
                validation = rows(protocol, 'validation')
                selected = [next(row for row in validation if row['modality_state'] == state)
                            for state in ['audio_and_text_observed', 'no_speech_marked', 'metadata_unknown']]
                batch = cmose_batch(cache, raw_ac, selected, scaler)
                for mode in config['cmose']['heads']:
                    logits = CMOSEPilot(config['cmose']['backbone'], mode).eval()(batch)
                    assert logits.shape == (len(selected), 4) and logits.isfinite().all()
                report[protocol] = {'visual_fit': len(scaler['train_indices']),
                                    'audio_fit': scaler['audio_fit_count'], 'scaler_sha256': sha256(path),
                                    'batch_ids': [row['sample_id'] for row in selected]}
        else:
            validation = rows('daisee_main', 'validation')
            training = rows('daisee_main', 'train')
            selected = [validation[0], next((row for row in training if row['extension'] == '.mp4'), training[0])]
            with zipfile.ZipFile(ROOT.parent/'DAiSEE.zip') as archive:
                frames = torch.stack([daisee_clip(archive, row) for row in selected])
            assert frames.shape == (2, 32, 3, 224, 224)
            logits = DAiSEEPilot().eval()(frames)
            assert logits.shape == (2, 4) and logits.isfinite().all()
            report['daisee'] = {'batch_shape': list(frames.shape), 'batch_ids': [row['sample_id'] for row in selected]}
    report['status'] = 'input_and_forward_checks_passed'
    (OUTPUT/(dataset + '_report.json')).write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
