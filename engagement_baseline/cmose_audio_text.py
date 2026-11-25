"""Released-feature cache utilities; no training and no raw-audio assumptions."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def fit_masked_scaler(x, observed, training):
    selected = np.asarray(observed, bool) & np.asarray(training, bool)
    if not selected.any():
        raise ValueError('No observed training rows for scaler')
    values = np.asarray(x, dtype=np.float64)[selected]
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite observed training values')
    mean, scale = values.mean(axis=0), values.std(axis=0)
    scale = np.where(scale < 1e-12, 1., scale)
    return mean, scale


def apply_masked_scaler(x, observed, mean, scale):
    observed = np.asarray(observed, bool)
    result = np.zeros(np.shape(x), dtype=np.float32)
    result[observed] = (np.asarray(x)[observed] - mean) / scale
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite transformed values')
    return result


class AudioTextCache:
    """Load paired visual and published AV features; every row retains its masks.

    Instantiate once, then batch by saved protocol indices. No labels are taken
    from the legacy audio metadata. Hash validation runs at construction.
    """
    def __init__(self, cache_dir, visual_dir):
        self.root, self.visual = Path(cache_dir), Path(visual_dir)
        meta = json.loads((self.root/'metadata.json').read_text(encoding='utf-8'))
        if meta['status'] != 'complete':
            raise ValueError('Incomplete cache')
        for name, digest in meta['output_sha256'].items():
            if sha256(self.root/name) != digest:
                raise ValueError(f'Changed cache file: {name}')
        vm = pd.read_csv(self.visual/'manifest.csv')
        self.manifest = pd.read_csv(self.root/'manifest.csv')
        if not vm.sample_id.equals(self.manifest.sample_id):
            raise ValueError('Visual and audio/text sample order differs')
        if sha256(self.visual/'manifest.csv') != meta['visual_manifest_sha256']:
            raise ValueError('Visual manifest provenance changed')
        self.data = {name:np.load(self.root/(name+'.npy'), mmap_mode='r', allow_pickle=False)
                     for name in ['bert_masked','ac6_scaled_masked','audio_mask','text_mask','metadata_known','labels','split_codes','visual_mask']}
        self.data['visual_chunks'] = np.load(self.visual/'chunks.npy',mmap_mode='r',allow_pickle=False)
        self.data['i3d'] = np.load(self.visual/'i3d.npy',mmap_mode='r',allow_pickle=False)
        self.data['visual_chunk_valid_counts'] = np.load(self.visual/'chunk_valid_counts.npy',mmap_mode='r',allow_pickle=False)
        if not np.array_equal(self.data['labels'], np.load(self.visual/'labels.npy',allow_pickle=False)):
            raise ValueError('Visual labels differ')

    def batch(self, indices):
        indices = np.asarray(indices, dtype=np.int64)
        if indices.ndim != 1 or (indices < 0).any() or (indices >= len(self.manifest)).any():
            raise ValueError('Invalid batch indices')
        return {'sample_id':self.manifest.sample_id.iloc[indices].tolist(),
                **{k:np.asarray(v[indices]).copy() for k,v in self.data.items()}}
