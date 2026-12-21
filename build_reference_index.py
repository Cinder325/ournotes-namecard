"""Precompute the downloaded art baseline, decoding one image at a time. Offline only."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2
import numpy as np
from inventory_matcher import feature

ROOT = Path(__file__).resolve().parent


def build(data):
    catalog = json.loads((data/'catalog.json').read_text(encoding='utf-8'))
    probes = json.loads((data/'asset-probe.json').read_text(encoding='utf-8'))
    files = {p['asset_key']: data/p['file'] for p in probes if p['status'] == 'verified'}
    hashes = {}
    for audit in sorted(data.glob('download-audit-*.json')):
        for record in json.loads(audit.read_text(encoding='utf-8')):
            if record['status'] in ('cached', 'downloaded'):
                files[record['asset_key']] = data/'images'/record['file']
                hashes.setdefault(record['sha256'], []).append(record['asset_key'])
    keys, vectors, rejected = [], [], []
    for key, path in sorted(files.items()):
        try:
            image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
            if image is None:
                raise ValueError('Invalid image')
            vector = feature(image)
            if vector is None:
                raise ValueError('Uniform image has no discriminative baseline feature')
            keys.append(key)
            vectors.append(vector)
        except (OSError, ValueError, cv2.error) as exc:
            rejected.append({'asset_key': key, 'error': str(exc)})
    matrix = np.asarray(vectors, dtype=np.float32).reshape((-1, 4800))
    np.savez_compressed(data/'reference-index.npz', keys=np.asarray(keys, dtype=str), vectors=matrix)
    manifest = {'schema': 'ournotes.artwork-baseline-index/1',
                'source_commit': catalog['source_commit'], 'entries': len(keys),
                'scope': 'artwork identification only; UI ownership not calibrated',
                'rejected': rejected,
                'identical_image_groups': [v for v in hashes.values() if len(v) > 1]}
    (data/'reference-index.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    return manifest


if __name__ == '__main__':
    print(json.dumps(build(ROOT/'data'), ensure_ascii=False))
