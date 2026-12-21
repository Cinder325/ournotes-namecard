"""Offline cropped-thumbnail identification baseline; never infers ownership from artwork."""
import cv2
import numpy as np


def feature(image):
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        alpha = image[:, :, 3:4].astype(np.float32) / 255
        image = image[:, :, :3] * alpha + 48 * (1-alpha)
    # Preserve aspect ratio; the input must be a tightly cropped thumbnail.
    h, w = image.shape[:2]
    ratio = 40 / max(h, w)
    small = cv2.resize(image.astype(np.float32), (max(1, round(w*ratio)), max(1, round(h*ratio))), interpolation=cv2.INTER_AREA)
    canvas = np.full((40, 40, 3), 48, np.float32)
    sh, sw = small.shape[:2]
    canvas[(40-sh)//2:(40-sh)//2+sh, (40-sw)//2:(40-sw)//2+sw] = small
    vector = canvas.reshape(-1) / 255
    vector -= vector.mean()
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 1e-6 else None


def identify(crop, templates, min_score=0.95, min_margin=0.08):
    keys, vectors = [], []
    for asset_key, image in templates.items():
        ref = feature(image)
        if ref is not None:
            keys.append(asset_key)
            vectors.append(ref)
    return identify_index(crop, keys, np.asarray(vectors, dtype=np.float32), min_score, min_margin)


def identify_index(crop, keys, vectors, min_score=0.95, min_margin=0.08):
    """Search a precomputed artwork index. This does not classify UI ownership."""
    query = feature(crop)
    scores = []
    if query is not None and len(keys):
        scores = list(zip(keys, (vectors @ query).astype(float).tolist()))
    scores.sort(key=lambda x: x[1], reverse=True)
    # One reference cannot prove that the best matching ID is unambiguous.
    accepted = len(scores) >= 2 and scores[0][1] >= min_score and scores[0][1]-scores[1][1] >= min_margin
    return {'asset_key': scores[0][0] if accepted else None, 'candidates': scores[:3],
            'ownership': 'unknown', 'selectable_now': None,
            'reason': 'artwork_only; ownership needs verified UI evidence' if accepted else 'ambiguous_or_unmatched'}
