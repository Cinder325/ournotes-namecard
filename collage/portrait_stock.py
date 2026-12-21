"""R00/R09/R10. Keep measured inventory distinct from preview-only materials."""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

from .assets import load_library

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _positive_number(value, label, maximum=None):
    if isinstance(value, bool):
        raise ValueError(f'{label} must be a finite positive number')
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f'{label} must be a finite positive number') from None
    if not math.isfinite(number) or number <= 0 or (maximum is not None and number > maximum):
        raise ValueError(f'{label} outside supported range')
    return number


def size_profile_from_measurements(results, extra_limits=None, margin=.0015):
    """Adapt saved results.json to a new private SizeLimits profile.

    ``extra_limits`` is a key->limit mapping, e.g. the already measured real
    paper limit. Entries require measured=True; absence remains unmeasured.
    No global execution profile is read or changed. The safety margin is added
    once to raw observed source widths, not to supplied extra limits.
    """
    if isinstance(margin, bool):
        raise ValueError('margin must be a finite nonnegative number')
    try:
        margin = float(margin)
    except (TypeError, ValueError):
        raise ValueError('margin must be a finite nonnegative number') from None
    if not math.isfinite(margin) or margin < 0:
        raise ValueError('margin must be a finite nonnegative number')
    limits = deepcopy(extra_limits or {})
    for key, limit in limits.items():
        if limit.get('measured') is not True:
            raise ValueError(f'Extra limit is not explicitly measured: {key}')
        _positive_number(limit.get('minimum_visible_width'), key, 1)
    seen = set()
    for row in results.get('results', []):
        key = row.get('key')
        if not isinstance(key, str) or key in seen:
            raise ValueError('Measurement keys must be unique strings')
        seen.add(key)
        observed = _positive_number(row.get('minimum', {}).get('width'), key, 1)
        sha = row.get('source_sha256')
        if not sha or row.get('calibration', {}).get('source_sha256') != sha:
            raise ValueError(f'Measurement source fingerprint missing/mismatched: {key}')
        basis = row.get('minimum_basis')
        if not basis:
            raise ValueError(f'Measurement working-bound evidence missing: {key}')
        minimum = _positive_number(observed + margin, key, 1)
        limits[key] = {'measured': True, 'minimum_visible_width': minimum,
                       'observed_minimum_width': observed, 'safety_margin': margin,
                       'source_sha256': sha, 'basis': basis}
    return {'asset_limits': limits,
            'status': 'observed working sizes; not absolute engine minima'}


def calibrated_assets(inventory, profile_path, *, include_owned_backgrounds=False, motif_measurements=None):
    profile = read_json(profile_path)
    rules = read_json(ROOT / 'profiles/usage.example.json')['table_policies']
    caps = dict(read_json(ROOT / 'data/material-capabilities.json')['background_objects'])
    if include_owned_backgrounds:
        for item in read_json(inventory)['assets']:
            key = item['asset_key']
            if (
                key.startswith('intl:MasterBackground:')
                and item.get('ownership') == 'owned'
                and item.get('selectable_now') is not False
                and key not in caps
            ):
                caps[key] = {'enabled': True, 'usage_policy': 'unlimited'}
    library, _ = load_library(ROOT, inventory, rules, caps)
    calibrations = profile['asset_calibrations']
    measured = profile['measured_size_bounds']
    assets = {key: asset for key, asset in library.items()
              if key in calibrations and key in measured
              and digest(ROOT / asset.source) == calibrations[key]['source_sha256']}
    sizes = {'asset_limits': {key: {'minimum_visible_width': measured[key]['observed_width'] + .0015,
                                    'measured': True, 'basis': 'hash-matched observed editor size'}
                              for key in assets}}
    if include_owned_backgrounds:
        bg_min_obs = max(
            measured['intl:MasterBackground:1:zh-Hans']['observed_width'],
            measured['intl:MasterBackground:3:zh-Hans']['observed_width'],
        ) + .0015
        for key, asset in library.items():
            if asset.kind == 'background' and key not in assets:
                assets[key] = asset
                sizes['asset_limits'][key] = {
                    'minimum_visible_width': bg_min_obs,
                    'measured': False,
                    'basis': 'conservative same-category background working width; uncalibrated offline research',
                }
    if motif_measurements is not None and motif_measurements.is_file():
        limits = size_profile_from_measurements(read_json(motif_measurements))['asset_limits']
        for key, limit in limits.items():
            asset = library.get(key)
            if (asset is not None and key not in assets and asset.kind == 'stamp' and not asset.text
                    and digest(ROOT / asset.source) == limit['source_sha256']):
                assets[key] = asset
                sizes['asset_limits'][key] = limit
    return assets, sizes


def card_assets(inventory, profile_path):
    """Use only measured, hash-matched materials the execution path can reproduce."""
    profile = read_json(profile_path)
    stock, sizes = calibrated_assets(inventory, profile_path)
    backgrounds = set(profile.get("verified_background_keys", ()))
    kinds = profile.get("supported_kinds", ["stamp"])
    selected = {k: a for k, a in stock.items() if a.kind in kinds and
                (a.text or (a.kind == 'background' and k in backgrounds))}
    # R00. The second zoom stop was observed at 362 x 204. Keep this
    # estimate local to fitting. The executor measures the actual canvas.
    placement = {"canvas": [459, 234, 362, 204], "calibrations": {
        k: {field: v for field, v in profile["asset_calibrations"][k].items()
            if field in ("default_selection", "width_ratio", "offset_per_width")}
        for k in selected}}
    return selected, {"asset_limits": {k: sizes["asset_limits"][k] for k in selected},
                      "card_view": placement}
