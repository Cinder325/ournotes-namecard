"""Public catalog preparation only. No ADB, account credentials or game RPCs."""
import argparse
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import requests

ROOT = Path(__file__).resolve().parent
REPO = 'bandori-sirius/master-db-en'


def read_json(url):
    response = requests.get(url, timeout=(10, 45), headers={'User-Agent': 'OurNotes-Namecard-Catalog/0.1'})
    response.raise_for_status()
    return response.json()


def rows(data):
    return data['_allData']


def export_url(path, language='zh-Hans'):
    path = path.removesuffix('.png')
    if path.startswith('MemberCard/') and path.endswith('_atlas'):
        path = path[:-6]
    return f'https://assets.bdon.moe/{language}/{path}/{path.rsplit("/", 1)[-1]}.webp'


def release_status(start, now):
    # A blank date is not evidence that an item has been released.
    if not start or start.lower() == 'null':
        return 'unknown'
    try:
        date = datetime.strptime(start, '%Y/%m/%d %H:%M:%S').replace(tzinfo=timezone(timedelta(hours=9)))
    except ValueError:
        return 'unknown'
    return 'scheduled' if date > now else 'start_passed'


def describe_image(raw):
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError('Response is not a decodable image')
    h, w = img.shape[:2]
    alpha = img[:, :, 3] if img.ndim == 3 and img.shape[2] == 4 else np.full((h, w), 255, np.uint8)
    yy, xx = np.nonzero(alpha > 8)
    return {
        'width': w, 'height': h, 'channels': 1 if img.ndim == 2 else img.shape[2],
        'has_alpha': bool(img.ndim == 3 and img.shape[2] == 4),
        'transparent_fraction': float(np.mean(alpha == 0)),
        'visible_bbox': [int(xx.min()), int(yy.min()), int(xx.max()+1), int(yy.max()+1)] if len(xx) else None,
        'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--samples', type=int, default=0, help='Download this many original-art references; 0 downloads none')
    parser.add_argument('--commit', help='Use an explicitly pinned public snapshot, bypassing GitHub API rate limits')
    parser.add_argument('--with-names', action='store_true', help='Resolve names from the larger public MasterText table')
    args = parser.parse_args()
    if not 0 <= args.samples <= 1000:
        parser.error('--samples must be 0..1000')
    out = ROOT / 'data'
    out.mkdir(exist_ok=True)
    commit = args.commit or read_json(f'https://api.github.com/repos/{REPO}/commits/main')['sha']
    if len(commit) != 40 or any(c not in '0123456789abcdef' for c in commit):
        parser.error('--commit must be a full lowercase Git commit SHA')
    base = f'https://raw.githubusercontent.com/{REPO}/{commit}/'
    now = datetime.now(timezone(timedelta(hours=8)))
    text_map = {}
    if args.with_names:
        text_map = {r['_id']: r for r in rows(read_json(base + 'MasterText.json'))}
    catalog = []
    for table, kind, path_key in [('MasterDegree', 'sticker', '_imagePath'), ('MasterStamp', 'stamp', '_stampAsset'), ('MasterBackground', 'background', '_assetPath')]:
        for row in rows(read_json(base + table + '.json')):
            key = f'intl:{table}:{row["_id"]}:zh-Hans'
            path = row.get(path_key, '')
            catalog.append({
                'asset_key': key, 'kind': kind, 'master_table': table, 'master_id': row['_id'],
                'name_text_id': row.get('_nameTextId', ''), 'character_ids': row.get('_characterIds', []),
                'names': {k: text_map.get(row.get('_nameTextId'), {}).get('_'+k, '') for k in ('simplifiedChinese','traditionalChinese','japanese','english')},
                'category': row.get('_degreeType', row.get('_stampCategory', row.get('_itemType'))),
                'logical_path': path, 'image_url': export_url(path) if path else None,
                'start_at': row.get('_startAt', ''), 'end_at': row.get('_endAt', ''),
                'release_status': release_status(row.get('_startAt', ''), now),
                'release_note': 'Date evidence only; asset presence and past end date do not establish ownership or current obtainability.',
                'initial_ownership_flag': row.get('_isInitialOwnership'),
                'ownership': 'unknown', 'source_url': base + table + '.json',
            })
    document = {'schema': 'ournotes.asset-catalog/1', 'scope': 'international-master-db; not all servers',
                'date_timezone_assumption': 'Asia/Tokyo; verify against the selected game server before treating dates as release proof',
                'source_repo': REPO, 'source_commit': commit, 'fetched_at': now.isoformat(), 'assets': catalog}
    (out / 'catalog.json').write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding='utf-8')
    # This is a proposed inventory, not a fabricated scan result.
    inventory = {'schema': 'ournotes.inventory/1', 'scan_status': 'not_scanned',
                 'catalog_commit': commit, 'assets': [
                     {'asset_key': a['asset_key'], 'ownership': 'unknown', 'selectable_now': None, 'evidence': []}
                     for a in catalog]}
    (out / 'inventory.pending.json').write_text(json.dumps(inventory, ensure_ascii=False, indent=2), encoding='utf-8')
    proof = []
    available = [a for a in catalog if a['kind'] == 'sticker' and a['image_url']]
    chosen, groups = [], set()
    for a in available:
        group = (a['category'], a['logical_path'].split('/')[0])
        if group not in groups:
            chosen.append(a)
            groups.add(group)
    chosen += [a for a in available if a not in chosen]
    chosen = chosen[:args.samples]
    for asset in chosen:
        record = {'asset_key': asset['asset_key'], 'url': asset['image_url']}
        try:
            response = requests.get(asset['image_url'], timeout=(10, 20))
            response.raise_for_status()
            info = describe_image(response.content)
            if info['bytes'] > 8_000_000:
                raise ValueError('Single image exceeds the preparation size budget')
            folder = out / 'samples'
            folder.mkdir(exist_ok=True)
            name = f'{asset["master_table"]}_{asset["master_id"]}.webp'
            (folder / name).write_bytes(response.content)
            record.update(status='verified', file=f'samples/{name}', **info)
        except Exception as exc:
            record.update(status='unavailable', error=str(exc))
        proof.append(record)
    (out / 'asset-probe.json').write_text(json.dumps(proof, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'commit': commit, 'counts': {k: sum(a['kind']==k for a in catalog) for k in ('sticker','stamp','background')},
                      'image_probes': proof}, ensure_ascii=False))


if __name__ == '__main__':
    main()
