"""Optional resumable public-art download, with an explicit disk budget. No account access."""
import argparse
import json
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import requests
from prepare_catalog import describe_image

ROOT = Path(__file__).resolve().parent


class CacheBudget:
    def __init__(self, used, limit):
        self.used, self.limit = used, limit
        self.lock = threading.Lock()

    def commit(self, dest, raw):
        with self.lock:
            if self.used + len(raw) > self.limit:
                return False
            dest.write_bytes(raw)
            self.used += len(raw)
            return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--max-mb', type=int, required=True, help='Total cached artwork byte budget in MiB')
    p.add_argument('--kind', choices=['sticker','stamp','background'], default='sticker')
    p.add_argument('--workers', type=int, choices=range(1,5), default=4)
    a = p.parse_args()
    if a.max_mb <= 0:
        p.error('A positive byte budget is required')
    data = ROOT/'data'
    folder = data/'images'
    folder.mkdir(exist_ok=True)
    used = sum(f.stat().st_size for f in folder.glob('*.webp'))
    budget = CacheBudget(used, a.max_mb * 1024 * 1024)
    catalog = json.loads((data/'catalog.json').read_text(encoding='utf-8'))
    assets = [asset for asset in catalog['assets'] if asset['kind'] == a.kind]
    local = threading.local()
    request_lock = threading.Lock()
    last_request = [0.0]

    def fetch(asset):
        record = {'asset_key':asset['asset_key'], 'url':asset['image_url']}
        dest = folder/f'{asset["master_table"]}_{asset["master_id"]}.webp'
        try:
            if dest.exists():
                record.update(status='cached', file=dest.name, **describe_image(dest.read_bytes()))
            elif budget.used >= budget.limit:
                record['status'] = 'budget_exhausted'
            else:
                if not hasattr(local, 'session'):
                    local.session = requests.Session()
                # Reuse TLS connections, with at most four requests in flight and
                # one new request every 0.4 seconds across all workers.
                with request_lock:
                    time.sleep(max(0, 0.4-(time.monotonic()-last_request[0])))
                    last_request[0] = time.monotonic()
                with local.session.get(asset['image_url'], timeout=(10,25), stream=True) as r:
                    r.raise_for_status()
                    raw = bytearray()
                    for chunk in r.iter_content(65536):
                        raw.extend(chunk)
                        if len(raw) > min(8*1024*1024, budget.limit):
                            raise ValueError('Image exceeds byte budget')
                info = describe_image(raw)
                if budget.commit(dest, raw):
                    record.update(status='downloaded', file=dest.name, **info)
                else:
                    record['status'] = 'budget_exhausted'
        except Exception as exc:
            record.update(status='unavailable', error=str(exc))
        return record

    audit = []
    audit_path = data/f'download-audit-{a.kind}.json'
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures = [pool.submit(fetch, asset) for asset in assets]
        for future in as_completed(futures):
            audit.append(future.result())
            audit.sort(key=lambda record: record['asset_key'])
            temporary = audit_path.with_suffix('.json.tmp')
            temporary.write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
            temporary.replace(audit_path)
            if len(audit) % 25 == 0:
                print(f'{len(audit)}/{len(assets)} checked; {budget.used/1048576:.1f} MiB cached', flush=True)
    print(json.dumps({'entries':len(audit), 'cached_bytes':budget.used,
                     'states':{s:sum(r['status']==s for r in audit) for s in set(r['status'] for r in audit)}}))


if __name__ == '__main__':
    main()
