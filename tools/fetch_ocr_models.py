"""Fetch pinned public OCR models, or verify/reuse a caller-provided local cache."""
import argparse
import hashlib
from pathlib import Path
import requests

ROOT=Path(__file__).resolve().parents[1]
COMMIT='dabcd4681ac990dc4361de26416d986abd80e4aa'
BASE=f'https://raw.githubusercontent.com/MaaXYZ/MaaCommonAssets/{COMMIT}/'
FILES={
 'det.onnx':(BASE+'OCR/ppocr_v6/small/det.onnx','66c0f34caaf432553710fd9973a7134d8cf924db7109310c3d2562dcc39b209d'),
 'rec.onnx':(BASE+'OCR/ppocr_v6/small/rec.onnx','7dcf6298d77d2a6eb44c1ebeed990826ca895a9c68d955a3eace00763d052949'),
 'keys.txt':(BASE+'OCR/ppocr_v6/small/keys.txt','b5f2bfe2bdd9448429e3e82b51c789775d9b42f2403d082b00662eb77e401c5d'),
 'LICENSE-MaaCommonAssets.txt':(BASE+'LICENSE','2f8ab70ffd1bd53863a27835be02757a657de693e2a2aef9111dbbfa2c5737f0'),
 'LICENSE-PaddleOCR.txt':('https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/v3.7.0/LICENSE','3840c5c0c61c294264d2dd77b8777be6ddd90121ef4e0e64abcd22edea581d6e')}


def main():
    p=argparse.ArgumentParser();p.add_argument('--from-cache',type=Path);a=p.parse_args()
    out=ROOT/'resource/model/ocr';out.mkdir(parents=True,exist_ok=True)
    for name,(url,digest) in FILES.items():
        target=out/name
        if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest()==digest:
            print(name,'verified');continue
        cached=a.from_cache/name if a.from_cache else None
        raw=cached.read_bytes() if cached and cached.is_file() else None
        if raw is None or hashlib.sha256(raw).hexdigest()!=digest:
            response=requests.get(url,timeout=(10,45));response.raise_for_status();raw=response.content
        if hashlib.sha256(raw).hexdigest()!=digest:raise RuntimeError(f'{name}: SHA-256 mismatch')
        target.write_bytes(raw);print(name,'ready')


if __name__=='__main__':main()
