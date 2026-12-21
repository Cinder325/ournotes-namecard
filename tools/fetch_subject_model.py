"""Fetch a bounded, checksum-verified optional saliency model (R08)."""
from pathlib import Path
import hashlib
import json
import requests

ROOT=Path(__file__).resolve().parents[1]
URL='https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx'
MD5='8e83ca70e441ab06c318d82300c84806'


def main():
    folder=ROOT/'models/u2netp';folder.mkdir(parents=True,exist_ok=True)
    path=folder/'u2netp.onnx'
    if path.exists():
        raw=path.read_bytes()
        if hashlib.md5(raw).hexdigest()!=MD5:raise ValueError('Existing model checksum mismatch')
    else:
        response=requests.get(URL,timeout=(15,90));response.raise_for_status();raw=response.content
        if len(raw)>12*1024*1024 or hashlib.md5(raw).hexdigest()!=MD5:
            raise ValueError('Unexpected model size or checksum')
        path.write_bytes(raw)
    licenses={
      'U2NET_APACHE_LICENSE.txt':'https://raw.githubusercontent.com/xuebinqin/U-2-Net/master/LICENSE',
      'REMBG_MIT_LICENSE.txt':'https://raw.githubusercontent.com/danielgatis/rembg/main/LICENSE.txt'}
    for name,url in licenses.items():
        r=requests.get(url,timeout=20);r.raise_for_status();(folder/name).write_bytes(r.content)
    metadata={'url':URL,'md5':MD5,'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw),
              'original_project':'https://github.com/xuebinqin/U-2-Net',
              'onnx_provider':'https://github.com/danielgatis/rembg',
              'interface_source':'https://github.com/danielgatis/rembg/blob/main/rembg/sessions/u2netp.py',
              'usage':'collage/subject.py::neural_mask; cv2.dnn CPU inference; no training',
              'license_sources':licenses,'retrieved_date':'2026-10-24'}
    (folder/'source.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(json.dumps(metadata))


if __name__=='__main__':main()
