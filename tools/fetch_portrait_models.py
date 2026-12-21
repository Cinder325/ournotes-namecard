"""R35: fetch/check pinned public source and safetensors; never runs pip."""
import argparse,hashlib,io,json,urllib.request,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def request(url):
    return urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'OurNotes-Namecard-model-setup'}),timeout=120)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--fetch',action='store_true');ap.add_argument('--runtime',type=Path)
    args=ap.parse_args();pins=json.loads((ROOT/'docs/portrait-model-pins.json').read_text('utf8'))
    model=ROOT/'models/anime-face-28';vendor=ROOT/'third_party/hysts_anime_face_detector'
    if args.fetch:
        model.mkdir(parents=True,exist_ok=True);vendor.mkdir(parents=True,exist_ok=True)
        with request('https://codeload.github.com/hysts/anime-face-detector/zip/'+pins['commit']) as response:data=response.read()
        if hashlib.sha256(data).hexdigest()!=pins['source_zip_sha256']:raise ValueError('Source archive fingerprint differs')
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            prefix=archive.namelist()[0]
            for name,fingerprint in pins['files'].items():
                target=(vendor/name).resolve()
                if vendor.resolve() not in target.parents:raise ValueError('Source path escaped model directory')
                content=archive.read(prefix+name)
                if hashlib.sha256(content).hexdigest()!=fingerprint:raise ValueError('Source file fingerprint differs')
                if target.exists() and sha(target)!=fingerprint:raise ValueError('Modified existing source will not be overwritten')
                target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(content)
        for name,item in pins['weights'].items():
            target=model/(name+'.safetensors');expected=item['info']['lfs']['sha256']
            if target.exists():
                if sha(target)!=expected:raise ValueError('Existing weights differ and were preserved')
                continue
            temporary=model/(name+'.part');digest=hashlib.sha256();size=0
            url='https://huggingface.co/'+item['repo']+'/resolve/'+item['revision']+'/model.safetensors'
            with request(url) as response,temporary.open('wb') as stream:
                while True:
                    chunk=response.read(1024*1024)
                    if not chunk:break
                    digest.update(chunk);size+=len(chunk);stream.write(chunk)
            if digest.hexdigest()!=expected or size!=item['info']['size']:raise ValueError('Downloaded model fingerprint differs')
            temporary.replace(target)
        (model/'source.json').write_text(json.dumps(pins,indent=2),encoding='utf8')
    for name,item in pins['weights'].items():
        if sha(model/(name+'.safetensors'))!=item['info']['lfs']['sha256']:raise ValueError('Local model check failed')
    for name,fingerprint in pins['files'].items():
        if sha(vendor/name)!=fingerprint:raise ValueError('Local model source check failed')
    if args.runtime:
        if not args.runtime.is_file():raise ValueError('Provide an existing compatible Python executable')
        (model/'runtime.json').write_text(json.dumps({'python':str(args.runtime.resolve()),'device':'cpu','images_uploaded':False},indent=2),encoding='utf8')
    print('Pinned model/source verified. No packages installed; no images uploaded.')

if __name__=='__main__':main()
