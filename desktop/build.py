"""Build the reviewable Git source archive and a native Windows desktop client."""
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = re.compile(
    r'(?i)(?:[a-z]:[\\/]+(?:users|desktop|download|temp)[\\/]|local[-]main|codex[-]clipboard|'
    r'gh[pousr]_[A-Za-z0-9_]{24,}|sk-[a-zA-Z0-9_-]{20,}|BEGIN (?:RSA |OPENSSH )?PRIVATE KEY|'
    r'(?<![\w-])(?:\d{1,3}\.){3}\d{1,3}:\d{2,5}(?!\d)|https?://[^\s/]+:[^/\s]+@)'
)


def source_zip(files, tag):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        for f in files:
            path = ROOT/f
            if (not path.is_file() or not path.resolve().is_relative_to(ROOT)
                    or path.relative_to(ROOT).as_posix()!=f or '..' in path.parts
                    or any(getattr(p.lstat(),'st_file_attributes',0)&1024 for p in
                           (path,*path.parents) if ROOT in p.parents)):
                raise ValueError('Unsafe release path: '+f)
            if f.startswith(('outputs/','data/','models/','.git/')) or (
                    f.startswith('profiles/') and not f.endswith('.example.json')):
                raise ValueError('Private resource: '+f)
            if path.suffix not in ('.py','.cs','.html','.js','.json','.txt','.md','.ps1','.cmd') and f not in (
                    'LICENSE','.gitignore','.gitattributes'):
                raise ValueError('Unsupported source file: '+f)
            raw = path.read_bytes()
            code = raw.decode('utf-8-sig')
            if '\0' in code or any(not hit[0].startswith('127.0.0.1:') for hit in PRIVATE.finditer(code)):
                raise ValueError('Review potentially private content in '+f)
            if f.endswith('.py'):
                compile(code,f,'exec')
            if f.endswith('.json'):
                json.loads(code)
            data = raw.replace(b'\r\n',b'\n')
            if f.endswith(('.cmd','.ps1')):
                data = data.replace(b'\n',b'\r\n')
            entry = zipfile.ZipInfo(tag+'/'+f,date_time=(2026,12,21,0,0,0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            z.writestr(entry,data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    with zipfile.ZipFile(buf) as z:
        if z.testzip() or len(files)!=len({p.casefold() for p in files}):
            raise ValueError('Invalid source archive')
    return buf.getvalue()


def main():
    manifest = json.loads((ROOT/'RELEASE_FILES.json').read_bytes())
    version = manifest['version']
    if not re.fullmatch(r'[0-9][a-z0-9.-]*',version):
        raise ValueError('Invalid version')
    tag = 'OurNotes-Namecard-v'+version
    release = ROOT/'outputs/release'
    release.mkdir(parents=True,exist_ok=True)
    archive = release/(tag+'.zip')
    exe = release/(tag+'.exe')
    csc = Path(os.environ['WINDIR'])/'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
    if not csc.exists():
        raise SystemExit('Requires Windows x64 and .NET Framework 4.8')
    if exe.exists():
        raise SystemExit('Existing client protected: '+str(exe))
    blob = source_zip(manifest['files'],tag)
    if not archive.exists():
        with archive.open('xb') as stream:
            stream.write(blob)
    if archive.read_bytes()!=blob:
        raise SystemExit('Existing source archive differs: '+str(archive))
    assemblies = ('Windows.Forms','Drawing','Net.Http','Web.Extensions','IO.Compression','IO.Compression.FileSystem')
    subprocess.run([str(csc),'/nologo','/target:winexe','/platform:x64','/optimize+','/debug-',
                    '/codepage:65001','/utf8output','/out:'+exe.name,'/resource:'+archive.name+',Namecard.Source',
                    *['/reference:System.'+a+'.dll' for a in assemblies],
                    str(ROOT/'desktop/Studio.cs')],check=True,cwd=release)
    for f in (archive,exe):
        print(f.name,f.stat().st_size,hashlib.sha256(f.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
