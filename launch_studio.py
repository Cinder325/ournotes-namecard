"""Start/reuse the local service independently of a terminal's lifetime."""
import json,os,subprocess,sys,time,urllib.request,webbrowser
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from namecard_studio.version import VERSION

def healthy_url(record):
    try:
        r=json.loads(record.read_text(encoding='utf8'));url=r['url']
        if not url.startswith('http://127.0.0.1:'):return None
        data=json.load(urllib.request.urlopen(url+'/api/bootstrap',timeout=.6))
        if (data['version']==VERSION and data.get('instance')==r.get('instance') and
                data.get('pid')==r.get('pid') and r.get('instance') and r.get('pid')):return url
    except (OSError,ValueError,KeyError):pass
    return None

def main():
    quiet='--no-open' in sys.argv;record=ROOT/'outputs/studio/server.json'
    def healthy():
        return healthy_url(record)
    url=healthy()
    if not url:
        logs=ROOT/'outputs/logs/studio';logs.mkdir(parents=True,exist_ok=True)
        stamp=str(time.time_ns());flags=0
        if os.name=='nt':flags=subprocess.DETACHED_PROCESS|subprocess.CREATE_NEW_PROCESS_GROUP
        with (logs/(stamp+'-stdout.log')).open('ab') as out,(logs/(stamp+'-stderr.log')).open('ab') as err:
            proc=subprocess.Popen([sys.executable,'-B','-X','utf8',str(ROOT/'studio.py')],cwd=ROOT,
                                  stdin=subprocess.DEVNULL,stdout=out,stderr=err,creationflags=flags,close_fds=True)
        for _ in range(45):
            time.sleep(.15);url=healthy()
            if url:break
            if proc.poll() is not None:raise RuntimeError('工作台启动失败，请查看 '+str(logs))
        if not url:raise RuntimeError('工作台未就绪，请查看 '+str(logs))
    print(url,flush=True)
    if not quiet:webbrowser.open(url)

if __name__=='__main__':
    try:main()
    except Exception as exc:print(str(exc),file=sys.stderr);raise SystemExit(1)
