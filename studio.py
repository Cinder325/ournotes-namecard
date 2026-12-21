"""Loopback-only offline frontend. Start with --open for the browser window."""
import socket,shutil,tempfile
import argparse,json,mimetypes,secrets,threading,urllib.parse,webbrowser,sys,os,time,logging,faulthandler
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from namecard_studio.engine import Jobs,ROOT,MAX_CARDS,device_profiles,portrait_available,error_report
from namecard_studio import sampling
from namecard_studio.version import VERSION

class StudioServer(ThreadingHTTPServer):
    daemon_threads=True
    # Windows SO_REUSEADDR can bind a second HTTP listener while the old
    # one still receives requests. Let main choose a free loopback port.
    allow_reuse_address=os.name!='nt'

    def server_bind(self):
        if os.name=='nt':
            self.socket.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
        super().server_bind()

    def __init__(self,address,manager=None):
        self.encoder=threading.Lock()
        super().__init__(address,Handler);self.jobs=manager or Jobs();self.token=secrets.token_urlsafe(32);self.instance=secrets.token_hex(8)

class Handler(BaseHTTPRequestHandler):
    def log_message(self,format,*args):logging.info('HTTP %s',format%args)
    def send(self,code,body,kind='application/json; charset=utf-8',download=None):
        if not isinstance(body,bytes):body=json.dumps(body,ensure_ascii=False).encode('utf8')
        self.send_response(code);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)))
        self.send_header('X-Studio-Instance',self.server.instance)
        self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('X-Frame-Options','DENY');self.send_header('Referrer-Policy','no-referrer')
        self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; media-src 'self' blob:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        if download:self.send_header('Content-Disposition','attachment; filename="'+download+'"')
        self.end_headers()
        try:self.wfile.write(body)
        except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError):logging.info('Browser disconnected while receiving response')
    def send_movie(self, manager, job, data):
        from namecard_studio.video_export import export_movie
        if not self.server.encoder.acquire(blocking=False):
            raise ValueError('已有视频正在导出，请稍后再试。')
        try:
            with tempfile.TemporaryDirectory(dir=manager.folder(job)) as temp:
                path=Path(temp)/'collage.mp4'
                audio=export_movie(manager,job,data.get('revision'),data.get('indices'),data.get('sha'),path)
                self.send_response(200)
                self.send_header('X-Studio-Instance',self.server.instance)
                self.send_header('Content-Type','video/mp4')
                self.send_header('Content-Disposition','attachment; filename="namecard.mp4"')
                self.send_header('X-Namecard-Audio',audio)
                self.send_header('Cache-Control','no-store')
                self.send_header('Content-Length',str(path.stat().st_size))
                self.end_headers()
                try:
                    with path.open('rb') as src:shutil.copyfileobj(src,self.wfile,1024*1024)
                except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError):
                    logging.info('Video download cancelled')
        finally:self.server.encoder.release()

    def allowed(self,post=False):
        host='127.0.0.1:'+str(self.server.server_port)
        if self.headers.get('Host')!=host:raise ValueError('仅允许本机访问')
        origin=self.headers.get('Origin')
        if origin and origin!='http://'+host:raise ValueError('拒绝其他网页发起的请求')
        if post and self.headers.get('X-Studio-Token')!=self.server.token:raise ValueError('请求凭据无效，请刷新本机页面')
    def do_GET(self):
        try:
            self.allowed();u=urllib.parse.urlsplit(self.path);path=u.path
            if path=='/':
                html=(ROOT/'frontend/index.html').read_text(encoding='utf8').replace('__STUDIO_TOKEN__',self.server.token).replace('__STUDIO_VERSION__',VERSION)
                return self.send(200,html.encode('utf8'),'text/html; charset=utf-8')
            if path=='/app.js':return self.send(200,(ROOT/'frontend/app.js').read_bytes(),'text/javascript; charset=utf-8')
            if path=='/api/bootstrap':
                profiles=device_profiles()
                path=ROOT/'data/card-session-profile.json'
                default_set=json.loads(path.read_text('utf8')).get('expected_set',1) if path.is_file() else 1
                return self.send(200,{'profiles':profiles,'default_set':default_set,'version':VERSION,'layer_limit':200,
                    'card_limit':MAX_CARDS,'recoveries':self.server.jobs.recoveries(),
                    'portrait_available':portrait_available(self.server.jobs.root),
                    'model_available':(ROOT/'models/u2netp/u2netp.onnx').is_file(),'active':self.server.jobs.active,
                    'token':self.server.token,'instance':self.server.instance,'pid':os.getpid()})
            if path.startswith('/api/job/') and path.endswith('/report'):
                job=path[len('/api/job/'):-len('/report')].strip('/')
                if not job or '/' in job:raise ValueError('无效任务地址')
                return self.send(200,error_report(job,self.server.jobs.state(job)),'text/plain; charset=utf-8')
            if path.startswith('/api/job/'):
                return self.send(200,self.server.jobs.status(path.rsplit('/',1)[-1]))
            if path.startswith('/media/'):
                parts=path.split('/',3)
                if len(parts)!=4:raise ValueError('无效文件地址')
                file=self.server.jobs.media(parts[2],urllib.parse.unquote(parts[3]))
                if file.suffix.lower() not in ('.png','.jpg','.jpeg','.webp','.bmp','.mp4','.mov','.webm','.avi'):raise ValueError('不允许读取此文件')
                return self.send(200,file.read_bytes(),mimetypes.guess_type(file.name)[0] or 'application/octet-stream')
            return self.send(404,{'error':'未找到页面'})
        except (ValueError,OSError,KeyError) as exc:self.send(400,{'error':str(exc)})
        except Exception:
            logging.exception('GET failed');self.send(500,{'error':'后台处理失败，详细原因已记录到后台日志。'})
    def do_POST(self):
        try:
            self.allowed(True);path=urllib.parse.urlsplit(self.path).path
            length=int(self.headers.get('Content-Length','0'))
            if path=='/api/upload':
                name=urllib.parse.unquote(self.headers.get('X-File-Name',''))
                return self.send(200,self.server.jobs.upload(self.rfile,length,name))
            if not 0<length<=16*1024*1024:raise ValueError('请求大小无效')
            data=json.loads(self.rfile.read(length));job=data.get('id');manager=self.server.jobs
            if path=='/api/video-info':result=manager.inspect_video(job)
            elif path=='/api/source-frames':
                result=sampling.thumbnail_page(manager.video_source(job),data['start'],data['count'],
                    data.get('step',1),large=data.get('large',False))
            elif path=='/api/sample':
                video=manager.video_source(job);info=sampling.source_info(video)
                from namecard_studio.engine import options
                opt=options(data['options'],'video')
                result=list(sampling.select_frames(video,info,opt))
            elif path=='/api/generate':result=manager.start(job,data.get('options',{}),data.get('profile'))
            elif path=='/api/fork':result=manager.fork(job)
            elif path=='/api/approve':result=manager.approve(job,data.get('sha'),data.get('indices'),data.get('target'))
            elif path=='/api/execute':
                if not data.get('sha') or not data.get('indices'):raise ValueError('请重新确认当前预览')
                result=manager.execute(job,data['sha'],data['indices'],data.get('target'))
            elif path=='/api/resume':
                result=manager.resume(job,data['sha'],data['indices'],data['target'],data['updated'])
            elif path=='/api/stop':result=manager.stop(job)
            elif path=='/api/export-video':return self.send_movie(manager,job,data)
            elif path=='/api/export':
                if data.get('indices') is None:raise ValueError('请选择要导出的画面，请刷新工作台')
                blob=manager.export(job,data['indices'],data.get('sha'))
                return self.send(200,blob,'application/zip','namecard-previews.zip')
            else:return self.send(404,{'error':'未知操作'})
            self.send(200,result)
        except (ValueError,OSError,KeyError,TypeError) as exc:self.send(400,{'error':str(exc)})
        except Exception:
            logging.exception('POST failed: %s',self.path);self.send(500,{'error':'后台处理失败，操作未自动重试；请查看任务和后台日志。'})

def main():
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8765);p.add_argument('--open',action='store_true');a=p.parse_args()
    logs=ROOT/'outputs/logs/studio';logs.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(filename=logs/'server.log',level=logging.INFO,encoding='utf8',format='%(asctime)s %(levelname)s %(message)s')
    fatal=(logs/'fatal.log').open('a',encoding='utf8');faulthandler.enable(fatal,all_threads=True)
    logging.info('Server starting pid=%s version=%s',os.getpid(),VERSION)
    try:server=StudioServer(('127.0.0.1',a.port))
    except OSError:server=StudioServer(('127.0.0.1',0))
    url='http://127.0.0.1:'+str(server.server_port)
    (ROOT/'outputs/studio/server.json').write_text(json.dumps({'url':url,'port':server.server_port,'pid':os.getpid(),'instance':server.instance,'version':VERSION,'started_at':time.time()}),encoding='utf8')
    print(url,flush=True)
    if a.open:threading.Timer(.5,lambda:webbrowser.open(url)).start()
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:
        if server.jobs.active:server.jobs.stop(server.jobs.active)
        server.server_close()
        logging.info('Server stopped pid=%s',os.getpid());faulthandler.disable();fatal.close()

if __name__=='__main__':main()
