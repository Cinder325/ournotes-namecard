"""R00 local image/video jobs. Reuses the audited planner and executor.

No device imports or inputs during upload/planning/approval. Execution is a
separate, hash-bound user action. No GLM handoff implementation is imported.
"""
import copy,hashlib,io,json,math,os,re,subprocess,sys,threading,time,uuid,zipfile,logging
from functools import partial
from pathlib import Path
import cv2,numpy as np
from collage.assets import load_library,validate_stock
from collage.target import fit_target,fit_map
from collage.silhouette import SilhouettePlanner,prepare_silhouette_target
from collage.budget import validate_budget
from collage.subject import extract_subject,feature_map,fill_holes
from collage.render import Renderer,save_rgb
from editor.executor import atomic_json
from editor.plan import MAX_CARDS,compile_layout,digest,validate_batch_stock,set_range
from editor.locks import process_alive
from . import sampling

ROOT=Path(__file__).resolve().parents[1]
STORE=ROOT/'outputs/studio'
IMAGE_EXT={'.png','.jpg','.jpeg','.webp','.bmp'}
VIDEO_EXT={'.mp4','.mkv','.mov','.avi','.webm'}
PORTRAIT_STYLES=('portrait_words','portrait_color','portrait_bust')
PORTRAIT_MEDIA={'image':('preview.png','review.jpg'),'video':('collage.mp4','compare.mp4')}

def portrait_available(root):
    model=root/'models/anime-face-28'
    return (root/'tools/dialogue_preview.py').is_file() and all(
        (model/name).is_file() for name in ('runtime.json','hrnetv2.safetensors','yolov3.safetensors'))

def diagnostic_text(detail):
    fields=[detail.get('type'),detail.get('source'),detail.get('phase')]
    for k,title in [('set','Set'),('card','第'),('layer','图层 '),('uid','UID '),('action','动作 ')]:
        if detail.get(k) is not None:fields.append(title+str(detail[k])+(' 张' if k=='card' else ''))
    if 'saved' in detail:fields.append(f"已保存 {detail['saved']} 张")
    if 'verified_layers' in detail:fields.append(f"已核对 {detail['verified_layers']} 层")
    return ' · '.join(filter(None,fields))+'\n'+detail.get('message','')


def error_report(job,state,version=None):
    """Copy-paste friendly, redacted bug report for an AI assistant."""
    from namecard_studio.version import VERSION
    def clean(value):
        text=str(value if value is not None else '')
        text=re.sub(r'(?i)(X-Studio-Token\s*[:=]\s*)[^\s,;]+',r'\1<已隐藏>',text)
        text=re.sub(r'(?i)\b(token|password|passwd|secret|api[_-]?key|cookie)\b(\s*[:=]\s*)[^\s,;]+',r'\1\2<已隐藏>',text)
        text=re.sub(r'[A-Za-z]:\\Users\\[^\\\s]+','<用户目录>',text)
        text=re.sub(r'/(?:home|Users)/[^/\s]+','/<用户目录>',text)
        text=re.sub(r'(?i)[A-Z]:[\\/](?:[^\\/\n:*?"<>|]+[\\/])+', '<本机路径>/', text)
        text=re.sub(r'(?<!\w)(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?','<设备地址>',text)
        for key in ('account','address','file'):
            private=(state.get('device') or {}).get(key)
            if private and len(private)>2:text=text.replace(private,'<本地配置>')
        return text
    options=state.get('options') or {}
    frames=state.get('frames') or []
    logs=[clean(line)[:500] for line in (state.get('logs') or [])[-40:]]
    lines=[
        '# OurNotes-Namecard 报错报告（可直接交给 AI 修复）',
        '',
        '请先根据以下信息定位根因，再给出最小修改补丁与验证命令；证据不足时请明确说明还缺哪一项输出，不要猜测。',
        '',
        '## 基本信息',
        '- 程序版本: '+clean(version or VERSION),
        '- 生成时间: '+time.strftime('%Y-%m-%d %H:%M:%S'),
        '- 任务ID: '+clean(job),
        '- 状态: '+clean(state.get('status','')),
        '- 风格: '+clean(options.get('style','')),
        '- 媒体类型: '+clean(state.get('media_type','')),
        '- 设备配置已绑定: '+str(bool(state.get('device'))),
        '- 选择页码: '+clean((state.get('approval') or {}).get('sets') or '以配置或预检为准'),
        '- 错误源: '+clean(diagnostic_text(state['diagnostic']) if state.get('diagnostic') else '无执行器诊断'),
        '- 处理步骤见 docs/AI_HANDOFF.md。不得自动重试新建或保存。',
        '- 进度信息: '+clean(state.get('progress_message') or ''),
        '- 错误信息: '+clean(state.get('error') or '（无错误文本）'),
        '',
        '## 生成选项',
        clean(json.dumps(options,ensure_ascii=False,sort_keys=True))[:3000],
        '',
        '## 运行环境',
        f'- Python: {sys.version.split()[0]}',
        f'- 平台: {sys.platform}',
        f'- OpenCV: {cv2.__version__}',
        f'- NumPy: {np.__version__}',
        f'- 预览帧数: {len(frames)}',
        f'- 已提交实装: {bool(state.get("execution_attempted"))}',
        '- 执行会话: '+clean(state.get('execution_session') or '（未进入实装）'),
        '',
        '## 最近任务日志（最多 40 条）',
        *logs,
        '',
        '（报告已自动隐藏令牌、密码和用户目录；如能补充复现步骤或截图，请一并粘贴给 AI。）',
    ]
    return '\n'.join(lines)[:12000]


def is_portrait(s):
    return s.get('status')=='offline_ready' or s.get('options',{}).get('style') in PORTRAIT_STYLES

def require_native(s):
    if is_portrait(s):raise ValueError('离线人像仅支持查看对照和下载成品，不能批准、实装或导出布局')

def confined(base,path):
    base=Path(base).resolve();path=(base/path).resolve()
    if base!=path and base not in path.parents:raise ValueError('路径不在工程目录内')
    return path

RECOVERABLE=('failed','stopped','interrupted')


def timeline(raw,media_type,mode):
    field='frame_ids' if 'frame_ids' in raw else 'times'
    if field not in raw:return {}
    values=raw[field]
    if (media_type!='video' or mode not in ('portrait_card','silhouette')
            or ('frame_ids' in raw and 'times' in raw)
            or not isinstance(values,list) or not values
            or any(type(v) not in (float,int) or not 0<=v or not math.isfinite(v) for v in values)
            or (field=='frame_ids' and any(type(v) is not int for v in values))
            or any(b<=a for a,b in zip(values,values[1:]))):
        raise ValueError('请按原片顺序选择帧，不能重复')
    return {field:values,'max_frames':len(values)}


def options(raw,media_type='video'):
    def number(key,default,lo,hi,integer=False):
        value=raw.get(key,default)
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):raise ValueError('设置数值无效：'+key)
        if integer and not isinstance(value,int):raise ValueError('此项需要整数：'+key)
        if not lo<=value<=hi:raise ValueError('设置超出范围：'+key)
        return value
    style=raw.get('style','silhouette')
    manual=timeline(raw,media_type,style)
    if style=='text':raise ValueError('旧文字模式已停用，请选择黑白剪影或增强人像重新生成')
    video=media_type=='video'
    if style in ('portrait_card','silhouette'):
        method=raw.get('sampling','fixed')
        if method not in ('smart','fixed','all','manual') or method=='manual' and not manual:
            raise ValueError('请选择有效的取帧方式或勾选原帧')
        limit=raw.get('max_frames')
        if limit is not None and (type(limit) is not int or limit<1):
            raise ValueError('采样数量应为正整数或留空')
        sampling_options={'sampling':method,'fps':number('fps',1,.000001,1000),
            'max_frames':limit if video else 1,'start_seconds':number('start_seconds',0,0,86400) if video else 0,
            'duration':number('duration',5,.001,86400) if video and raw.get('duration') is not None else None,**manual}
    if style=='portrait_card':
        return {'style':style,'max_layers':200,'quality':'standard','detail_priority':True,
                'subject':'whole',**sampling_options}
    if style in PORTRAIT_STYLES:
        video=media_type=='video'
        return {'style':style,'fps':10,'max_layers':200,
                'start_seconds':number('start_seconds',0,0,86400) if video else 0,
                'duration':number('duration',5,.2,20) if video else 5}
    q=raw.get('quality','standard');mode=raw.get('subject','auto')
    if q not in ('quick','standard','detail') or mode not in ('auto','whole','box'):raise ValueError('未知生成方式')
    roi=raw.get('roi')
    if mode=='box':
        if not isinstance(roi,list) or len(roi)!=4 or not all(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) and 0<=v<=1 for v in roi) or roi[0]>=roi[2] or roi[1]>=roi[3]:raise ValueError('请先在原图上框选主体')
    if style!='silhouette':raise ValueError('未知拼贴风格')
    legacy_ratio=raw.get('minimum_layer_ratio',0.)
    if type(legacy_ratio) not in (int,float) or legacy_ratio not in (0.,.95):raise ValueError('无效图层策略，请刷新工作台')
    return {'quality':q,'subject':mode,'roi':roi if mode=='box' else None,'style':style,
        'max_layers':number('max_layers',180,1,200,True),'minimum_layer_ratio':0.,
        'seed':number('seed',7,0,2147483647,True),**sampling_options}

def device_profiles():
    result=[]
    for file in sorted((ROOT/'profiles').glob('*.json')):
        if file.name.startswith(('local-native','local-lean')):continue
        try:
            s=json.loads(file.read_text(encoding='utf8'))
            if all(s.get(k) for k in ('account_label','adb_path','address')) and (ROOT/'data/inventories'/(s['account_label']+'.json')).is_file():
                result.append({'file':file.name,'account':s['account_label'],'address':s['address'],
                               'recommended':file.name=='local-fast.json'})
        except (OSError,ValueError):continue
    return sorted(result,key=lambda p:not p['recommended'])

class Jobs:
    def __init__(self,root=ROOT):
        self.root=Path(root);self.store=self.root/'outputs/studio';self.store.mkdir(parents=True,exist_ok=True)
        self.lock=threading.RLock();self.stops={};self.active=None
        self.reconcile_interrupted()

    def reconcile_interrupted(self,job=None):
        files=[self.folder(job)/'state.json'] if job else self.store.glob('*/state.json')
        for file in files:
            try:
                s=json.loads(file.read_text(encoding='utf8'))
                if s.get('status') not in ('planning','executing','failed','interrupted','stopped'):continue
                if s.get('status') in ('failed','interrupted','stopped') and not s.get('execution_session'):continue
                if s.get('owner_pid') and process_alive(s['owner_pid']) is not False:continue
                lockfile=None;worker=s.get('worker_pid')
                if s.get('execution_session'):
                    session=confined(self.root,s['execution_session'])
                    for lock in (self.root/'outputs/locks').glob('*.lock'):
                        value=json.loads(lock.read_text(encoding='utf8'))
                        if value.get('session') and Path(value['session']).resolve()==session:
                            lockfile=lock;worker=value.get('pid');break
                if worker and process_alive(worker) is not False:continue
                if s.get('execution_session') and self.reconcile_execution(s['id'])['status']=='completed':continue
                if s.get('status') not in ('planning','executing'):continue
                prior=s['status'];s.update(status='interrupted',error='后台已退出，上次任务中断。现场和预览已保留；不会自动重新实装。',
                    interrupted_at=time.time(),interrupted_from=prior,progress=0)
                s.setdefault('logs',[]).append('启动检查：原后台/执行进程已不在运行，撤销“正在进行”显示，保留未完成现场。')
                atomic_json(file,s)
                if lockfile:
                    folder=lockfile.parent/'stale';folder.mkdir(exist_ok=True)
                    lockfile.replace(folder/(lockfile.stem+'_'+str(time.time_ns())+'.json'))
            except (OSError,ValueError,KeyError,RuntimeError):logging.exception('Unable to reconcile job %s',file.name)

    def reconcile_execution(self,job):
        """Settle a manually recovered session without starting any input."""
        from editor.session import saved_session_receipt
        s=self.state(job)
        if not s.get('execution_session') or not s.get('execution_attempted'):return s
        session=confined(self.root,s['execution_session'])
        if not (session/'state.json').is_file():return s
        if json.loads((session/'state.json').read_text('utf8')).get('status')!='completed':return s
        manifest=self.folder(job)/s['manifest']
        if digest(manifest)!=s['manifest_sha256']:raise RuntimeError('Recovered manifest changed')
        approval=s.get('approval',{})
        if approval.get('manifest_sha256')!=s['manifest_sha256']:raise RuntimeError('Recovered approval changed')
        m=json.loads(manifest.read_text('utf8'))
        layouts=[confined(self.root,m['frames'][i]['layout']) for i in approval['indices']]
        receipt=saved_session_receipt(self.root,session,layouts)
        if receipt is None:return s
        if approval.get('sets') and receipt.get('sets')!=approval['sets']:
            raise RuntimeError('保存记录与批准的 Set 范围不一致')
        if s.get('status')=='completed' and s.get('completion_receipt')==receipt:return s
        return self.update(job,status='completed',saved_cards=receipt['saved_cards'],progress=1.,error=None,
                           reconciled_from=s['status'],completion_receipt=receipt,reconciled_at=time.time())

    def folder(self,job):
        if not isinstance(job,str) or len(job)!=32 or any(c not in '0123456789abcdef' for c in job):raise ValueError('工程编号无效')
        p=confined(self.store,job)
        if not p.is_dir():raise ValueError('工程不存在')
        return p

    def state(self,job):
        with self.lock:return json.loads((self.folder(job)/'state.json').read_text(encoding='utf8'))

    def update(self,job,**fields):
        with self.lock:
            p=self.folder(job);s=json.loads((p/'state.json').read_text(encoding='utf8'));s.update(fields);s['updated_at']=time.time();atomic_json(p/'state.json',s)
            return s

    def log(self,job,message):
        with self.lock:
            s=self.state(job);self.update(job,logs=(s.get('logs',[])+[str(message)])[-100:])

    def upload(self,stream,length,name):
        ext=Path(name).suffix.lower()
        if ext not in IMAGE_EXT|VIDEO_EXT:raise ValueError('请导入常见图片或 MP4 / MOV / AVI / WebM 视频')
        if not 0<length<=200*1024*1024:raise ValueError('文件需小于 200 MB')
        job=uuid.uuid4().hex;p=self.store/job;p.mkdir();target=p/('source'+ext);h=hashlib.sha256()
        try:
            with target.open('xb') as out:
                remaining=length
                while remaining:
                    chunk=stream.read(min(1024*1024,remaining))
                    if not chunk:raise ValueError('文件上传中断')
                    out.write(chunk);h.update(chunk);remaining-=len(chunk)
            s={'id':job,'status':'uploaded','source':target.name,'source_name':Path(name.replace('\\','/')).name,
               'source_sha256':h.hexdigest(),'media_type':'image' if ext in IMAGE_EXT else 'video',
               'logs':['已导入本地文件；尚未生成，也没有连接模拟器。'],'revision':0,'created_at':time.time()}
            atomic_json(p/'state.json',s);return s
        except BaseException:
            target.unlink(missing_ok=True);raise

    def video_source(self,job):
        s=self.state(job)
        if s['media_type']!='video':raise ValueError('请先导入原视频')
        path=confined(self.folder(job),s['source'])
        if path.suffix.lower() not in VIDEO_EXT or not path.is_file():raise ValueError('原视频不可用')
        return path

    def inspect_video(self,job):
        path=self.video_source(job)
        info=sampling.source_info(path)
        return dict(info,recommendation=sampling.recommendation(path,info,quick=True))

    def start(self,job,raw,profile_name):
        with self.lock:
            if self.active:raise ValueError('已有任务在运行，请先等待或停止')
            s=self.state(job)
            if s.get('execution_attempted'):raise ValueError('本工程已开始过实操，请先处理模拟器现场；不要重复启动')
            chosen=next((p for p in device_profiles() if p['file']==profile_name),None)
            if not chosen:raise ValueError('请选择已配置并已有持有列表的设备')
            opt=options(raw,s['media_type']);revision=s.get('revision',0)+1
            portrait=opt['style'] in PORTRAIT_STYLES
            generate=self.generate
            if (portrait or opt['style']=='portrait_card') and not portrait_available(self.root):
                raise ValueError('本机缺少离线人像组件，请按安装说明配置后刷新工作台')
            if portrait:
                inventory=confined(self.root/'data/inventories',chosen['account']+'.json')
                if not inventory.is_file():raise ValueError('所选配置缺少本地持有记录')
                generate=partial(self.generate_portrait,inventory=inventory)
                chosen={'file':chosen['file']}
            work=self.folder(job)/f'{"portrait" if portrait else "run"}_{revision:03d}';work.mkdir()
            self.update(job,status='planning',revision=revision,work=str(work.relative_to(self.folder(job))),options=opt,
                        device=chosen,approval=None,manifest=None,manifest_sha256=None,frames=[],offline=None,
                        logs=[] if portrait or is_portrait(s) else s.get('logs',[]),progress_message='',
                        error=None,diagnostic=None,progress=0,owner_pid=os.getpid(),stop_requested=False)
            self.stops[job]=threading.Event();self.active=job
            threading.Thread(target=self.worker,args=(job,generate),daemon=True).start()
            return self.state(job)

    def worker(self,job,fn):
        try:fn(job)
        except BaseException as exc:
            stopped=self.stops[job].is_set()
            if stopped and self.state(job).get('execution_attempted'):
                message='已暂停实装。请保留当前现场，核对后从断点继续。'
            elif is_portrait(self.state(job)):
                message='离线人像生成已停止。' if stopped else getattr(
                    exc,'portrait_message','离线人像生成失败，请检查正脸画面、本地模型和所选库存。')
                logging.warning('Offline portrait worker stopped: %s',type(exc).__name__)
            else:
                logging.exception('Studio worker failed: %s',job)
                message=str(exc)
            self.update(job,status='stopped' if stopped else 'failed',error=message,progress_message='');self.log(job,message)
        finally:
            with self.lock:self.active=None

    def fork(self,job):
        s=self.state(job)
        if self.active:raise ValueError('请先停止或等待当前后台任务')
        source=self.folder(job)/s['source']
        with source.open('rb') as stream:result=self.upload(stream,source.stat().st_size,s['source_name'])
        return self.update(result['id'],parent_job=job,parent_revision=s.get('revision'),logs=['已新建离线试稿；旧实装记录和未完成现场均保留。'])

    def check_stop(self,job):
        if self.stops[job].is_set():
            if self.state(job).get('execution_attempted'):raise RuntimeError('实装已暂停，原任务和已完成步骤已保留。')
            raise RuntimeError('已停止，未完成的输出不会用于实操')

    def generate_portrait(self,job,inventory):
        s=self.state(job);opt=s['options'];folder=self.folder(job)
        source=confined(folder,s['source']);work=folder/s['work']
        self.check_stop(job)
        if digest(source)!=s['source_sha256']:raise ValueError('导入文件已改变，请重新导入')
        from tools.dialogue_preview import preview
        def progress(fraction,message):
            self.check_stop(job)
            self.update(job,progress=float(fraction),progress_message=str(message)[:100])
        info=preview(source,work,style=opt['style'],inventory=inventory,
                     start_seconds=opt['start_seconds'],duration=opt['duration'],progress=progress)
        self.check_stop(job)
        # Only the two finished media files and numeric summary belong in the local UI.
        names=PORTRAIT_MEDIA[s['media_type']]
        count,lo,hi=info['count'],info['min_layers'],info['max_layers']
        shots,seconds=info['fallback_shots'],info['duration']
        lettered=info.get('word_hair_shots',[])
        if (info['style']!=opt['style'] or (info['preview'],info['comparison'])!=names
                or any(not (work/name).is_file() or (work/name).resolve()!=work/name for name in names)
                or any(type(n) is not int for n in (count,lo,hi)) or count<1 or not 0<=lo<=hi<=200
                or any(not isinstance(group,list) or any(type(i) is not int or i<1 for i in group)
                       for group in (shots,lettered))
                or type(seconds) not in (float,int) or not math.isfinite(seconds)
                or not (seconds==0 if s['media_type']=='image' else 0<seconds<=opt['duration']+.05)):
            raise ValueError('离线人像成品或统计无效')
        result={k:info[k] for k in ('style','preview','comparison','count','min_layers','max_layers','fallback_shots','duration')}
        result['reused']=info.get('reused') is True
        if lettered:
            result['word_hair_shots']=lettered
        with self.lock:
            self.check_stop(job)
            self.update(job,status='offline_ready',offline=result,progress=1,progress_message='')

    def media(self,job,name):
        folder=self.folder(job);file=confined(folder,name)
        s=self.state(job)
        if file!=folder/s['source'] and (is_portrait(s) or file.relative_to(folder).parts[0].startswith('portrait_')):
            if s['status']!='offline_ready' or file.parent!=folder/s['work'] or file.name not in PORTRAIT_MEDIA[s['media_type']]:
                raise ValueError('仅可查看本次已完成的人像成品与对照')
        return file

    def card_poses(self,job,s,work,inventory,ids,rate,offset,total,window):
        """Bound tracking memory without limiting how many frames may be selected."""
        from tools.dialogue_preview import preview
        source=confined(self.folder(job),s['source'])
        def progress(fraction,message):
            self.check_stop(job)
            self.update(job,progress=(offset+.88*len(ids)*float(fraction))/total,
                        progress_message=f'第 {offset+1}～{offset+len(ids)} 张 · {str(message)[:100]}')
        first,stop=window
        info=preview(source,work,style='portrait_card',inventory=inventory,
                     start_seconds=first/rate,duration=max(.2,(stop-first)/rate),
                     max_frames=len(ids),progress=progress,
                     **({'times':[i/rate for i in ids]} if s['media_type']=='video' else {}))
        self.check_stop(job)
        poses=info.get('frames')
        if (info.get('style')!='portrait_card' or not isinstance(poses,list)
                or [p['index'] for p in poses]!=list(ids)):
            raise ValueError('增强人像与所选原帧不一致，请重新生成')
        for pose in poses:
            if (type(pose['index']) is not int or not math.isfinite(pose['time'])
                    or abs(pose['time']*rate-pose['index'])>.01 or not 1<=len(pose['layers'])<=200):
                raise ValueError('增强人像帧号、时间或层数无效')
        return poses

    def selected_source(self,job,s,starts):
        source=confined(self.folder(job),s['source'])
        if digest(source)!=s['source_sha256']:raise ValueError('导入文件已改变，请重新导入')
        if s['media_type']=='image':return source,[0],1.,(0,1)
        info=sampling.source_info(source)
        self.update(job,progress_message='按原片帧号选取画面…')
        ids=sampling.select_frames(source,info,s['options'],lambda:self.check_stop(job),starts=starts)
        if not ids:raise ValueError('所选片段内没有可用帧')
        first,stop=sampling.interval(info,s['options'])
        return source,ids,info['fps'],(first,stop)

    def frame_batches(self,job,s,work,inventory,source,ids,rate,clip):
        """Read a selection in order. Keep only the current decoded frame and pose batch."""
        card=s['options']['style']=='portrait_card'
        if s['media_type']=='image':
            poses=self.card_poses(job,s,work,inventory,ids,rate,0,1,clip) if card else None
            image=cv2.imdecode(np.frombuffer(source.read_bytes(),np.uint8),cv2.IMREAD_UNCHANGED)
            if image is None:raise ValueError('无法读取这张图片')
            yield 0,image,poses[0] if card else None
            return
        start=0
        with sampling.video(source) as cap:
            while start<len(ids):
                end=len(ids)
                if card:
                    # Keep neighbouring tracking anchors even when only one time is selected.
                    end=start+1
                    while end<len(ids) and end-start<160 and ids[end]-ids[start]<rate*18:end+=1
                    if clip[1]-clip[0]<=rate*20 and len(ids)<=160:
                        window=clip
                    else:
                        padding=round(rate*.4)
                        window=max(clip[0],ids[start]-padding),min(clip[1],ids[end-1]+1+padding)
                    poses=self.card_poses(job,s,work,inventory,ids[start:end],rate,start,len(ids),window)
                for j,(idx,im) in enumerate(sampling.read_frames(cap,ids[start:end],lambda:self.check_stop(job))):
                    if max(im.shape[:2])>816:
                        scale=816/max(im.shape[:2])
                        im=cv2.resize(im,(max(1,round(im.shape[1]*scale)),max(1,round(im.shape[0]*scale))),interpolation=cv2.INTER_AREA)
                    yield idx,im,poses[j] if card else None
                start=end

    def generate(self,job):
        s=self.state(job);work=self.folder(job)/s['work'];opt=s['options']
        config=confined(ROOT/'profiles',s['device']['file'])
        settings=json.loads(config.read_text(encoding='utf8'))
        inventory=confined(ROOT/'data/inventories',settings['account_label']+'.json')
        card=opt.get('style')=='portrait_card'
        if (settings['account_label']!=s['device']['account'] or settings['address']!=s['device']['address']):
            raise ValueError('所选账号或设备地址已变化，请刷新工作台')
        pinned={p:digest(p) for p in (config,inventory,ROOT/'data/editor-execution-profile.json',
                ROOT/'data/catalog.json',ROOT/'data/material-capabilities.json',ROOT/'profiles/usage.example.json')}
        profile=json.loads((ROOT/'data/editor-execution-profile.json').read_text(encoding='utf8'))
        rules=json.loads((ROOT/'profiles/usage.example.json').read_text(encoding='utf8'))
        caps=json.loads((ROOT/'data/material-capabilities.json').read_text('utf8'))
        calibrated=profile.get('asset_calibrations',{});bounds=profile.get('measured_size_bounds',{})
        eligible=set(calibrated).intersection(bounds)
        if not card:
            eligible.intersection_update(('intl:MasterBackground:1:zh-Hans','intl:MasterBackground:3:zh-Hans'))
        library,scope=load_library(ROOT,inventory,rules['table_policies'],caps.get('background_objects'),keys=eligible)
        style=opt['style']
        if style not in ('silhouette','portrait_card'):raise ValueError('请使用当前支持的拼贴方式重新生成')
        def style_material(key,asset):
            background=asset.kind=='background' and key in profile.get('verified_background_keys',[])
            if card:return (background or asset.text) and asset.kind in profile.get('supported_kinds',['stamp'])
            return background and key in ('intl:MasterBackground:1:zh-Hans','intl:MasterBackground:3:zh-Hans')
        assets={k:a for k,a in library.items() if style_material(k,a) and k in calibrated and k in bounds and digest(ROOT/a.source)==calibrated[k]['source_sha256']}
        if not assets:raise ValueError('没有同时满足持有、所选风格和实机校准的素材，请先扫描和校准')
        sizes={'asset_limits':{k:{'minimum_visible_width':bounds[k].get('observed_width',bounds[k]['minimum_width'])+.0015,'basis':'measured game size plus working margin'} for k in assets}}
        w={'quick':256,'standard':384,'detail':512}[opt['quality']];h=round(w*9/16)
        if card:w,h=816,459
        starts={}
        source,ids,rate,clip=self.selected_source(job,s,starts)
        total=len(ids)
        summaries=[];display=[]
        self.log(job,f'选中 {total} 个画面；风格 {style}；使用 {len(assets)} 种已持有且完成实机校准的素材。')
        self.update(job,progress_message=f'正在拼贴第 1/{total} 张')
        for index,(source_id,im,pose) in enumerate(self.frame_batches(job,s,work,inventory,source,ids,rate,clip)):
            self.check_stop(job)
            at=source_id/rate
            if max(im.shape[:2])>8192 or im.shape[0]*im.shape[1]>32_000_000:raise ValueError('画面过大，请缩小到 8192 像素以内')
            if im.dtype!=np.uint8:raise ValueError('当前支持常见的 8 位图片，请先转换高位深图片')
            folder=work/f'frame_{index:04d}';folder.mkdir()
            file=source
            if s['media_type']=='video':
                # Lightweight monitor image only. The planner sees the decoded array above.
                file=folder/'source.jpg'
                ok,b=cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,90])
                if not ok:raise ValueError('无法为原帧生成对照')
                file.write_bytes(b.tobytes())
            if im.ndim==2:im=cv2.cvtColor(im,cv2.COLOR_GRAY2BGR)
            rgb=cv2.cvtColor(im[:,:,:3],cv2.COLOR_BGR2RGB);meta={'method':'whole','technical_references':[]}
            if opt['subject']!='whole':
                if im.shape[2]==4 and np.any(im[:,:,3]<250):
                    alpha=im[:,:,3];rgba=np.dstack((rgb,alpha));meta={'method':'source_alpha','technical_references':[]}
                else:
                    model=ROOT/'models/u2netp/u2netp.onnx';method='u2netp_grabcut' if model.is_file() else 'grabcut'
                    hints={'roi':opt['roi']} if opt['subject']=='box' else None
                    rgba,meta=extract_subject(rgb,method,model,hints,opt['seed'],paired=opt['subject']=='auto')
                nonzero=rgba[:,:,3]>0;yy,xx=np.nonzero(nonzero)
                if not len(xx):raise ValueError('没有提取到主体，请改用完整画面或框选主体')
                margin=max(4,round(max(np.ptp(xx),np.ptp(yy))*.025))
                x0=max(0,int(xx.min())-margin);x1=min(im.shape[1],int(xx.max())+margin+1)
                y0=max(0,int(yy.min())-margin);y1=min(im.shape[0],int(yy.max())+margin+1)
                if not meta.get('paired_subjects'):
                    rgba=rgba[y0:y1,x0:x1]
                rgb=rgba[:,:,:3];alpha=rgba[:,:,3]
            else:
                alpha=im[:,:,3] if im.shape[2]==4 else np.full(im.shape[:2],255,np.uint8);rgba=np.dstack((rgb,alpha))
            def write(name,array):
                ok,b=cv2.imencode('.png',array)
                if not ok:raise ValueError('无法写入预览素材')
                (folder/name).write_bytes(b.tobytes())
            bgra=cv2.cvtColor(rgba,cv2.COLOR_RGBA2BGRA)
            target,fit=fit_target(bgra,w,h)
            mask=fit_map(alpha,fit,w,h)>.5
            if s['media_type']=='video':
                # The source remains available; don't persist three full-size
                # scratch images and a second optimisation goal for every frame.
                reference=folder/'target.png'
                preprocessing={'source_index':source_id}
            else:
                reference=folder/'subject.png'
                write('subject.png',bgra)
                write('mask.png',alpha)
                write('importance.png',np.uint8(feature_map(rgb,alpha>0)*255))
                preprocessing={'subject_mask':str((folder/'mask.png').resolve()),
                               'importance_map':str((folder/'importance.png').resolve())}
            if opt['subject']=='whole' and np.all(alpha==255):mask=fill_holes(np.linalg.norm(target-1,axis=2)>.06)
            last_progress=[0.,index/total]
            def progress(n,loss):
                self.check_stop(job)
                now=time.monotonic()
                if now-last_progress[0]>=.2:
                    last_progress[0]=now;last_progress[1]=max(last_progress[1],(index+n/max(1,opt['max_layers']))/total)
                    self.update(job,progress=last_progress[1])
            palette_report={}
            if card:
                planner=None
                layers=pose['layers']
                metrics={'layers':len(layers),'source_index':source_id}
                trace=[]
                meta={'method':'portrait_card','technical_references':['R00','R09','R10','R35','R42']}
                order={'bottom_to_top':[p['uid'] for p in layers],
                       'order_locked_reason':'Eye, hair and shoulder cutouts depend on physical overlaps'}
            else:
                interpreted,palette_report=prepare_silhouette_target(target,mask,
                    fit if opt['subject']=='whole' and np.all(alpha==255) else None,
                    detail=(im.shape[2]!=4 or bool(np.all(im[:,:,3]==255))) and not meta.get('paired_subjects'))
                if meta.get('paired_subjects'):
                    # Keep the gap between speakers. Burned-in subtitles are not transparent holes.
                    from collage.silhouette_detail import paired_target
                    interpreted=paired_target(target,mask)
                    palette_report.update(method='paired silhouettes',detail={'input':'pair'})
                planner=SilhouettePlanner(assets,interpreted,sizes,detail=palette_report.get('detail'))
                layers,metrics=planner.run(opt['max_layers'],progress,minimum_layers=0);trace=planner.trace
                order={'bottom_to_top':[p['uid'] for p in layers],'order_locked_reason':'Physical occlusion covers must preserve generated stacking order'}
                if s['media_type']!='video':save_rgb(folder/'optimization_goal.png',interpreted)
            self.check_stop(job)
            if not layers:raise ValueError('当前素材与画面无法形成有效拼贴，请调整主体或换图')
            visibility=Renderer(assets,816,459).visibility(layers)
            hidden={v['uid'] for v in visibility if v['visible_fraction']<=1e-8}
            if hidden:
                layers=[p for p in layers if p['uid'] not in hidden]
                for zi,p in enumerate(layers):p['z']=zi
                metrics['removed_fully_hidden_layers']=sorted(hidden)
                if 'bottom_to_top' in order:order['bottom_to_top']=[uid for uid in order['bottom_to_top'] if uid not in hidden]
                if 'visibility' in metrics:metrics['visibility']=[row for row in metrics['visibility'] if row['uid'] not in hidden]
                if 'layers' in metrics:metrics['layers']=len(layers)
                if 'sticker_count' in metrics:metrics['sticker_count']=len(layers)
            used=validate_stock(layers,assets);preview=Renderer(assets,816,459).render(layers);save_rgb(folder/'preview.png',preview);save_rgb(folder/'target.png',target)
            budget_policy=validate_budget(layers,opt['max_layers'])
            metrics['detail_policy']={'enabled':card,'palette':palette_report,'shading':[],
                                      'style':style,'protected_focal_layers':len(getattr(planner,'locked_uids',[])),'aesthetic_quality_verified':False}
            name=f'studio_{job}_{s["revision"]:03d}_{index:04d}'
            layout_path=folder/(name+'.json') if card or s['media_type']=='video' else ROOT/'layouts'/(name+'.json')
            layout_path.parent.mkdir(parents=True,exist_ok=True)
            layout={'schema':'ournotes.collage-layout/1','target':str(reference.resolve()),'target_sha256':digest(reference),
                'account_label':scope['account_label'],'catalog_commit':scope['catalog_commit'],'canvas':{'width':w,'height':h,'background_rgb':[1,1,1]},
                'coordinates':'normalized alpha-crop center; native aspect; counterclockwise angle; bottom-to-top z',
                'preprocessing':{**preprocessing,'subject_metadata':meta},
                'layers':layers,'metrics':metrics,'budget_policy':budget_policy,'occlusion':order,'trace':trace,'execution_status':'preview_only; user approval required',
                'technical_references':{'ledger':'docs/SOURCES.md','idea_references':['R00','R09','R10']+(['R01','R13'] if style=='silhouette' else ['R35','R42']),
                    'preprocessing_references':meta.get('technical_references',[])},
                'assets':{k:{'file':assets[k].source,'name':assets[k].name,'capacity':assets[k].capacity} for k in used}}
            layout['studio_job']=job
            atomic_json(layout_path,layout)
            plan,_=compile_layout(ROOT,layout_path,inventory,profile)
            warning=('已按校准素材重排。颜色和细节会与离线人像不同，请放大检查眼睛、发束和遮挡。'
                     if card else '像素及轮廓评分不代表审美通过；眼口可能简化，实操前请逐帧检查。')
            row={'index':index,'time':at,'source_index':source_id,'hold_start':starts.get(source_id,source_id),'layers':len(layers),'layout':str(layout_path.relative_to(ROOT)),'layout_sha256':digest(layout_path),
                 'preview':str((folder/'preview.png').relative_to(self.folder(job))),'preview_sha256':digest(folder/'preview.png'),
                 'target':str((folder/'target.png').relative_to(self.folder(job))),'method':meta['method'],
                 'source_frame':str(file.relative_to(self.folder(job))),
                 'warning':warning,
                 'validation':{'assets':plan['assets'],'stock_used':plan['stock_used']}}
            summaries.append(row)
            display.append({k:v for k,v in row.items() if k!='validation'})
            self.update(job,frames=display,progress=(index+1)/total,
                        progress_message=f'已拼贴 {index+1}/{total} 张 · 原帧 #{source_id}')
            self.log(job,f'第 {index+1}/{total} 帧：{len(layers)} 层，已生成预览，尚未操作模拟器。')
        manifest={'schema':'ournotes.studio-preview/1','id':job,'revision':s['revision'],'source_sha256':s['source_sha256'],
                  'source_fps':rate,'source_span':list(clip),'options':opt,'device':s['device'],'inventory_file':str(inventory.relative_to(ROOT)),'inventory_sha256':digest(inventory),
                  'profile_sha256':digest(ROOT/'data/editor-execution-profile.json'),'device_config_sha256':digest(config),'frames':summaries,
                  'supporting_files':{p:digest(ROOT/p) for p in ('data/catalog.json','data/material-capabilities.json','profiles/usage.example.json')},
                  'video_note':'每帧独立规划，固定随机种子；尚无帧间稳定优化，预览播放器不代表游戏内动画。'}
        if card:
            manifest['video_note']='按原帧生成静态名片，导出视频沿用原时间轴，游戏内需手动切换。'
        if any(digest(p)!=value for p,value in pinned.items()):
            raise ValueError('设备、持有或校准数据在转换期间发生变化，请重新生成')
        self.check_stop(job)
        page='data/card-session-profile.json'
        if (ROOT/page).is_file():manifest['supporting_files'][page]=digest(ROOT/page)
        atomic_json(work/'manifest.json',manifest)
        self.update(job,status='preview_ready',manifest=str((work/'manifest.json').relative_to(self.folder(job))),manifest_sha256=digest(work/'manifest.json'),progress=1,progress_message='')

    def validate_preview(self,job,sha,indices,*,continuing=False):
        s=self.state(job)
        require_native(s)
        if (s.get('options') or {}).get('style')=='text':raise ValueError('旧文字模式已停用，请重新生成预览')
        allowed=RECOVERABLE if continuing else ('preview_ready','approved')
        if s['status'] not in allowed:raise ValueError('任务状态已改变，请重新检查预览和断点')
        manifest=self.folder(job)/s['manifest']
        if sha!=s['manifest_sha256'] or digest(manifest)!=sha:raise ValueError('预览已改变，请重新检查')
        m=json.loads(manifest.read_text(encoding='utf8'))
        if isinstance(indices,list) and len(indices)>MAX_CARDS:
            raise ValueError('一次实装最多 90 张，其他预览可以保留和导出')
        if not isinstance(indices,list) or not indices or len(set(indices))!=len(indices) or any(type(i) is not int or not 0<=i<len(m['frames']) for i in indices):raise ValueError('请选择需要实装的画面')
        if digest(ROOT/m['inventory_file'])!=m['inventory_sha256'] or digest(ROOT/'data/editor-execution-profile.json')!=m['profile_sha256']:raise ValueError('持有或校准数据已改变，请重新生成预览')
        if digest(confined(ROOT/'profiles',m['device']['file']))!=m['device_config_sha256']:raise ValueError('设备配置已改变，请重新生成预览')
        for file,sha in m.get('supporting_files',{}).items():
            if digest(confined(ROOT,file))!=sha:raise ValueError('素材或使用规则已改变，请重新生成预览')
        profile=json.loads((ROOT/'data/editor-execution-profile.json').read_text(encoding='utf8'));plans=[]
        checked=set()
        for i in indices:
            row=m['frames'][i];layout=confined(ROOT,row['layout']);preview=confined(self.folder(job),row['preview'])
            if digest(layout)!=row['layout_sha256'] or digest(preview)!=row['preview_sha256']:raise ValueError('布局或预览文件已改变，请重新生成')
            if row.get('validation') and m.get('supporting_files'):
                receipt=row['validation']
                for asset in receipt['assets'].values():
                    source=confined(ROOT,asset['source'])
                    if source not in checked and digest(source)!=asset['sha256']:raise ValueError('素材原图已改变，请重新生成')
                    checked.add(source)
                plans.append(receipt)
            else:plans.append(compile_layout(ROOT,layout,ROOT/m['inventory_file'],profile)[0])
        validate_batch_stock(plans)
        return s,m

    def approve(self,job,sha,indices,target=None):
        # Heavy legacy validation must not hold the lock used by status/stop.
        s,m=self.validate_preview(job,sha,indices)
        binding={}
        if target is not None:
            if not isinstance(target,dict) or target.get('profile')!=m['device']['file']:
                raise ValueError('锁定的模拟器与生成预览时不同，请重新生成')
            binding={'profile':target['profile'],'sets':set_range(target.get('sets'))}
            if len(indices)>(binding['sets'][1]-binding['sets'][0]+1)*9:
                raise ValueError('当前 Set 范围即使全部为空也不足以容纳所选画面，请减少选择或扩大范围')
        with self.lock:
            current=self.state(job)
            if current.get('manifest_sha256')!=sha or current['status'] not in ('preview_ready','approved'):raise ValueError('任务已经改变，请重新检查')
            if current.get('approval',{} ) and current['approval']['manifest_sha256']==sha and current['approval']['indices']==sorted(indices) and current['approval'].get('sets')==binding.get('sets'):return current
            approval={'manifest_sha256':sha,'indices':sorted(indices),'at':time.time(),'device':m['device'],**binding}
            self.update(job,status='approved',approval=approval,error=None,diagnostic=None);self.log(job,'已确认所选预览；仍需点击“实装到模拟器”才会开始。')
            return self.state(job)

    def execute(self,job,expected_sha=None,expected_indices=None,target=None):
        with self.lock:
            if self.active:raise ValueError('已有任务在运行')
            s=self.state(job);a=s.get('approval')
            require_native(s)
            if s.get('execution_attempted'):raise ValueError('此任务已启动过实操；请查看现场，不重复新建')
            if s['status']!='approved' or not a:raise ValueError('必须先确认预览，才能实操')
            if expected_sha is not None and (expected_sha!=a['manifest_sha256'] or expected_indices!=a['indices']):
                raise ValueError('已确认的预览或选帧发生变化，请重新检查')
            if 'sets' in a or target is not None:
                if not isinstance(target,dict) or target.get('profile')!=a.get('profile') or set_range(target.get('sets'))!=a.get('sets'):
                    raise ValueError('模拟器或 Set 范围已变化，请重新确认预览')
            s,m=self.validate_preview(job,a['manifest_sha256'],a['indices'])
            name=f'studio_{job}_{s["revision"]:03d}'+(f"_p{s['scan_attempt']}" if s.get('scan_attempt') else '')
            self.update(job,status='executing',execution_attempted=True,execution_stage='preparing',worker_pid=None,diagnostic=None,progress_message='正在核对布局、库存和模拟器配置',execution_session='outputs/sessions/'+name,error=None,progress=0,owner_pid=os.getpid(),stop_requested=False)
            self.stops[job]=threading.Event();self.active=job
            threading.Thread(target=self.worker,args=(job,self.run_execution),daemon=True).start()
            return self.state(job)

    def checkpoint(self,s):
        # Display a read-only checkpoint. The CLI verifies the actual editor before any retry.
        a=s.get('approval') or {}
        if (not s.get('execution_attempted') or s.get('status') not in RECOVERABLE
                or not a.get('sets') or not a.get('indices') or not s.get('execution_session')):
            return None
        name=f'studio_{s["id"]}_{s["revision"]:03d}'+(f"_p{s['scan_attempt']}" if s.get('scan_attempt') else '')
        path=confined(self.root,'outputs/sessions/'+name)
        if s['execution_session']!='outputs/sessions/'+name:return None
        spec=path/'session.json'
        phase='prepared';saved=done=0;step=None;page=slot=None
        if not spec.is_file():
            # Preparation is offline. Never infer a missing session is a blank draft.
            if (s.get('execution_stage')!='preparing' or (path/'state.json').exists()
                    or (path/'navigation.jsonl').exists() or (path/'STOP').exists()
                    or any(path.glob('card_*/state.json')) or any(path.glob('card_*/actions.jsonl'))):
                return None
            phase='preparing'
        else:
            record=json.loads(spec.read_text('utf8'))
            bind=record.get('studio_binding') or {}
            if (bind.get('manifest_sha256')!=a.get('manifest_sha256') or bind.get('sets')!=a['sets']
                    or len(record.get('jobs',[]))!=len(a['indices'])):return None
            if (path/'state.json').is_file():
                parent=json.loads((path/'state.json').read_text('utf8'))
                if parent.get('status')=='completed':return None
                phase=parent['phase'];saved=parent['index']
                if type(saved) is not int or not 0<=saved<=len(a['indices']):return None
                if saved<len(parent.get('route',[])):page,slot=parent['route'][saved]
                child=path/f'card_{saved:03d}'/'state.json'
                if child.is_file():
                    entry=json.loads(child.read_text('utf8'))
                    done=len(entry['completed']);step=(entry.get('inflight') or {}).get('phase')
        return dict(phase=phase,saved=saved,total=len(a['indices']),layers=done,action=step,
                    page=page,slot=None if slot is None else slot+1,updated=s.get('updated_at'))

    def status(self,job):
        s=self.state(job)
        if s.get('status')=='executing' and s.get('owner_pid')!=os.getpid() and process_alive(s.get('owner_pid')) is False:
            # An orphan worker can finish after a server restart. Read its receipt before offering to resume.
            self.reconcile_interrupted(job)
            s=self.state(job)
        if s.get('status') in RECOVERABLE and s.get('execution_attempted'):
            try:s['checkpoint']=self.checkpoint(s)
            except (ValueError,KeyError,TypeError,OSError):
                s['checkpoint']=None
                s['error']='无法读取完整断点，请核对原任务目录。'+str(s.get('error') or '')
        return s

    def recoveries(self):
        result=[]
        for f in self.store.glob('*/state.json'):
            try:
                s=self.state(f.parent.name)
                if s.get('execution_attempted') and s.get('status') in RECOVERABLE+('executing',):
                    if s['status']=='executing' or self.checkpoint(s):
                        result.append(dict(id=s['id'],status=s['status'],updated=s.get('updated_at',0),
                                           sets=(s.get('approval') or {}).get('sets')))
            except (ValueError,KeyError,OSError,TypeError):continue
        return sorted(result,key=lambda item:item['updated'],reverse=True)

    def resume(self,job,sha,indices,target,updated):
        with self.lock:
            if self.active:raise ValueError('已有任务在运行，请勿重复继续')
            s=self.state(job)
            checkpoint=self.checkpoint(s)
            if not checkpoint or updated is None or updated!=checkpoint['updated']:
                raise ValueError('断点已改变或不完整，请刷新后重新核对')
            a=s['approval']
            if (a['manifest_sha256']!=sha or a['indices']!=indices or not isinstance(target,dict)
                    or target.get('profile')!=a.get('profile') or set_range(target.get('sets'))!=a['sets']):
                raise ValueError('继续实装必须使用原模拟器配置、原 Set 和已确认的同一组预览')
            if s.get('worker_pid') and process_alive(s['worker_pid']) is not False:
                raise ValueError('原执行进程可能仍在运行，请勿重复继续')
            s,m=self.validate_preview(job,sha,indices,continuing=True)
            if a['device']!=m['device'] or a.get('profile')!=m['device']['file']:
                raise ValueError('原设备配置与断点不一致')
            path=confined(self.root,s['execution_session'])
            prepared=checkpoint['phase']!='preparing'
            fields={}
            if prepared:
                spec=path/'session.json'
                if (s.get('session_sha256') and digest(spec)!=s['session_sha256']
                        or json.loads(spec.read_text('utf8'))['studio_binding'].get('device_config_sha256')!=m['device_config_sha256']):
                    raise ValueError('实装会话或设备已改变，未继续')
            elif path.exists():
                # An interrupted offline preparation may have written only a subset of plan files.
                attempt=s.get('scan_attempt',0)+1
                fields.update(scan_attempt=attempt,execution_session=f'outputs/sessions/studio_{job}_{s["revision"]:03d}_p{attempt}')
            marker=path/'STOP'
            permit=digest(marker) if marker.exists() else 'absent'
            self.update(job,status='executing',stop_requested=False,owner_pid=os.getpid(),worker_pid=None,
                        progress_message='正在核对原会话与现场，已保存的名片会跳过',diagnostic=None,error=None,**fields)
            self.stops[job]=threading.Event();self.active=job
            fn=partial(self.run_execution,permit=permit) if prepared else self.run_execution
            threading.Thread(target=self.worker,args=(job,fn),daemon=True).start()
            return self.state(job)

    def run_execution(self,job,*,permit=None):
        s=self.state(job);m=json.loads((self.folder(job)/s['manifest']).read_text(encoding='utf8'));a=s['approval']
        session=confined(self.root,s['execution_session']);name=session.name;layouts=[str(ROOT/m['frames'][i]['layout']) for i in a['indices']]
        cli=[sys.executable,'-B','-X','utf8',str(ROOT/'place_cards.py')]
        flags=getattr(subprocess,'CREATE_NO_WINDOW',0)
        if permit is None:
            args=cli+['prepare',*layouts,'--inventory',str(ROOT/m['inventory_file']),'--name',name]
            result=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',creationflags=flags)
            if result.returncode:
                for line in result.stdout.splitlines():
                    if line.startswith('STUDIO_FAILURE '):
                        detail=json.loads(line.split(' ',1)[1])
                        self.update(job,diagnostic=detail)
                        raise RuntimeError(diagnostic_text(detail))
                raise RuntimeError(result.stderr or result.stdout)
            spec=session/'session.json'
            if spec.exists():self.update(job,execution_stage='prepared',session_sha256=digest(spec))
            command=['run',str(session)]
            self.log(job,'先核对各页空位，确认全批放得下才新建。请勿同时操作模拟器。')
        else:
            command=['continue',str(session),'--stop-sha256',permit]
            self.log(job,'按原会话继续，先核对已保存记录、当前草稿和剩余空位。')
        self.check_stop(job)
        proc=subprocess.Popen(cli+command+['--config',str(ROOT/'profiles'/m['device']['file'])],
            cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace',creationflags=flags)
        self.update(job,worker_pid=proc.pid)
        detail=None
        card=0
        for line in proc.stdout:
            if line.startswith('STUDIO_FAILURE '):
                detail=json.loads(line.split(' ',1)[1])
                continue
            self.log(job,line.rstrip()[:700])
            if line.startswith(('检索 Set','Set','第 ')):
                self.update(job,progress_message=line.strip())
            step=re.match(r'第 (\d+)/(\d+) 张',line)
            if step:card=int(step[1])-1
            match=re.search(r'(\d+)/(\d+) placed and verified',line)
            if match:self.update(job,progress=(card+int(match[1])/int(match[2]))/len(layouts),
                progress_message=f'第 {card+1}/{len(layouts)} 张 · 已验证 {match[1]}/{match[2]} 层')
        code=proc.wait()
        self.update(job,worker_pid=None)
        settled=self.reconcile_execution(job)
        if settled['status']!='completed':
            if code and detail:
                self.update(job,diagnostic=detail)
                reason=diagnostic_text(detail)
                if detail['type']=='CapacityError' and (session/'state.json').is_file():
                    scan=json.loads((session/'state.json').read_text('utf8'))
                    if (scan.get('phase')=='insufficient' and scan['index']==0 and not scan['saved']
                            and not (session/'navigation.jsonl').exists()):
                        self.update(job,status='preview_ready',approval=None,execution_attempted=False,
                            scan_attempt=s.get('scan_attempt',0)+1,execution_session=None,worker_pid=None,session_sha256=None,
                            error=reason,progress=1,progress_message='')
                        self.log(job,reason)
                        return
                raise RuntimeError(reason)
            if code:raise RuntimeError('执行进程异常退出，请查看会话日志和模拟器现场；不会自动重新开始。')
            raise RuntimeError('没有得到完整保存验证，未标记成功')
        self.log(job,'实装完成：已核对保存，并返回名片主页。')

    def stop(self,job):
        with self.lock:
            s=self.state(job)
            if s['status'] not in ('planning','executing'):return s
            if job in self.stops:self.stops[job].set()
            if is_portrait(s):return self.update(job,stop_requested=True,progress_message='正在停止离线人像生成…')
            if s.get('execution_session'):
                p=confined(self.root,s['execution_session'])
                if p.is_dir():atomic_json(p/'STOP',{'action':'pause','nonce':uuid.uuid4().hex})
            self.update(job,stop_requested=True);self.log(job,'已请求暂停，等待当前操作到达检查点。' if s.get('execution_session') else '已请求停止离线生成。')
            return self.state(job)

    def export(self,job,indices=None,sha=None):
        s=self.state(job)
        require_native(s)
        if not s.get('manifest') or not s.get('frames') or s['status'] in ('planning','uploaded'):raise ValueError('预览尚未完成')
        p=self.folder(job);m=json.loads((p/s['manifest']).read_text(encoding='utf8'));archive=p/s['work']/'preview-and-layouts.zip'
        rows=m['frames']
        if indices is not None:
            if not sha or sha!=s['manifest_sha256'] or digest(p/s['manifest'])!=sha:
                raise ValueError('预览已改变，请重新检查')
            if (not isinstance(indices,list) or not indices or any(type(i) is not int or not 0<=i<len(rows) for i in indices)
                    or len(set(indices))!=len(indices)):
                raise ValueError('请选择要导出的画面')
            rows=[rows[i] for i in sorted(indices)]
            # A browser download must not race another tab's selection or retain a stale archive.
            archive=io.BytesIO()
        # R00: shared previews do not carry local account/device/path evidence.
        # The original manifest and executable layouts remain private and bound.
        shared={'schema':'ournotes.shared-preview/1',
                'options':{k:v for k,v in m.get('options',{}).items() if k in ('quality','subject','roi','detail_priority','style','max_layers','minimum_layer_ratio','fps','max_frames','start_seconds','duration','seed','sampling')},'frames':[],
                'execution_status':'reference only; generate and approve against your own local inventory before execution'}
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
            for row in rows:
                if indices is not None and (digest(confined(self.root,row['layout']))!=row['layout_sha256']
                        or digest(confined(p,row['preview']))!=row['preview_sha256']):
                    raise ValueError('预览或布局已改变，请重新生成')
                base=f'frame_{row["index"]:04d}'
                layout=json.loads(confined(self.root,row['layout']).read_text('utf8'))
                public_layout={'schema':'ournotes.shared-preview-layout/1','coordinates':layout.get('coordinates'),
                    'canvas':{k:layout['canvas'][k] for k in ('width','height','background_rgb') if k in layout['canvas']},
                    'layers':[{k:layer[k] for k in ('uid','asset_key','x','y','width','angle','z','purpose') if k in layer} for layer in layout['layers']],
                    'asset_keys':sorted(layout.get('assets',{})),
                    'execution_status':shared['execution_status']}
                shared['frames'].append({'index':row['index'],'time':row['time'],'source_index':row.get('source_index'),'hold_start':row.get('hold_start'),'layers':row['layers'],
                    'preview':base+'/preview.png','layout':base+'/layout.json'})
                z.write(confined(p,row['preview']),base+'/preview.png')
                z.writestr(base+'/layout.json',json.dumps(public_layout,ensure_ascii=False,indent=2))
            z.writestr('manifest.json',json.dumps(shared,ensure_ascii=False,indent=2))
            video=p/s['work']/'preview.avi'
            if indices is None and video.is_file() and video.stat().st_size:z.write(video,'preview.avi')
        return archive.getvalue() if indices is not None else archive
