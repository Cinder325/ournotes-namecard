"""New-card -> verified placement -> save -> original card page, sequentially.

R00: local workflow, uses existing R11 MaaFramework transport. No deletion,
reset, display-toggle, account switching or overwriting existing cards.
"""
import json,time
from pathlib import Path
import cv2
import numpy as np
from device import ROOT,drawer_open
from .images import save
from .executor import PlacementExecutor,StopRequested,atomic_json,validate_checkpoint
from .vision import EditorVision,check_anchor,read_template
from .plan import MAX_CARDS,check_card_count,digest,set_range,studio_handoff,validate_batch_stock
from .ocr import EditorOcr


def stop_signature(path):
    """Identify one STOP generation. A rewrite, touch or replacement is a new pause."""
    try:info=path.stat()
    except FileNotFoundError:return None
    if path.is_symlink() or not path.is_file():raise StopRequested('Invalid session STOP marker')
    return {'mtime_ns':info.st_mtime_ns,'file_id':info.st_ino,'size':info.st_size,'sha256':digest(path)}


def validate_route(sets,state,count):
    first,last=set_range(sets)
    route=state.get('route',[])
    if len(route)!=count or not 1<=count<=MAX_CARDS:raise RuntimeError('缺少完整跨页空位计划')
    previous=None
    for i,(page,slot) in enumerate(route):
        if (type(page) is not int or type(slot) is not int or not first<=page<=last or not 0<=slot<9
                or previous and (page<previous[0] or (page==previous[0] and slot!=previous[1]+1)
                                 or (page>previous[0] and previous[1]!=8))):
            raise RuntimeError('跨页计划越界或重复')
        previous=page,slot
        actual=(state['saved'][i]['slot'] if i<len(state['saved']) else
                state['slot'] if i==state['index'] and state['phase']!='home' else None)
        if actual is not None and (type(actual.get('set')) is not int or type(actual.get('index')) is not int
                                   or (actual.get('set'),actual['index'])!=previous):
            raise RuntimeError('已记录名片位置与跨页计划不符')


def saved_session_receipt(root,folder,expected_layouts=None):
    """Read-only accounting from saved children, never repeat game input.

    A completed parent flag alone is insufficient. Interrupted saves continue
    to require scene reconciliation; this accepts only recorded saved proofs.
    """
    root=Path(root).resolve();folder=Path(folder).resolve()
    if root not in folder.parents:raise ValueError('Session outside project')
    def read(p):return json.loads(p.read_text(encoding='utf8'))
    spec=read(folder/'session.json');state=read(folder/'state.json')
    if state.get('status')!='completed':return None
    jobs=spec.get('jobs',[]);saved=state.get('saved',[])
    if (not 1<=len(jobs)<=MAX_CARDS or state.get('session_sha256')!=digest(folder/'session.json') or
            state.get('phase')!='home' or state.get('index')!=len(jobs) or len(saved)!=len(jobs)):
        raise RuntimeError('Completed session has incomplete save accounting')
    if expected_layouts is not None and len(expected_layouts)!=len(jobs):raise RuntimeError('Saved frame count differs from approved frames')
    sets=(spec.get('studio_binding') or {}).get('sets')
    if sets is not None:validate_route(sets,state,len(jobs))
    counts=validate_saved_prefix(root,folder,spec,state,expected_layouts)
    return {**({'sets':sets,'route':state['route']} if sets else {}),
            'session_sha256':digest(folder/'session.json'),'state_sha256':digest(folder/'state.json'),
            'saved_cards':len(jobs),'layers':counts,'basis':'frozen plans, saved children, thumbnail and old-card proofs; no input sent'}


def validate_saved_prefix(root,folder,spec,state,expected_layouts=None):
    """The durable save proof is required for each card skipped on resumption."""
    def read(p):return json.loads(p.read_text(encoding='utf8'))
    jobs=spec['jobs'];saved=state['saved']
    if (type(state.get('index')) is not int or not isinstance(saved,list) or
            state['index']!=len(saved) or len(saved)>len(jobs) or len(set(jobs))!=len(jobs)):
        raise RuntimeError('Invalid saved prefix or duplicate job')
    counts=[]
    for i,(relative,row) in enumerate(zip(jobs,saved)):
        job=(root/relative).resolve()
        if job.parent!=folder or (root/row.get('job','')).resolve()!=job:raise RuntimeError('Saved child identity differs')
        frozen=spec['job_fingerprints'][relative]
        if digest(job/'plan.json')!=frozen['plan'] or digest(job/'profile.json')!=frozen['profile']:
            raise RuntimeError('Saved child plan/profile changed')
        plan=read(job/'plan.json');child=read(job/'state.json');layers=plan['layers']
        if expected_layouts is not None:
            approved=Path(expected_layouts[i]).resolve()
            if Path(plan['layout_file']).resolve()!=approved or digest(approved)!=plan['layout_sha256']:
                raise RuntimeError('Saved child does not match approved layout')
        validate_checkpoint(plan,child,frozen['plan'],complete=True)
        if child.get('status')!='saved_verified' or row.get('layers')!=len(layers):
            raise RuntimeError('Saved child layer accounting differs')
        proof=row.get('proof',{});old=proof.get('old_card_assignment',[]);slot=row.get('slot',{}).get('index')
        if (type(slot) is not int or not 0<=slot<9 or len(old)!=slot or
                sorted(p['old_index'] for p in old)!=list(range(slot)) or
                len({p['new_index'] for p in old}|{proof.get('saved_index')})!=slot+1 or
                any(not 0<=p['new_index']<=slot or not 0<=p['mae']<=4 for p in old) or
                type(proof.get('saved_index')) is not int or not 0<=proof['saved_index']<=slot or
                not 0<=proof.get('saved_thumbnail_mae',float('inf'))<=.09 or
                not .7<=proof.get('saved_thumbnail_ink_recall_2px',-1)<=1):
            raise RuntimeError('Saved thumbnail/old-card proof is incomplete')
        evidence=row.get('evidence') or row.get('reconciliation') or {}
        for suffix,key in [('before_save','presave_sha256'),('home_saved','home_saved_sha256')]:
            path=folder/f'{i:03d}_{suffix}.png'
            if not path.is_file() or (key in evidence and digest(path)!=evidence[key]):
                raise RuntimeError('Saved screenshots missing or changed')
        counts.append(len(layers))
    return counts


def empty_slot_plus(frame, slot):
    """A neutral cross inside a mostly blue empty card, at its fixed centre.

    Unlike a full RGB tile template, this tolerates the moving background
    gradient. A cross in an existing white artwork is never an empty slot.
    """
    x,y,w,h=map(int,slot)
    tile=frame[y+8:y+h-8,x+8:x+w-8]
    if not tile.size:return None
    hsv=cv2.cvtColor(tile,cv2.COLOR_BGR2HSV)
    blue=(hsv[:,:,0]>=90)&(hsv[:,:,0]<=135)&(hsv[:,:,1]>=55)&(hsv[:,:,2]>=70)
    blue_share=float(blue.mean())
    if blue_share<.8:return None
    cx,cy=round(x+w/2),round(y+h/2)
    local=frame[cy-24:cy+25,cx-24:cx+25]
    if local.shape[:2]!=(49,49):return None
    hsv=cv2.cvtColor(local,cv2.COLOR_BGR2HSV)
    foreground=((hsv[:,:,1]<65)&(hsv[:,:,2]>75)&(hsv[:,:,2]<230)).astype(np.uint8)
    n,labels,stats,_=cv2.connectedComponentsWithStats(foreground)
    found=[]
    for i in range(1,n):
        a,b,ww,hh,area=map(int,stats[i])
        if not (15<=ww<=31 and 15<=hh<=31 and abs(ww-hh)<=4 and .15<=area/(ww*hh)<=.65):continue
        if np.hypot(a+ww/2-24,b+hh/2-24)>8:continue
        mask=labels[b:b+hh,a:a+ww]==i
        horizontal=float(mask[max(0,hh//2-1):hh//2+2].mean())
        vertical=float(mask[:,max(0,ww//2-1):ww//2+2].mean())
        qx,qy=max(1,round(ww*.28)),max(1,round(hh*.28))
        corner=max(float(p.mean()) for p in (mask[:qy,:qx],mask[:qy,-qx:],mask[-qy:,:qx],mask[-qy:,-qx:]))
        if min(horizontal,vertical)<.8 or corner>.15:continue
        found.append({'point':[round(cx-24+a+ww/2),round(cy-24+b+hh/2)],
            'score':min(horizontal,vertical),'blue_share':blue_share,'evidence':'empty blue card and centred neutral plus geometry'})
    return found[0] if len(found)==1 else None


class CardPageVision:
    def __init__(self,profile,ocr_bundle=None):
        self.profile=profile;self.set_reader=None;self.ocr_bundle=ocr_bundle or ROOT/'resource'
        self.expected_set=profile.get('expected_set',1)
        if type(self.expected_set) is not int or not 1<=self.expected_set<=10:raise ValueError('Expected namecard Set must be 1..10')
        if len(profile.get('home_anchors',[]))<2:raise ValueError('Two calibrated card-page anchors are required')
        if not profile.get('slots') or not profile.get('plus_template'):raise ValueError('Missing card-grid calibration')

    def check_new_card_templates(self):
        for anchor in self.profile['home_anchors']:check_anchor(anchor,'home')
        for file in [self.profile['plus_template'],*self.profile.get('plus_alternatives',[])]:
            read_template(file,(27,27),'home')
        check_anchor(self.profile.get('save_anchor'),'handles')

    def match(self,frame,item):
        x,y,w,h=item['roi']
        template=cv2.imdecode(np.frombuffer((ROOT/item['file']).read_bytes(),np.uint8),1)
        if template is None or frame.shape[:2]!=(720,1280):return False
        return float(cv2.matchTemplate(frame[y:y+h,x:x+w],template,cv2.TM_CCOEFF_NORMED)[0,0])>=item.get('threshold',.94)

    def current_page(self,frame):
        """1280x720. The sidebar recentres after every Set change."""
        if not all(self.match(frame,a) for a in self.profile['home_anchors']):return None
        if self.set_reader is None:self.set_reader=EditorOcr(self.ocr_bundle)
        number=self.set_reader.set_number(frame,self.profile.get('set_number_roi',[410,98,75,30]))
        if not number:return None
        if self.set_reader.set_number(frame,[280,327,88,30])!=number:return None
        return number

    def is_home(self,frame):
        if getattr(self,'multi',False):return self.current_page(frame)==self.expected_set
        if not all(self.match(frame,a) for a in self.profile['home_anchors']):return False
        if self.set_reader is None:self.set_reader=EditorOcr(self.ocr_bundle)
        return self.set_reader.set_number(frame,self.profile.get('set_number_roi',[410,98,75,30]))==self.expected_set

    def new_slot(self,frame,*,allow_full=False):
        if not self.is_home(frame):raise RuntimeError('Original namecard page not recognized')
        x,y,w,h=self.profile['grid_roi']
        hits=[]
        for file in [self.profile['plus_template'],*self.profile.get('plus_alternatives',[])]:
            t=cv2.imdecode(np.frombuffer((ROOT/file).read_bytes(),np.uint8),1)
            scores=cv2.matchTemplate(frame[y:y+h,x:x+w],t,cv2.TM_CCOEFF_NORMED)
            for _ in range(2):
                _,score,_,at=cv2.minMaxLoc(scores)
                if score<.94:break
                cx,cy=x+at[0]+t.shape[1]/2,y+at[1]+t.shape[0]/2
                hits.append((score,cx,cy))
                scores[max(0,at[1]-25):at[1]+26,max(0,at[0]-25):at[0]+26]=-1
        if getattr(self,'multi',False):
            # Ignore white crosses in existing artwork. Every candidate needs
            # both the blue empty tile and the neutral, centred plus.
            verified=[{**hit,'index':i,'roi':slot} for i,slot in enumerate(self.profile['slots'])
                      if (hit:=empty_slot_plus(frame,slot)) is not None]
            if not verified and not hits:return None
            if len(verified)!=1 or any(np.hypot(x-verified[0]['point'][0],y-verified[0]['point'][1])>12
                                      for _,x,y in hits):
                raise RuntimeError('空位加号与蓝色底格无法唯一核对，已停止')
            return verified[0]
        if not hits:
            geometric=[{**candidate,'index':i,'roi':slot} for i,slot in enumerate(self.profile['slots'])
                       if (candidate:=empty_slot_plus(frame,slot)) is not None]
            if len(geometric)==1:return geometric[0]
            if allow_full and not geometric:return None
            raise RuntimeError('No unique confirmed new-card slot on this page; existing cards will not be edited')
        score,cx,cy=max(hits)
        if any(np.hypot(a-cx,b-cy)>12 for _,a,b in hits):raise RuntimeError('Ambiguous new-card buttons')
        slots=self.profile['slots']
        index=min(range(len(slots)),key=lambda i:(slots[i][0]+slots[i][2]/2-cx)**2+(slots[i][1]+slots[i][3]/2-cy)**2)
        sx,sy,sw,sh=slots[index]
        if np.hypot(sx+sw/2-cx,sy+sh/2-cy)>12:raise RuntimeError('New slot does not fit calibrated card grid')
        return {'index':index,'point':[round(cx),round(cy)],'roi':slots[index],'score':float(score)}

    def verify_occupancy(self,frame,occupied,reference=None):
        slots=self.profile['slots']
        if type(occupied) is not int or not 0<=occupied<=len(slots):
            raise RuntimeError('Invalid card occupancy')
        slot=self.new_slot(frame,allow_full=occupied==len(slots))
        if (slot['index'] if slot else len(slots))!=occupied:
            raise RuntimeError('名片页占用与已确认的空位或保存结果不符')
        if reference is not None:
            for x,y,w,h in slots[:occupied]:
                a=reference[y+24:y+h-24,x+24:x+w-24];b=frame[y+24:y+h-24,x+24:x+w-24]
                if not a.size or float(np.abs(a.astype(float)-b).mean())>4:
                    raise RuntimeError('已确认的名片缩略图发生变化，未继续新建')
        return slot

    def verify_saved(self,before,after,slot,expected):
        if not self.is_home(after):raise RuntimeError('Saving did not return to the original namecard page')
        n=slot['index'];slots=self.profile['slots'][:n+1]
        old=[before[y+24:y+h-24,x+24:x+w-24].astype(float) for x,y,w,h in slots[:n]]
        new=[after[y+24:y+h-24,x+24:x+w-24].astype(float) for x,y,w,h in slots]
        candidates=[]
        for index,(x,y,w,h) in enumerate(slots):
            target=cv2.resize(expected,(w,h),interpolation=cv2.INTER_AREA)[18:-18,18:-18]
            observed=after[y:y+h,x:x+w,::-1].astype(np.float32)[18:-18,18:-18]/255
            ink_a=np.linalg.norm(target-1,axis=2)>.25;ink_b=np.linalg.norm(observed-1,axis=2)>.25
            if ink_a.sum()<5:continue
            dilated=cv2.dilate(ink_b.astype(np.uint8),np.ones((5,5),np.uint8))>0
            recall=float((ink_a&dilated).sum()/ink_a.sum());mae=float(np.mean(np.abs(target-observed)))
            if recall>=.7 and mae<=.09:candidates.append((mae,index,recall))
        if not candidates:raise RuntimeError('Saved thumbnail differs from planned card')
        # The game can reorder custom cards after save. Match all old contents
        # one-to-one instead of assuming their slot indices remain unchanged.
        for mae,index,recall in sorted(candidates):
            costs=[[float(np.mean(np.abs(a-b))) for b in new] for a in old]
            def match(i,used,proof):
                if i==n:return proof
                for j in range(n+1):
                    if j==index or j in used or costs[i][j]>4:continue
                    result=match(i+1,used|{j},proof+[{'old_index':i,'new_index':j,'mae':costs[i][j]}])
                    if result is not None:return result
                return None
            proof=match(0,set(),[])
            if proof is not None:
                return {'protected_thumbnail_mae':[p['mae'] for p in proof],'old_card_assignment':proof,
                        'saved_index':index,'saved_thumbnail_mae':mae,'saved_thumbnail_ink_recall_2px':recall}
        raise RuntimeError('Existing card content changed or could not be matched; refusing next card')


class CapacityError(RuntimeError):
    """No New intent was sent during this scan."""


class CardSession:
    sets=None
    stop_permit=None
    config_sha256=None
    def __init__(self,device,folder,assets_for_plan):
        self.device=device;self.folder=Path(folder);self.assets_for_plan=assets_for_plan
        self.spec=json.loads((self.folder/'session.json').read_text(encoding='utf-8'))
        if self.spec.get('schema')!='ournotes.card-session/1':raise ValueError('Unsupported card session')
        self.profile=json.loads((ROOT/self.spec['page_profile']).read_text(encoding='utf-8'))
        if digest(ROOT/self.spec['page_profile'])!=self.spec['page_profile_sha256']:raise RuntimeError('Card page calibration changed')
        self.vision=CardPageVision(self.profile,ROOT/self.device.settings.get('ocr_bundle','resource'));self.state=None

        self.sets=(self.spec.get('studio_binding') or {}).get('sets')
        if self.sets is not None:
            self.sets=set_range(self.sets)
            if len(self.profile['slots'])!=9:raise ValueError('跨页实装需要每页九格校准')
            self.vision.multi=True

    def checkpoint(self):atomic_json(self.folder/'state.json',self.state)

    def check_stop(self):
        if stop_signature(self.folder/'STOP')!=self.stop_permit:
            raise StopRequested('Session STOP requested')

    def continue_session(self,permit):
        """Called under editor_lock. Consent applies to just this invocation."""
        self.stop_permit=permit
        try:
            self.check_stop()
            return self.run((self.folder/'state.json').is_file(),continuing=True)
        finally:self.stop_permit=None

    def select_page(self,wanted):
        """Only click a visible Set label. Never retry uncertain clicks."""
        for _ in range(11):
            self.check_stop()
            frame=self.device.screenshot()
            current=self.vision.current_page(frame)
            if type(current) is not int or not 1<=current<=10:
                raise RuntimeError('无法核对名片页页头和侧栏，请停在任一编号 Set 主页')
            self.vision.expected_set=current
            if current==wanted:return frame
            step=max(-3,min(3,wanted-current))
            target=current+step
            y=round(341.5+74.75*step)
            if self.vision.set_reader.set_number(frame,[280,y-15,88,30])!=target:
                raise RuntimeError(f'Set{current} → Set{target} 目标标签未识别，未点击')
            self.check_stop()
            if not self.device.controller.post_click(320,y).wait().succeeded:
                raise RuntimeError(f'切换至 Set{target} 的操作结果不确定，已停止')
            self.vision.expected_set=target
            time.sleep(.35)
            self.wait_home()
        raise RuntimeError('Set 导航未收敛')

    def checked_slot(self,frame):
        slot=self.vision.new_slot(frame)
        time.sleep(.15)
        again=self.vision.new_slot(self.device.screenshot())
        if (slot or {}).get('index')!=(again or {}).get('index'):
            raise RuntimeError('名片空位在两次截图之间发生变化，未新建')
        return slot

    def scan_pages(self,count):
        first,last=self.sets
        route=[]
        for page in range(first,last+1):
            self.state.update(scan_set=page)
            self.checkpoint()
            print(f'检索 Set{page}，需要 {count} 个空位',flush=True)
            slot=self.checked_slot(self.select_page(page))
            start=slot['index'] if slot else 9
            route.extend([page,i] for i in range(start,9))
            print(f'Set{page} 可确认 {9-start} 个空位',flush=True)
            if len(route)>=count:return route[:count]
        raise CapacityError(f'Set{first}～{last} 已确认空位不足，需要 {count} 个，确认 {len(route)} 个。无加号的页面按 0 计算，未新建名片。请减少选帧或扩大范围。')

    def wait_home(self,timeout=15):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            f=self.device.screenshot()
            if self.vision.is_home(f):return f
            time.sleep(.3)
        raise RuntimeError('Original card page did not appear; input will not be repeated')

    def wait_saved(self,before,slot,expected,after,timeout=15):
        """Home anchors can precede the asynchronous uploaded thumbnail."""
        deadline=time.monotonic()+timeout;error=None
        while time.monotonic()<deadline:
            try:
                proof=self.vision.verify_saved(before,after,slot,expected)
                self.vision.verify_occupancy(after,slot['index']+1)
                return after,proof
            except RuntimeError as exc:error=exc
            # No save/back/new input is repeated while waiting for the image.
            time.sleep(.2);after=self.device.screenshot()
        raise RuntimeError(f'Saved thumbnail did not settle: {error}')

    def navigate(self,kind,point,**intent):
        self.check_stop()
        f=self.device.screenshot()
        if kind=='new':
            slot=self.vision.new_slot(f)
            if not slot or slot['point']!=point or slot['index']!=intent['slot']['index']:
                raise RuntimeError('New-card slot moved')
        elif kind=='save':
            if not self.device.recognized(f) or drawer_open(f) or not self.vision.match(f,self.profile['save_anchor']):
                raise RuntimeError('Save button/editor not recognized')
            if point!=self.profile['save_point']:raise ValueError('Invalid save point')
        elif kind=='exit_saved':
            if self.state.get('phase')!='save_intent' or not self.device.recognized(f) or drawer_open(f):
                raise RuntimeError('Cannot leave an unverified saved editor')
            if point!=[65,40]:raise ValueError('Invalid editor return point')
        else:raise ValueError('Unsupported navigation')
        self.check_stop()
        if kind in ('new','save'):
            self.state.update(phase=kind+'_intent',**intent);self.checkpoint()
        with (self.folder/'navigation.jsonl').open('a',encoding='utf-8') as out:
            out.write(json.dumps({'at':time.time(),'kind':kind,'point':point,'card':self.state['index']})+'\n')
        if not self.device.controller.post_click(*point).wait().succeeded:raise RuntimeError('Navigation failed; not retried')

    def validate_job(self,folder):
        plan=json.loads((folder/'plan.json').read_text(encoding='utf-8'))
        if plan['account_label']!=self.device.settings['account_label']:raise RuntimeError('Wrong account label')
        for path,sha in [(plan['layout_file'],plan['layout_sha256']),(plan['inventory_file'],plan['inventory_sha256'])]:
            if digest(path)!=sha:raise RuntimeError('Layout/inventory changed')
        for asset in plan['assets'].values():
            if digest(ROOT/asset['source'])!=asset['sha256']:raise RuntimeError('Original material changed')
        profile=json.loads((folder/'profile.json').read_text(encoding='utf-8'))
        if plan.get('schema')=='ournotes.execution-plan/1':
            layout=json.loads(Path(plan['layout_file']).read_text('utf8'))
            if (layout['layers']!=plan['layers'] or layout.get('account_label')!=plan['account_label']
                    or layout.get('studio_job')!=plan.get('studio_job') or plan['canvas']!=profile['canvas']
                    or len({p['uid'] for p in plan['layers']})!=len(plan['layers'])
                    or not 1<=len(plan['layers'])<=min(profile['layer_limit'],200)):
                raise RuntimeError('Frozen layout, UID order or editor profile differs')
        return plan,profile

    def prepared_jobs(self,continuing):
        jobs=[(ROOT/j).resolve() for j in self.spec['jobs']]
        check_card_count(len(jobs))
        if len(set(jobs))!=len(jobs) or any(j.parent!=self.folder.resolve() for j in jobs):
            raise RuntimeError('Duplicate job or job outside session')
        validated=[]
        for relative,job in zip(self.spec['jobs'],jobs):
            frozen=self.spec['job_fingerprints'][relative]
            if digest(job/'plan.json')!=frozen['plan'] or digest(job/'profile.json')!=frozen['profile']:
                raise RuntimeError('Prepared job plan/profile changed')
            validated.append(self.validate_job(job))
        plans=[plan for plan,_ in validated]
        if all('stock_used' in p for p in plans):validate_batch_stock(plans)
        binding=self.spec.get('studio_binding')
        if continuing and (binding or any(p.get('studio_job') for p in plans)):
            current=studio_handoff(ROOT,plans,self.folder.name,(ROOT/self.spec['page_profile']).resolve(),continuing=True)
            if (not current or binding!=current or self.folder.resolve()!=(ROOT/'outputs/sessions'/self.folder.name).resolve()
                    or self.config_sha256!=binding['device_config_sha256']):
                raise RuntimeError('工作台原任务、审批范围或设备配置已改变，未继续')
        return jobs,validated

    def verify_boundary(self,jobs):
        """Reject an inconsistent parent before navigation, including during a scan."""
        s=self.state;i=s['index'];phase=s['phase']
        validate_saved_prefix(ROOT,self.folder.resolve(),self.spec,s)
        if (phase not in ('home','scanning','insufficient','new_intent','placing','placed','save_intent')
                or s.get('status') not in ('running','stopped','completed')
                or (i==len(jobs) and phase!='home') or (s.get('status')=='completed' and i!=len(jobs))
                or ('pending_save' in s)!=(phase=='save_intent')):
            raise RuntimeError('Invalid session checkpoint boundary')
        if s.get('device_config_sha256',self.config_sha256)!=self.config_sha256:
            raise RuntimeError('Device configuration changed since execution')
        if self.sets and phase=='home' and not s.get('route') and not i:phase='scanning'
        nav=self.folder/'navigation.jsonl'
        if phase in ('scanning','insufficient'):
            if not self.sets or i or s.get('route') or nav.exists():
                raise RuntimeError('Cannot restart a scan after a navigation intent')
            s['phase']='scanning'
        elif self.sets:
            validate_route(self.sets,s,len(jobs))
            self.vision.expected_set=s['route'][min(i,len(jobs)-1)][0]
        elif s.get('route'):raise RuntimeError('Unexpected Set route for single-page session')
        first_unstarted=i+int(phase in ('placing','placed','save_intent'))
        for job in jobs[first_unstarted:]:
            if (job/'state.json').exists() or (job/'actions.jsonl').exists():
                raise RuntimeError('Unaccounted child checkpoint or action history; New blocked')
        if phase in ('home','scanning','insufficient') and nav.exists():
            with nav.open(encoding='utf8') as stream:
                if any(json.loads(line)['card']>=i for line in stream):
                    raise RuntimeError('Unaccounted navigation intent; New blocked')

    def verify_draft_origin(self,index,profile):
        s=self.state;slot=s['slot'];path=self.folder/f'{index:03d}_home_before.png'
        home_hash=digest(path)
        if s.get('home_before_sha256',home_hash)!=home_hash:
            raise RuntimeError('Missing or changed home evidence for this draft')
        before=cv2.imdecode(np.frombuffer(path.read_bytes(),np.uint8),1)
        original=self.vision.verify_occupancy(before,slot['index'])
        if not original or original['point']!=slot['point']:raise RuntimeError('New slot evidence differs')
        with (self.folder/'navigation.jsonl').open(encoding='utf8') as stream:
            actions=[a for line in stream if (a:=json.loads(line))['card']>=index]
        if (len(actions)!=1 or actions[0]['card']!=index or actions[0]['kind']!='new'
                or actions[0]['point']!=slot['point']):
            raise RuntimeError('No unique New intent for this draft; no navigation repeated')
        if s['phase']!='new_intent':
            blank=self.folder/f'{index:03d}_new_blank.png'
            blank_hash=digest(blank)
            if (s.get('new_blank_sha256',blank_hash)!=blank_hash or
                    not EditorVision(profile).is_blank(cv2.imdecode(np.frombuffer(blank.read_bytes(),np.uint8),1))):
                raise RuntimeError('New blank draft evidence missing or changed')
            s['new_blank_sha256']=blank_hash
        s['home_before_sha256']=home_hash
        frame=self.device.screenshot()
        if not self.device.recognized(frame):raise RuntimeError('请停在原任务的新建草稿编辑页，未重放新建')
        if s['phase']=='new_intent' and (drawer_open(frame) or not EditorVision(profile).is_blank(frame)):
            raise RuntimeError('Interrupted New did not leave a verified blank draft')

    def verify_remaining_pages(self,index):
        """Recheck the original unconsumed slots, never silently change the route."""
        seen=set()
        for page,target in self.state['route'][index:]:
            if page in seen:continue
            seen.add(page)
            slot=self.checked_slot(self.select_page(page))
            if not slot or slot['index']!=target:
                raise RuntimeError(f'Set{page} 占用与原空位计划不符，未新建')

    def record_saved(self,job,child,frame,proof,*,reconciled=False):
        s=self.state;i=s['index'];pending=s['pending_save']
        path=self.folder/f'{i:03d}_home_saved.png';save(path,frame)
        evidence={'presave_sha256':pending['presave_sha256'],'home_saved_sha256':digest(path)}
        row={'job':str(job.relative_to(ROOT)),'slot':s['slot'],'layers':pending['count'],
             'comparison':pending['comparison'],'proof':proof,'evidence':evidence}
        if reconciled:row['reconciliation']={**evidence,'at':time.time(),'device_inputs_sent':0}
        child['status']='saved_verified';atomic_json(job/'state.json',child)
        s['saved'].append(row);s.pop('pending_save')
        s.pop('home_before_sha256',None);s.pop('new_blank_sha256',None)
        s.update(index=i+1,phase='home')
        if reconciled:
            if s.get('error'):s.setdefault('prior_errors',[]).append(s.pop('error'))
            s['status']='completed' if i+1==len(self.spec['jobs']) else 'stopped'
        self.checkpoint()
        return s

    def reconcile_saved_home(self):
        """Explicit screenshot-only recovery of a durable interrupted save.

        Requires the complete recorded placement and the exact pre-save/home
        screenshots. Never clicks Save, Back or New, including on failure.
        """
        self.state=json.loads((self.folder/'state.json').read_text('utf8'));s=self.state
        if s.get('session_sha256')!=digest(self.folder/'session.json'):raise RuntimeError('Session changed')
        i=s.get('index');jobs=self.spec['jobs'];pending=s.get('pending_save',{})
        if (s.get('phase')!='save_intent' or type(i) is not int or not 0<=i<len(jobs) or len(s.get('saved',[]))!=i):
            raise RuntimeError('Not an exact pending save boundary')
        job=(ROOT/jobs[i]).resolve()
        if job.parent!=self.folder.resolve():raise RuntimeError('Saved job outside session')
        frozen=self.spec['job_fingerprints'][jobs[i]]
        if digest(job/'plan.json')!=frozen['plan'] or digest(job/'profile.json')!=frozen['profile']:
            raise RuntimeError('Prepared save plan/profile changed')
        validate_saved_prefix(ROOT,self.folder.resolve(),self.spec,s)
        if s.get('device_config_sha256',self.config_sha256)!=self.config_sha256:
            raise RuntimeError('Device configuration changed since execution')
        plan,_=self.validate_job(job);child=json.loads((job/'state.json').read_text('utf8'))
        validate_checkpoint(plan,child,frozen['plan'],complete=True)
        if child.get('status') not in ('completed_unsaved','saved_verified'):
            raise RuntimeError('Incomplete placement cannot reconcile a save')
        beforefile=self.folder/f'{i:03d}_home_before.png';presave=self.folder/f'{i:03d}_before_save.png'
        if (pending.get('home_before_sha256')!=digest(beforefile) or pending.get('presave_sha256')!=digest(presave) or
                pending.get('count')!=len(plan['layers']) or not isinstance(pending.get('comparison'),dict)):
            raise RuntimeError('Durable pre-save evidence missing or changed; inspect manually')
        before=cv2.imdecode(np.frombuffer(beforefile.read_bytes(),np.uint8),1);frame=self.device.screenshot()
        from collage.render import Renderer
        expected=Renderer(self.assets_for_plan(plan),816,459).render(plan['layers'])
        if self.sets:
            validate_route(self.sets,s,len(jobs))
            self.vision.expected_set=s['route'][i][0]
        self.vision.verify_occupancy(before,s['slot']['index'])
        proof=self.vision.verify_saved(before,frame,s['slot'],expected)
        self.vision.verify_occupancy(frame,s['slot']['index']+1)
        return self.record_saved(job,child,frame,proof,reconciled=True)

    def run(self,resume=False,recover_current=False,*,continuing=False):
        statefile=self.folder/'state.json'
        if resume:
            self.state=json.loads(statefile.read_text(encoding='utf-8'))
            if self.state['session_sha256']!=digest(self.folder/'session.json'):raise RuntimeError('Session changed')
            if not continuing and self.state['phase'] in ('new_intent','save_intent'):
                raise RuntimeError('Interrupted navigation is uncertain; inspect screenshots before explicit reconciliation')
        elif statefile.exists():raise RuntimeError('Session already started; use resume')
        jobs,validated=self.prepared_jobs(continuing)
        if resume:
            self.verify_boundary(jobs)
            if self.state['status']=='completed':return self.state
        else:
            if (self.folder/'navigation.jsonl').exists() or any(self.folder.glob('*_home_before.png')):
                raise RuntimeError('Session state missing but execution evidence exists; New blocked')
            self.state={'schema':'ournotes.card-session-state/1','session_sha256':digest(self.folder/'session.json'),
                        'index':0,'phase':'scanning' if self.sets else 'home','saved':[],'status':'running'}
            if self.config_sha256:self.state['device_config_sha256']=self.config_sha256
            self.verify_boundary(jobs)
        if continuing:
            self.check_stop()
            self.state.setdefault('continuations',[]).append({'at':time.time(),'index':self.state['index'],
                'phase':self.state['phase'],'acknowledged_stop':self.stop_permit})
            self.checkpoint()
            if self.state['phase']=='save_intent':
                self.reconcile_saved_home()
                if self.state['status']=='completed':return self.state
            elif self.state['phase'] in ('new_intent','placing','placed'):
                self.verify_draft_origin(self.state['index'],validated[self.state['index']][1])
        if self.state.get('error'):self.state.setdefault('prior_errors',[]).append(self.state.pop('error'))
        if self.state['phase']=='scanning' and not continuing and resume:
            raise RuntimeError('Incomplete Set scan; use continue to recheck all slots')
        recheck_pages=resume and self.state['phase']!='scanning'
        self.state['status']='running'
        self.checkpoint()
        try:
            self.check_stop()
            if self.state['phase']=='scanning':
                self.vision.check_new_card_templates()
                route=self.scan_pages(len(jobs))
                self.state.update(route=route,phase='home')
                validate_route(self.sets,self.state,len(jobs))
                self.checkpoint()
            for index in range(self.state['index'],len(jobs)):
                self.check_stop()
                job=jobs[index];plan,profile=validated[index];assets=self.assets_for_plan(plan)
                beforefile=self.folder/f'{index:03d}_home_before.png'
                existing=job/'state.json'
                if (job/'STOP').exists():raise StopRequested('Child STOP requested')
                if self.sets:
                    if recheck_pages and self.state['phase']=='home':
                        self.verify_remaining_pages(index);recheck_pages=False
                    page,slot_index=self.state['route'][index]
                    self.vision.expected_set=page
                    print(f'第 {index+1}/{len(jobs)} 张 · Set{page} 第 {slot_index+1} 格',flush=True)
                resumed_draft=continuing and self.state['phase']!='home'
                if self.state['phase']=='home':
                    self.vision.check_new_card_templates()
                    vision=EditorVision(profile)
                    vision.check_new_card_templates(self.device,plan,assets)
                    if self.sets:
                        before=self.select_page(page)
                        slot=self.checked_slot(before)
                        if not slot or slot['index']!=slot_index:
                            raise RuntimeError(f'Set{page} 第 {slot_index+1} 格与预检不一致，未新建')
                        slot['set']=page
                    else:
                        before=self.wait_home();slot=self.vision.new_slot(before)
                    if index and (not self.sets or self.state['saved'][-1]['slot']['set']==page):
                        previous=self.folder/f'{index-1:03d}_home_saved.png'
                        reference=cv2.imdecode(np.frombuffer(previous.read_bytes(),np.uint8),1)
                        self.vision.verify_occupancy(before,self.state['saved'][-1]['slot']['index']+1,reference)
                    remaining=len(self.profile['slots'])-slot['index']
                    if not self.sets and len(jobs)-index>remaining:
                        raise RuntimeError(f'Not enough calibrated card slots: need {len(jobs)-index}, available {remaining}; no new card created')
                    save(beforefile,before)
                    self.navigate('new',slot['point'],slot=slot,home_before_sha256=digest(beforefile))
                before=cv2.imdecode(np.frombuffer(beforefile.read_bytes(),np.uint8),1)
                executor=PlacementExecutor(self.device,plan,assets,profile,job)
                executor.session_check_stop=self.check_stop
                if self.state['phase']=='new_intent':
                    frame=self.device.settled()
                    vision=EditorVision(profile)
                    deadline=time.monotonic()+3
                    while not vision.is_blank(frame) and time.monotonic()<deadline:
                        time.sleep(.12);frame=self.device.screenshot()
                    if not vision.is_blank(frame):raise RuntimeError('New card is not blank; no artwork added')
                    blank=self.folder/f'{index:03d}_new_blank.png';save(blank,frame)
                    self.state.update(phase='placing',new_blank_sha256=digest(blank));self.checkpoint()
                if self.state['phase']=='placing':
                    previous=json.loads(existing.read_text(encoding='utf-8')) if existing.exists() else None
                    if previous is None and (job/'actions.jsonl').exists():
                        raise RuntimeError('Missing child state after editor actions, refusing to restart')
                    if previous is None or previous['status']!='completed_unsaved':
                        if previous and previous['status'] not in ('starting','running','stopped'):
                            raise RuntimeError('Unexpected placement status; refusing to restart')
                        if resumed_draft:result=executor.run(previous is not None,auto_recover=True)
                        else:result=executor.run(bool(previous),recover_current)
                        if result['status']!='completed_unsaved':raise RuntimeError('Placement did not finish')
                    self.state['phase']='placed';self.checkpoint()
                if self.state['phase']=='placed':
                    loading_placed=executor.state is None
                    if loading_placed:executor.load_checkpoint(complete=True)
                    validate_checkpoint(plan,executor.state,self.spec['job_fingerprints'][self.spec['jobs'][index]]['plan'],complete=True)
                    if executor.state['status']!='completed_unsaved':
                        raise RuntimeError('Incomplete card cannot be saved')
                    self.check_stop()
                    count,frame=executor.count()
                    if count!=len(plan['layers']):raise RuntimeError('Final layer count differs; card not saved')
                    if loading_placed and continuing:executor.verify_completed_canvas(frame)
                    if executor.vision.selection(frame):frame=executor.act('tap',[1065,500])
                    comparison=executor.compare_prefix(len(plan['layers'])-1,frame)
                    save(self.folder/f'{index:03d}_before_save.png',getattr(executor,'comparison_frame',frame))
                    home_hash=digest(beforefile)
                    if home_hash!=self.state.get('home_before_sha256',home_hash):
                        raise RuntimeError('Home evidence changed before save')
                    pending={'count':count,'comparison':comparison,
                        'presave_sha256':digest(self.folder/f'{index:03d}_before_save.png'),
                        'home_before_sha256':home_hash}
                    self.navigate('save',self.profile['save_point'],pending_save=pending)
                    # Verified locally: Save keeps the editor open. Return only
                    # after the unchanged final artwork/editor is observed.
                    time.sleep(.5)
                    saved_frame=self.device.screenshot()
                    if self.device.recognized(saved_frame):
                        executor.compare_prefix(len(plan['layers'])-1,saved_frame)
                        self.navigate('exit_saved',[65,40])
                    after=self.wait_home()
                    from collage.render import Renderer
                    expected=Renderer(assets,816,459).render(plan['layers'])
                    after,proof=self.wait_saved(before,self.state['slot'],expected,after)
                    self.record_saved(job,executor.state,after,proof)
                    print(f'Card {index+1}/{len(jobs)} saved and original page verified ({count} layers)',flush=True)
            final=self.wait_home()
            if resume and self.state['saved']:
                path=self.folder/f'{len(jobs)-1:03d}_home_saved.png'
                reference=cv2.imdecode(np.frombuffer(path.read_bytes(),np.uint8),1)
                self.vision.verify_occupancy(final,self.state['saved'][-1]['slot']['index']+1,reference)
            save(self.folder/'final_home.png',final)
            self.state['status']='completed';self.checkpoint()
            return self.state
        except BaseException as exc:
            if isinstance(exc,CapacityError) and self.state['phase']=='scanning':
                self.state['phase']='insufficient'
            self.state['status']='stopped';self.state['error']=str(exc);self.checkpoint()
            try:save(self.folder/'stopped.png',self.device.screenshot())
            except Exception:pass
            raise
