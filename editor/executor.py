"""Screenshot-verified, ordered editor placement with durable checkpoints."""
from pathlib import Path
from copy import deepcopy
import hashlib,json,math,time
import cv2
import numpy as np
from device import ROOT,drawer_open
from collage.render import Renderer
from ui_inventory_matcher import UiMatcher
from tools.collect_inventory_pages import thumb,overlap_shift
from .images import save
from .vision import EditorVision,fit_visible_art,rotate_vector,angle_error
from .ocr import EditorOcr
from .plan import digest
from .profile import execution_profile


def atomic_json(path,value):
    path=Path(path);temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    # Windows refuses the rename while another process is reading the target
    # (the monitor and heartbeat read these files); retry briefly instead of
    # failing the whole run on a sharing violation.
    for attempt in range(8):
        try:
            temporary.replace(path);return
        except PermissionError:
            if attempt==7:raise
            time.sleep(.05*(attempt+1))


def validate_checkpoint(plan,state,plan_sha256,*,complete=False):
    """Bind every accepted layer and the one possible outstanding operation."""
    if state.get('plan_sha256')!=plan_sha256:raise RuntimeError('Plan changed since execution')
    if state.get('account_label',plan.get('account_label'))!=plan.get('account_label'):
        raise RuntimeError('Checkpoint account differs')
    layers=plan['layers'];done=state.get('completed');pending=state.get('inflight')
    if not isinstance(done,list) or len(done)>len(layers):raise RuntimeError('Invalid completed layer count')
    for i,(row,layer) in enumerate(zip(done,layers)):
        if (row.get('uid')!=layer['uid'] or row.get('asset_key')!=layer['asset_key'] or
                type(row.get('layer_count',i+1)) is not int or row.get('layer_count',i+1)!=i+1):
            raise RuntimeError('Checkpoint UID order, material or count differs')
    i=len(done)
    if complete and (pending is not None or i!=len(layers)):
        raise RuntimeError('Incomplete placement checkpoint')
    if pending is not None:
        if (not isinstance(pending,dict) or type(pending.get('index')) is not int or pending['index']!=i or
                i>=len(layers) or pending.get('uid')!=layers[i]['uid'] or
                pending.get('asset_key',layers[i]['asset_key'])!=layers[i]['asset_key'] or
                pending.get('phase') not in ('prepare','add_intent','duplicate_intent','transform')):
            raise RuntimeError('Pending transform or addition differs from the next planned layer')


def artwork_mask(profile,selection):
    """Exclude only the clipped canvas corners and measured selection UI."""
    x,y,w,h=profile['canvas'];valid=np.ones((h,w),np.uint8)
    radius=profile.get('canvas_corner_radius',14 if (w,h)==(816,459) else 0)
    if radius:
        yy,xx=np.indices((h,w));dx=np.minimum(xx,w-1-xx);dy=np.minimum(yy,h-1-yy)
        valid[(dx<radius)&(dy<radius)&((dx-radius)**2+(dy-radius)**2>radius**2)]=0
    if selection:
        points=selection['handles'];u=rotate_vector((18,0),selection['angle']);v=rotate_vector((0,18),selection['angle'])
        corners=[np.array(points['duplicate'])+u+v,np.array(points['delete'])-u+v,
                 np.array(points['rotate'])-u-v,np.array(points['scale'])+u-v]
        for center in points.values():cv2.circle(valid,(round(center[0]-x),round(center[1]-y)),37,0,-1)
        cv2.polylines(valid,[np.array([[round(a-x),round(b-y)] for a,b in corners],np.int32)],True,0,5)
    return valid


def duplicate_is_safe(selection,require_all_handles=False):
    if selection is None:return False
    x,y=selection['handles']['duplicate']
    if not (150<=x<=1070 and 100<=y<=620):return False
    if require_all_handles:
        if selection.get('joint_confidence_fallback'):return False
        if selection.get('inferred_handles') or selection.get('inferred_handle'):return False
        if set(selection.get('handles',{}))!={'duplicate','delete','scale','rotate'}:return False
        # Reserve the icon radius plus copy translation on ALL four corners.
        # A clickable copy button alone does not mean its copy is readable.
        return all(120<=a<=1160 and 145<=b<=590 for a,b in selection['handles'].values())
    return True

def duplicate_hit_point(selection):
    """Stay in the measured copy disc, away from neighbouring touch boxes.

    At diagonal angles tiny objects have overlapping axis-aligned control hit
    areas. The visible icon centre can hit Scale instead of Copy. Search only
    inside Copy's blue disc, without changing any recognition threshold.
    """
    origin=np.asarray(selection['handles']['duplicate'],float)
    if selection.get('inferred_handles') or selection.get('inferred_handle') or len(selection['handles'])!=4:return origin.tolist()
    others=[np.asarray(p,float) for k,p in selection['handles'].items() if k!='duplicate']
    clearance=lambda p:min(float(np.max(np.abs(p-other))) for other in others)
    if clearance(origin)>=56:return origin.tolist()
    center=np.asarray(selection.get('center',np.mean(list(selection['handles'].values()),axis=0)),float)
    candidates=[origin]
    for radius in (14,20):
        for angle in np.linspace(0,2*math.pi,32,endpoint=False):
            point=origin+radius*np.array([math.cos(angle),math.sin(angle)])
            if 150<=point[0]<=1070 and 100<=point[1]<=620:candidates.append(point)
    return max(candidates,key=lambda p:(clearance(p),float(np.dot(p-origin,origin-center)))).tolist()

def coarse_ink_metrics(reference,observed,valid):
    """Smoothing-tolerant artwork comparison used after independent proof.

    Removes UI pixels first so button blue/shadows do not bleed into the
    comparison, then compares smoothed RGB and shape coverage. Used by the
    button-first and measured-placement paths only; the strict per-pixel
    threshold stays the first gate.
    """
    mask=valid>0
    if int(mask.sum())<max(64,mask.size//2):return None
    left=reference.copy();right=observed.copy();left[~mask]=1;right[~mask]=1
    if not np.isfinite(left).all() or not np.isfinite(right).all():return None
    left=cv2.GaussianBlur(left,(0,0),1.5);right=cv2.GaussianBlur(right,(0,0),1.5)
    mae=float(np.abs(left[mask]-right[mask]).mean())
    a=(np.linalg.norm(left-1,axis=2)>.55)&mask;b=(np.linalg.norm(right-1,axis=2)>.55)&mask
    kernel=np.ones((11,11),np.uint8)
    if max(int(a.sum()),int(b.sum()))<16:p=r=1.
    else:
        p=float((b&(cv2.dilate(a.astype(np.uint8),kernel)>0)).sum()/max(1,b.sum()))
        r=float((a&(cv2.dilate(b.astype(np.uint8),kernel)>0)).sum()/max(1,a.sum()))
    return {'mae':mae,'precision':p,'recall':r,'expected_pixels':int(a.sum()),'observed_pixels':int(b.sum())}


def coarse_passes(metrics):
    return metrics is not None and math.isfinite(metrics['mae']) and metrics['mae']<=.045 and min(metrics['precision'],metrics['recall'])>=.85


def stalled_scale_retry_step(step,desired_error,allow,already_used,retry_pixels):
    """One bounded retry when a radial gesture produced no measured change.

    A sub-pixel pointer endpoint can round back to the current size, so the
    unchanged 0.32x gain keeps repeating a gesture the game ignores. This only
    re-issues one larger, still measured gesture; the caller's geometry
    tolerance and final readback are unchanged.
    """
    if not allow or already_used:return None
    source=step if abs(step)>1e-6 else desired_error
    if abs(source)<1e-9:return None
    return math.copysign(float(retry_pixels),source)


def background_scale_step(error,gain=None,coarse=False):
    response=6. if gain is None else gain
    limit=(30 if gain is None else 45) if coarse and abs(error)>40 else (12 if gain is None else 30)
    return float(np.clip(error*(1. if gain is None else .8)/response,-limit,limit))


def addition_evidence(expected,observed,alternative,valid):
    changed=(np.max(np.abs(expected-alternative),axis=2)>.10)&valid
    pixels=int(changed.sum())
    if pixels<12:return {'verified':False,'pixels':pixels,'reason':'insufficient visible difference; OCR count required'}
    advantage=float(np.mean((observed[changed]-alternative[changed])**2-(observed[changed]-expected[changed])**2))
    return {'verified':advantage>.01,'pixels':pixels,'mse_advantage':advantage,
            'reason':'expected prefix fits better than missing-layer hypothesis' if advantage>.01 else 'ambiguous; OCR count required'}


class StopRequested(RuntimeError):
    """A pause was observed before the next input was dispatched."""


class PlacementExecutor:
    def __init__(self,device,plan,assets,profile,folder):
        from .view import load_view
        profile=execution_profile(load_view(folder,profile))
        self.device=device;self.plan=plan;self.assets=assets;self.profile=profile;self.folder=Path(folder)
        self.vision=EditorVision(profile);self.matcher=None;self.ocr=None;self.action_index=0
        self.calibrations={k:v for k,v in profile.get('asset_calibrations',{}).items()
                           if k in plan['assets'] and v['source_sha256']==plan['assets'][k]['sha256']}
        self.state=None
        if (self.folder/'actions.jsonl').exists():
            with (self.folder/'actions.jsonl').open(encoding='utf-8') as log:
                self.action_index=sum(1 for _ in log)

    def checkpoint(self):atomic_json(self.folder/'state.json',self.state)

    def check_stop(self):
        if getattr(self,'session_check_stop',None):self.session_check_stop()
        paths=[self.folder/'STOP',*map(Path,self.profile.get('additional_stop_files',[]))]
        if any(p.exists() for p in paths):raise StopRequested('STOP file found; paused before next action')

    def add_once(self,phase,point):
        self.check_stop()
        op=self.state['inflight']
        op.update(phase=phase,action_number=self.action_index+1,point=point)
        if phase=='duplicate_intent':op['copy_source']=self.state['selection_hint']
        self.checkpoint()
        try:return self.act('tap',point)
        except StopRequested:
            # act checks STOP before assigning the action number. Only this
            # exact boundary proves that no tap was even submitted.
            if self.action_index<op['action_number']:
                op['phase']='prepare';op.pop('point');op.pop('action_number');op.pop('copy_source',None);self.checkpoint()
            raise

    def act(self,kind,points,duration=.6):
        self.check_stop();self.action_index+=1
        event={'number':self.action_index,'at':time.time(),'layer':self.state.get('inflight'),'kind':kind,'points':points}
        if kind in ('drag','path') and (event['layer'] or {}).get('phase')=='transform':
            event['selection_before']=getattr(self,'last_measured_selection',None)
            event['selection_hint']=self.state.get('selection_hint')
        # Intent is durable before input. An interrupted add is never blindly retried.
        with (self.folder/'actions.jsonl').open('a',encoding='utf-8') as log:log.write(json.dumps(event,ensure_ascii=False)+'\n')
        if kind=='path':self.device.path(points,duration)
        else:self.device.perform(kind,points,duration)
        if self.device.settings.get('editor_transport',{}).get('mode')=='fast':time.sleep(.033)
        return self.device.settled()

    def panel_open(self,frame):
        anchor=self.profile['panel_anchor'];x,y,w,h=anchor['roi']
        t=cv2.imdecode(np.frombuffer((ROOT/anchor['file']).read_bytes(),np.uint8),1)
        return float(cv2.matchTemplate(frame[y:y+h,x:x+w],t,cv2.TM_CCOEFF_NORMED)[0,0])>anchor['threshold']

    def wait_for(self,predicate,frame,message,timeout=2):
        deadline=time.monotonic()+timeout
        while not predicate(frame):
            self.check_stop()
            if time.monotonic()>=deadline:raise RuntimeError(message)
            time.sleep(.025);frame=self.device.screenshot()
        return frame

    def wait_still(self,frame,timeout=2.0):
        """Wait for two consecutive drawer frames to agree, without any input."""
        deadline=time.monotonic()+timeout;previous=None
        while time.monotonic()<deadline:
            sample=cv2.resize(frame[440:704,20:1260],(310,66)).astype(np.float32)
            if previous is not None and float(np.mean(np.abs(sample-previous)))<.4:return frame
            previous=sample;time.sleep(.12);frame=self.device.screenshot()
        return frame

    def count(self):
        frame=self.device.settled()
        if drawer_open(frame):raise RuntimeError('Layer count requested with inventory drawer open')
        if not self.panel_open(frame):frame=self.act('tap',[1160,40])
        frame=self.wait_for(self.panel_open,frame,'Layer panel did not open')
        if self.ocr is None:self.ocr=EditorOcr(ROOT/self.device.settings.get('ocr_bundle','resource'))
        previous=None;previous_crop=None
        for attempt in range(8):
            try:
                result=self.ocr.layer_count(frame,self.profile['layer_counter_roi'])
                x,y,w,h=result.get('roi',self.profile['layer_counter_roi']);crop=frame[y:y+h,x:x+w].astype(np.int16)
                # Touch sparkles can turn a confident '19' into '49'. Read two
                # matching counts from a stable counter, without repeating input.
                stable=previous_crop is not None and float(np.mean(np.abs(crop-previous_crop)))<.6
                if previous==result['used'] and stable:break
                previous=result['used'];previous_crop=crop
            except RuntimeError:
                # Fast capture can see a click sparkle crossing the counter.
                # Re-read only; never repeat the panel/add/delete input.
                previous=None;previous_crop=None
            time.sleep(.12);frame=self.device.screenshot()
        else:raise RuntimeError('Layer counter did not give two stable matching readings')
        if result['maximum']!=self.plan['layer_limit']:raise RuntimeError('Live editor layer limit differs from plan')
        if getattr(self,'folder',None):
            with (self.folder/'counters.jsonl').open('a',encoding='utf8') as log:
                log.write(json.dumps({'at':time.time(),**result,'stable_matching_reads':2})+'\n')
        frame=self.act('tap',[1160,40])
        frame=self.wait_for(lambda f:not self.panel_open(f),frame,'Layer panel did not close')
        return result['used'],frame

    def selected(self,frame):
        state=getattr(self,'state',None)
        answer=self.vision.selection(frame,state.get('selection_hint') if state else None)
        if answer is None and self.device.settings.get('editor_transport',{}).get('mode')=='fast':
            for _ in range(6):
                time.sleep(.033);frame=self.device.screenshot()
                answer=self.vision.selection(frame,state.get('selection_hint') if state else None)
                if answer is not None:break
        if answer is None:raise RuntimeError('Four selection handles are not reliably visible')
        if self.device.settings.get('editor_transport',{}).get('mode')=='fast':
            # The editor can still animate a transform after touch-up. Acting
            # on a transitional pose can hit a different handle on the next
            # gesture. Require two consecutive consistent geometric readings.
            for _ in range(10):
                time.sleep(.05);new_frame=self.device.screenshot()
                fresh=self.vision.selection(new_frame,state.get('selection_hint') if state else None)
                if fresh is None:continue
                consistent=(np.linalg.norm(np.array(fresh['center'])-answer['center'])<=.6
                    and abs(fresh.get('outer_width',0)-answer.get('outer_width',0))<=.7
                    and abs(angle_error(fresh.get('angle',0),answer.get('angle',0)))<=.5)
                answer=fresh;frame=new_frame
                if consistent:break
            else:raise RuntimeError('Selected geometry did not settle; no further input sent')
        self.latest_selection_frame=frame
        self.last_measured_selection=answer
        if state is not None and not answer.get('inferred_handles') and not answer.get('inferred_handle'):
            # Reuse actual newly observed corners. Otherwise a duplicate's
            # offset can force four full-screen searches several times per layer.
            state['selection_hint']={**answer,'source':'measured_current_selection'}
        return answer

    def locate_stamp(self,key,frame,kind='stamp'):
        if self.matcher is None or getattr(self,'matcher_kind','stamp')!=kind:
            self.matcher=UiMatcher(kind);self.matcher_kind=kind
        cached=self.device.settings.get('editor_transport',{}).get('stamp_text_positions',{}).get(key) if hasattr(self,'device') and self.device else None
        if kind=='stamp' and cached:
            result=self.matcher.identify(frame,*cached,self.plan['assets'][key]['category'])
            if result['asset_key']==key:return {'rmse':result['candidates'][0]['rmse'],'center':cached,'cached_position_verified':True}
        best=None
        # Some text assets have a square transparent source. The second-row
        # thumbnail extends below y=684 even though its visible ink does not.
        # Keep that padding in the search so the full template can fit.
        search=cv2.GaussianBlur(frame[458:704,20:1260].astype(np.float32),(3,3),.7)
        for candidate,template,mask in self.matcher.variants:
            if candidate!=key:continue
            h,w=template.shape[:2]
            if h>search.shape[0] or w>search.shape[1]:continue
            value,_,at,_=cv2.minMaxLoc(cv2.matchTemplate(search,template,cv2.TM_SQDIFF,mask=mask))
            error=math.sqrt(max(0,value)/(int(mask.sum())*3))
            if best is None or error<best['rmse']:best={'rmse':error,'center':[at[0]+20+w/2,at[1]+458+h/2]}
        if best is None or best['rmse']>22:return None
        cx,cy=best['center']
        result=self.matcher.identify(frame,cx,cy,self.plan['assets'][key]['category'])
        if result['asset_key']!=key:return None
        return best

    def add_from_inventory(self,key,frame):
        if self.assets[key].kind=='background' and 'background' in self.profile.get('supported_kinds',[]):
            return self.add_background_from_inventory(key,frame)
        if self.assets[key].kind!='stamp':raise RuntimeError('This adapter currently supports verified stamp material only')
        if not drawer_open(frame):frame=self.act('tap',[830,670])
        frame=self.wait_for(drawer_open,frame,'Stamp drawer failed to open')
        category=self.plan['assets'][key]['category'];tab={1:120,2:412,3:265}.get(category)
        if tab is None:raise RuntimeError('Unknown stamp subcategory')
        cached=self.device.settings.get('editor_transport',{}).get('stamp_text_anchors',[]) if category==2 else []
        def known_text(f):
            if len(cached)<2:return False
            for item in cached:
                x,y,w,h=item['roi'];t=cv2.imdecode(np.frombuffer((ROOT/item['file']).read_bytes(),np.uint8),1)
                if float(np.mean(np.abs(f[y:y+h,x:x+w].astype(float)-t)))>8:return False
            return True
        if not known_text(frame):
            frame=self.act('tap',[830,375]);frame=self.act('tap',[tab,427])
            # The thumbnail grid slides in after a subcategory change; matching
            # it while it moves finds nothing and looks like a missing material.
            frame=self.wait_still(frame)
        # Check the selected subtab highlight, never select art on a guessed page.
        left={1:49,2:340,3:194}[category]
        hsv=cv2.cvtColor(frame[420:434,left+8:left+40],cv2.COLOR_BGR2HSV)
        if np.mean((hsv[:,:,0]>70)&(hsv[:,:,0]<105)&(hsv[:,:,1]>60)&(hsv[:,:,2]>130))<.25:
            raise RuntimeError('Requested inventory subcategory is not highlighted')
        # Bounded return to left edge, then overlapping horizontal scans.
        for _ in range(8):
            position=thumb(frame)
            if position is None or position[0]<=40:break
            frame=self.act('drag',[300,580,1080,580],1.)
        if thumb(frame) and thumb(frame)[0]>40:raise RuntimeError('Inventory left edge not confirmed')
        for page in range(20):
            match=self.locate_stamp(key,frame) or (self.wait_still(frame) is not None and
                                                   self.locate_stamp(key,self.device.screenshot()))
            if match:
                frame=self.add_once('add_intent',match['center'])
                default=self.calibrations.get(key,{}).get('default_selection')
                if default:self.state['selection_hint']={**default,'source':'expected_default_on_new_add'}
                frame=self.wait_for(lambda f:not drawer_open(f) and self.vision.selection(f,self.state.get('selection_hint')) is not None,
                                    frame,'Material tap did not add a layer; not retried')
                self.selected(frame);return frame
            position=thumb(frame)
            if position is None or position[1]>=1238:break
            previous=frame;frame=self.act('drag',[1000,580,700,580],1.)
            shift=overlap_shift(previous,frame)
            if shift is None or shift['score']<.60 or shift['dx']<5:raise RuntimeError('Inventory scroll alignment uncertain')
        raise RuntimeError(f'Material not confidently found in current inventory: {key}')

    def add_background_from_inventory(self,key,frame):
        if self.assets[key].kind!='background' or self.assets[key].capacity is not None:
            raise RuntimeError('Background adapter only permits explicitly repeatable owned backgrounds')
        if not drawer_open(frame):frame=self.act('tap',[450,670])
        frame=self.wait_for(drawer_open,frame,'Background drawer did not open')
        category=self.plan['assets'][key].get('category',1)
        tabs={1:([250,427],(58,90),'General'),2:([650,427],(458,490),'Story')}
        if category not in tabs:raise RuntimeError('Unknown background subcategory')
        point,(highlight_left,highlight_right),label=tabs[category]
        frame=self.act('tap',[450,375]);frame=self.act('tap',point)
        def highlighted(f):
            hsv=cv2.cvtColor(f[420:434,highlight_left:highlight_right],cv2.COLOR_BGR2HSV)
            return np.mean((hsv[:,:,0]>70)&(hsv[:,:,0]<105)&(hsv[:,:,1]>60)&(hsv[:,:,2]>130))>.25
        frame=self.wait_for(highlighted,frame,f'{label} background tab not confirmed')
        answer=[None]
        def found(f):answer[0]=self.locate_stamp(key,f,'background');return answer[0] is not None
        frame=self.wait_for(found,frame,'Owned background was not confidently identified')
        self.state['last_background_locate']={'asset_key':key,'rmse':answer[0]['rmse'],'center':answer[0]['center']}
        frame=self.add_once('add_intent',answer[0]['center'])
        frame=self.wait_for(lambda f:not drawer_open(f) and self.vision.selection(f) is not None,
                            frame,'Background did not become a selected layer')
        return frame

    def calibrate(self,key,frame,underlay=None):
        selection=self.selected(frame);width=selection['outer_width']-36
        fit=fit_visible_art(frame,self.assets[key],selection,self.profile['canvas'],underlay=underlay)
        offset=rotate_vector(np.array(fit['center'])-selection['center'],-selection['angle'])/fit['width_pixels']
        result={'width_ratio':fit['width_pixels']/width,'offset_per_width':offset.tolist(),
                'source_sha256':self.plan['assets'][key]['sha256'],'measurement':fit}
        self.calibrations[key]=result;atomic_json(self.folder/'calibration.json',self.calibrations)
        self.state['calibration_sha256']=digest(self.folder/'calibration.json');self.checkpoint()
        return result

    def read_pose(self,key,selection):
        c=self.calibrations[key];width=(selection['outer_width']-36)*c['width_ratio']
        center=np.array(selection['center'])+rotate_vector(np.array(c['offset_per_width'])*width,selection['angle'])
        x,y,w,h=self.profile['canvas']
        return {'x':float((center[0]-x)/w),'y':float((center[1]-y)/h),'width':float(width/w),'angle':selection['angle'],
                'geometry_evidence':selection.get('evidence','four observed selection handles'),
                'inferred_handles':selection.get('inferred_handles',[])}

    def stable_rotation_frame(self,frame):
        """Read back an actual gesture twice before choosing another rotation."""
        previous=None;last_error=None
        for attempt in range(9):
            self.check_stop()
            if attempt:time.sleep(.06);frame=self.device.screenshot()
            try:current=self.selected(frame)
            except RuntimeError as exc:
                if 'Four selection handles are not reliably visible' not in str(exc):raise
                previous=None;last_error=exc;continue
            if (previous is not None and abs(angle_error(current['angle'],previous['angle']))<=.45 and
                    np.linalg.norm(np.array(current['center'])-previous['center'])<=1 and
                    abs(current['outer_width']-previous['outer_width'])<=1):return frame
            previous=current
        if previous is None and last_error:raise last_error
        return frame  # normal convergence/final-geometry checks still decide

    def predict_selection(self,selection,center=None,width=None,height=None,angle=None,source='predicted_transform'):
        center=np.array(selection['center'] if center is None else center);width=selection['outer_width'] if width is None else width
        height=selection['outer_height'] if height is None else height;angle=selection['angle'] if angle is None else angle
        points={name:(center+rotate_vector(offset,angle)).tolist() for name,offset in
                [('duplicate',(-width/2,-height/2)),('delete',(width/2,-height/2)),('scale',(-width/2,height/2)),('rotate',(width/2,height/2))]}
        self.state['selection_hint']={'center':center.tolist(),'outer_width':width,'outer_height':height,'angle':angle,'handles':points,'source':source}

    def transform(self,layer,frame):
        key=layer['asset_key'];x,y,w,h=self.profile['canvas']
        fast=self.device.settings.get('editor_transport',{}).get('mode')=='fast'
        # Work at the canvas center with all handles in view before moving to the
        # final possibly overlapping position.
        selection=self.selected(frame)
        stage=np.array([x+w/2,y+h/2])
        large_rotation=self.assets[key].kind=='background' and layer['width']*w>300 and abs(angle_error(layer['angle'],selection['angle']))>1.5
        if large_rotation:stage[1]=360
        delta=stage-selection['center']
        radius=max(np.linalg.norm(np.array(p)-selection['center']) for p in selection['handles'].values())+35
        cx,cy=selection['center']
        # A copied layer can still be scaled far beyond its current outline, and
        # a handle that drifts under the bottom tab bar cannot be read back. Keep
        # room for the planned size plus one scale step before skipping staging.
        planned_radius=max(radius,layer['width']*w*.75+36)
        margin=45
        safe_here=(180<cx-planned_radius-margin and cx+planned_radius+margin<1100 and
                   90<cy-planned_radius-margin and cy+planned_radius+margin<635)
        if np.linalg.norm(delta)>2 and (not fast or not safe_here or large_rotation or
                (self.assets[key].kind=='background' and self.profile.get('stage_background_transforms',False))):
            start=np.rint(selection['center']);end=start+delta
            self.predict_selection(selection,center=np.array(selection['center'])+np.rint(end)-start,source='measured_before_translation')
            if (self.assets[key].kind=='background' and min(selection['outer_width'],selection['outer_height'])-36<80
                    and not selection.get('inferred_handles')):
                frame=self.act('tap',[1255,500])
            frame=self.act('drag',[*start,*end])
        if len(selection.get('inferred_handles',[]))>1:
            staged=self.selected(frame)
            if len(staged.get('inferred_handles',[]))>1:
                raise RuntimeError('Only two handles remain visible after staging; scaling/rotation needs measured handles or a smaller execution view')
        scale_gain=None
        coarse=self.assets[key].kind=='background' and self.profile.get('coarse_background_scaling',False)
        response_cache=None;response_key=None
        if coarse:
            response_cache=getattr(self.device,'background_scale_responses',None)
            if not isinstance(response_cache,dict):
                response_cache={};self.device.background_scale_responses=response_cache
            transport=self.device.settings.get('editor_transport',{})
            response_key=(key,self.calibrations[key].get('source_sha256'),w,h,
                          transport.get('mode'),transport.get('input'),transport.get('native_gestures',False))
            samples=response_cache.get(response_key,[])
            samples=[v for v in samples if isinstance(v,(int,float)) and math.isfinite(v) and .5<=v<=10]
            if samples:scale_gain=float(np.median(samples[-5:]))
        def trace(phase,attempt,selection):
            if not self.profile.get('transform_trace') or not getattr(self,'folder',None):return
            with (self.folder/'transform-observations.jsonl').open('a',encoding='utf8') as log:
                log.write(json.dumps({'at':time.time(),'uid':layer['uid'],'phase':phase,'attempt':attempt,
                    'target':layer,'measured':self.read_pose(key,selection)})+'\n')
        stalled_scale_retry=None;stalled_scale_retry_directions=set()
        for attempt in range(10):
            selection=self.selected(frame);actual=self.read_pose(key,selection)
            if len(selection.get('inferred_handles',[]))>1:
                raise RuntimeError('Scaling requires measured control handles; two-icon reconstruction permits translation recovery only')
            trace('scale',attempt,selection)
            desired_inner=layer['width']*w/self.calibrations[key]['width_ratio']
            current_inner=selection['outer_width']-36
            tolerance=max(.8,layer['width']*w*.01) if self.assets[key].kind=='background' else max(1.5,layer['width']*w*.018)
            width_error=abs(actual['width']-layer['width'])*w
            if width_error<=tolerance:break
            # At subpixel targets the pointer rounds to integer coordinates.
            # Stop an oscillation once the measured result meets the SAME
            # geometry tolerance that final verification already requires.
            # Pixel-prefix verification still runs; this does not widen it.
            if (attempt>=3 and self.assets[key].kind=='background' and
                    self.profile.get('quantized_background_scaling',False) and
                    width_error<=max(2.*self.profile.get('execution_view_scale',1.),layer['width']*w*.025)):
                break
            center=np.array(selection['center']);handle=np.array(selection['handles']['scale'])
            direction=handle-center;direction/=np.linalg.norm(direction)
            if fast and not self.device.settings.get('editor_transport',{}).get('native_gestures',False):
                ratio=(selection['outer_height']-36)/current_inner
                radius=np.linalg.norm(handle-center)
                desired_radius=math.hypot(desired_inner+36,desired_inner*ratio+36)/2
                # Measured UI response: corner radius changes by twice the
                # pointer's radial displacement (not the content-width delta).
                step=np.clip((desired_radius-radius)/2,-65,65)
                if scale_gain and self.assets[key].kind!='background':
                    # The radius model assumes a 2x response; this material can
                    # respond 5x, which made the loop overshoot and oscillate
                    # instead of converging. Apply the measured response.
                    step=float(np.clip(step*2.0/scale_gain,-65,65))
                if self.assets[key].kind=='background':
                    # Backgrounds showed a much larger response than the old
                    # fixed-radius model. Start small, then use measured width
                    # response; do not overshoot into the toolbar blindly.
                    step=background_scale_step(desired_inner-current_inner,scale_gain,coarse)
            else:step=np.clip((desired_inner-current_inner)*(.32 if scale_gain is None else .85/scale_gain),-65,65)
            minimum_step=self.profile.get('minimum_scale_drag_pixels',0.)
            if minimum_step and 0<abs(step)<minimum_step:step=math.copysign(minimum_step,step)
            if stalled_scale_retry is not None:
                step=stalled_scale_retry;stalled_scale_retry=None
            used_step=float(step)
            endpoint=handle+direction*step
            tangent=rotate_vector(direction,90)*(32 if fast else 18)
            # Prime tangentially so a final small radial adjustment is not lost
            # to the game's drag threshold. Never repeat an unobserved swipe.
            path=[(handle+tangent*t).tolist() for t in np.linspace(0,1,5)]
            path.extend((handle+direction*step*t+tangent*(1-t)).tolist() for t in np.linspace(0,1,13)[1:])
            if coarse:
                for _ in range(8):
                    if all(80<=a<=1200 and 90<=b<=630 for a,b in path):break
                    step*=.5
                    path=[(handle+tangent*t).tolist() for t in np.linspace(0,1,5)]
                    path.extend((handle+direction*step*t+tangent*(1-t)).tolist() for t in np.linspace(0,1,13)[1:])
                else:raise RuntimeError('Scale gesture has no safe path after staging')
            if fast:
                a=(selection['outer_height']-36)/current_inner;new_r=max(1,np.linalg.norm(handle-center)+2*float(step))
                b=72*(1+a);disc=max(0,b*b-4*(1+a*a)*(2592-4*new_r*new_r))
                predicted=max(1,(-b+math.sqrt(disc))/(2*(1+a*a)))
                if coarse and scale_gain is not None:
                    predicted=max(1,current_inner+scale_gain*float(step))
                minimum=(self.calibrations[key].get('minimum_selection',{}).get('outer_width',40)-36)*self.profile.get('execution_view_scale',1.)
                predicted=max(minimum,predicted)
                self.predict_selection(selection,width=predicted+36,height=predicted*a+36,source='predicted_scale')
            frame=self.act('path',path,.8)
            changed=self.selected(frame)['outer_width']-selection['outer_width']
            if getattr(self,'folder',None):
                # Small background pieces sit on the game's size grid; recording
                # each measured attempt keeps that grid reviewable instead of
                # guessing why a correction did not converge.
                with (self.folder/'scale-attempts.jsonl').open('a',encoding='utf8') as log:
                    log.write(json.dumps({'at':time.time(),'uid':layer.get('uid'),'attempt':attempt,
                        'desired_inner':round(float(desired_inner),2),'current_inner':round(float(current_inner),2),
                        'width_error':round(float(width_error),2),'step':round(used_step,2),
                        'changed':round(float(changed),2),'tolerance':round(float(tolerance),2)})+'\n')
            if abs(step)>1 and changed/step>.4:
                measured_gain=float(np.clip(changed/step,.5,10))
                if coarse and abs(step)>=4 and abs(changed)>=4:
                    samples=[*response_cache.get(response_key,[]),measured_gain][-5:]
                    samples=[v for v in samples if isinstance(v,(int,float)) and math.isfinite(v) and .5<=v<=10]
                    response_cache[response_key]=samples;scale_gain=float(np.median(samples))
                    if getattr(self,'folder',None):
                        with (self.folder/'background-scale-responses.jsonl').open('a',encoding='utf8') as log:
                            log.write(json.dumps({'at':time.time(),'uid':layer.get('uid'),'asset_key':key,
                                'pointer_step':float(step),'observed_width_change':float(changed),
                                'measured_gain':measured_gain,'cached_gain':scale_gain})+'\n')
                else:scale_gain=measured_gain
            if attempt>=2 and abs(changed)<.5:
                quantized=self.read_pose(key,self.selected(frame))
                # Same width limit as final check_geometry, scaled with the
                # execution view. A flat 2 px floor breaks early on the
                # zoomed-out view and skips the measured stalled retry.
                if abs(quantized['width']-layer['width'])*w<=max(2.*self.profile.get('execution_view_scale',1.),layer['width']*w*.025):break
                # A tiny radial endpoint can round back to the same size even
                # after tangential priming. One observed 4px correction can
                # distinguish this dead zone from a real size limit. It must
                # still pass normal readback and final geometry verification.
                background=self.assets[key].kind=='background'
                allowed=(coarse and self.profile.get('stalled_background_scale_retry',False)) if background else self.profile.get('stalled_scale_retry',True)
                retry_pixels=float(self.profile.get('stalled_scale_retry_pixels',4. if background else 2.5))
                # One retry per direction: an overshoot past the target leaves the
                # return step below the game's gesture threshold, which is the
                # opposite direction and therefore still needs its own retry.
                retry_direction=1 if (step if abs(step)>1e-6 else desired_inner-current_inner)>0 else -1
                retry=stalled_scale_retry_step(step,desired_inner-current_inner,allowed and attempt<9,
                                               retry_direction in stalled_scale_retry_directions,retry_pixels)
                if retry is not None:
                    stalled_scale_retry=retry;stalled_scale_retry_directions.add(retry_direction)
                    trace('scale_stalled_retry',attempt,self.selected(frame))
                    continue
                raise RuntimeError('Scale reached a limit or failed; target size not achievable')
        else:
            # The final gesture also needs a measured readback before declaring
            # failure. Never infer success from the requested pointer endpoint.
            observed=self.selected(frame);trace('scale_final',10,observed)
            last=self.read_pose(key,observed)
            if (not self.profile.get('quantized_background_scaling') or self.assets[key].kind!='background' or
                    abs(last['width']-layer['width'])*w>max(2.*self.profile.get('execution_view_scale',1.),layer['width']*w*.025)):
                raise RuntimeError('Scale corrections did not converge')
        for attempt in range(10):
            selection=self.selected(frame);error=angle_error(layer['angle'],selection['angle'])
            if len(selection.get('inferred_handles',[]))>1:
                raise RuntimeError('Rotation requires measured control handles; two-icon reconstruction permits translation recovery only')
            trace('rotation',attempt,selection)
            # One pixel of button localization can change a small object's
            # measured angle after translation. Keep headroom at staging;
            # the final 1.6-degree acceptance tolerance remains unchanged.
            rotation_margin=self.profile.get('rotation_readback_margin',False)
            if abs(error)<=(1.0 if rotation_margin else 1.5):break
            if attempt>=3 and not rotation_margin and self.profile.get('consistent_geometry_stops') and abs(error)<=1.6:break
            center=np.array(selection['center']);r=np.array(selection['handles']['rotate'])-center
            # Radial priming crosses the drag threshold without changing angle.
            factor=1+32/max(1,np.linalg.norm(r))
            # Verified on the long run: a 0 -> 15 degree gesture may do
            # nothing, but 0 -> 40 -> 5 reaches 5.22 degrees. Use two
            # separately observed gestures rather than a short final arc.
            step=float(np.clip(error if abs(error)>=25 else error+math.copysign(35,error),-180 if fast else -80,180 if fast else 80))
            path=[(center+r*t).tolist() for t in np.linspace(1,factor,5)]
            path.extend((center+rotate_vector(r*factor,step*t)).tolist() for t in np.linspace(0,1,19)[1:])
            if fast:self.predict_selection(selection,angle=selection['angle']+step,source='predicted_rotation')
            frame=self.act('path',path,1.)
            if self.profile.get('stable_rotation_readback'):frame=self.stable_rotation_frame(frame)
        else:
            observed=self.selected(frame);trace('rotation_final',10,observed)
            limit=1.6 if self.profile.get('consistent_geometry_stops') else 1.5
            if abs(angle_error(layer['angle'],observed['angle']))>limit:
                raise RuntimeError('Rotation corrections did not converge')
        position_attempts=int(self.profile.get('position_correction_attempts',5))
        if not 1<=position_attempts<=8:raise ValueError('Position correction attempts must be 1..8')
        previous_distance=None;priming_side=1
        for attempt in range(position_attempts):
            selection=self.selected(frame);actual=self.read_pose(key,selection)
            trace('position',attempt,selection)
            delta=np.array([(layer['x']-actual['x'])*w,(layer['y']-actual['y'])*h])
            distance=float(np.linalg.norm(delta))
            if distance<=2.2*self.profile.get('execution_view_scale',1.):break
            # Input coordinates are integer pixels. Anchor the pointer at its
            # actual rounded start before applying the desired relative move;
            # rounding two fractional absolute endpoints can erase a 1px move.
            start=np.rint(selection['center']);end=start+delta;command=np.rint(end)-start
            self.state['selection_hint']={**selection,
                'source':'measured_before_translation',
                'center':(np.array(selection['center'])+command).tolist(),
                'handles':{k:(np.array(v)+command).tolist() for k,v in selection['handles'].items()}}
            self.checkpoint()
            self.last_commanded_move={'selection':selection,'delta':command.tolist()}
            if (self.assets[key].kind=='background' and
                    min(selection['outer_width'],selection['outer_height'])-36<80 and
                    not selection.get('inferred_handles')):
                # Toolbar discs keep their screen size as the canvas shrinks.
                # Their hitboxes can cover the whole small paper body. Deselect
                # first, then drag the same opaque topmost background by its
                # measured centre; readback still proves its identity and pose.
                frame=self.act('tap',[1255,500])
            if distance<20:
                # A short move can stay inside the game's drag threshold. One
                # dogleg crosses it and returns to the requested endpoint. A
                # measured small-background correction can miss that endpoint
                # on one attempt; only when the measured error failed to shrink
                # retry with the opposite priming side. All original geometry
                # tolerances stay unchanged.
                if previous_distance is not None and distance>=previous_distance-.5:
                    priming_side=-priming_side
                tangent=rotate_vector(delta/distance,90)*(30*priming_side)
                frame=self.act('path',[start.tolist(),(start+tangent).tolist(),end.tolist()],.18)
            else:frame=self.act('drag',[*start,*end],.6)
            previous_distance=distance
            try:self.selected(frame)
            except RuntimeError:
                # The object now sits where its buttons are outside the editor;
                # stop correcting and judge the commanded pose below.
                break
        else:
            # Observe the last allowed move before declaring failure.
            actual=self.read_pose(key,self.selected(frame))
            limit=2.5 if self.profile.get('consistent_geometry_stops') else 2.2
            if math.hypot((layer['x']-actual['x'])*w,(layer['y']-actual['y'])*h)>limit*self.profile.get('execution_view_scale',1.):
                raise RuntimeError('Position corrections did not converge')
        try:
            selection=self.selected(frame);actual=self.read_pose(key,selection)
        except RuntimeError:
            selection,actual=self.pose_after_commanded_move(key)
        self.last_actual=actual
        return getattr(self,'latest_selection_frame',frame),actual

    def pose_after_commanded_move(self,key):
        """Pose from the last fully observed selection plus one commanded drag.

        Big covers placed at a canvas corner push their buttons outside the
        editable area, so no further handle can be read. The drag is a rigid
        translation of the selected object; the recorded pre-move measurement
        plus that exact command still has to satisfy the original geometry
        tolerance below.
        """
        move=getattr(self,'last_commanded_move',None)
        if move is None:raise RuntimeError('Selection buttons left the editor area and no commanded move is recorded')
        selection=move['selection'];delta=np.array(move['delta'],float)
        moved={**selection,'center':(np.array(selection['center'])+delta).tolist(),
               'handles':{k:(np.array(v)+delta).tolist() for k,v in selection['handles'].items()},
               'evidence':'measured corners plus the exact commanded translation; buttons outside the editor area'}
        self.state['last_pose_evidence']=moved['evidence']
        return moved,self.read_pose(key,moved)

    def check_geometry(self,expected,actual):
        _,_,w,h=self.profile['canvas']
        view=self.profile.get('execution_view_scale',1.)
        return (math.hypot((expected['x']-actual['x'])*w,(expected['y']-actual['y'])*h)<=2.5*view
                and abs(expected['width']-actual['width'])*w<=max(2.*view,expected['width']*w*.025)
                and abs(angle_error(expected['angle'],actual['angle']))<=1.6)

    def expected_prefix(self,count):
        """Incremental immutable reference; retain only three recent canvases.

        Avoid re-decoding/resizing every previous sprite three times per layer.
        Rebuild after an explicit plan replacement, as used by review probes.
        """
        _,_,w,h=self.profile['canvas']
        signature=tuple((p['asset_key'],p['x'],p['y'],p['width'],p['angle']) for p in self.plan['layers'])
        if getattr(self,'reference_signature',None)!=signature:
            self.reference_signature=signature;self.reference_renderer=Renderer(self.assets,w,h)
            self.reference_prefixes={0:self.reference_renderer.blank()}
        cache=self.reference_prefixes
        if count not in cache:
            previous=max((i for i in cache if i<count),default=0)
            image=cache[previous].copy() if previous in cache else self.reference_renderer.blank()
            for p in self.plan['layers'][previous:count]:self.reference_renderer.paint(image,p)
            cache[count]=image
        result=cache[count]
        latest=max(cache)
        for old in list(cache):
            if old not in (0,latest,latest-1,latest-2):del cache[old]
        return result

    def button_first_comparison(self,index,frame,selection,expected,observed,valid):
        """Forgive fine texture only after independently proving this placement.

        Inventory identity, calibration fingerprints, current intent, observed
        buttons, original geometry tolerances and live count remain mandatory.
        This is not a replacement for final image/thumbnail verification.
        """
        if self.profile.get('content_verification')!='buttons_first':return None
        layer=self.plan['layers'][index];key=layer['asset_key'];state=getattr(self,'state',None) or {}
        pending=state.get('inflight') or {}
        if (pending.get('phase')!='transform' or pending.get('uid')!=layer['uid'] or
                pending.get('index')!=index):return None
        calibration=self.calibrations.get(key,{})
        fingerprint=self.plan.get('assets',{}).get(key,{}).get('sha256')
        if not fingerprint or calibration.get('source_sha256')!=fingerprint:return None
        source='live observed buttons'
        if selection is None:
            # Clean capture follows a measured selection without any intervening
            # transform. A generic old hint is never evidence of current buttons.
            capture=state.get('capture_pending') or {}
            if (capture.get('uid')!=layer['uid'] or capture.get('index')!=index or
                    capture.get('phase') not in ('deselect','reselect') or capture.get('relocation')):return None
            selection=capture.get('selection_before_clear')
            source='measured buttons immediately before this clean capture'
        if not selection:return None
        names={'duplicate','delete','scale','rotate'};inferred=set(selection.get('inferred_handles',[]))
        if selection.get('inferred_handle'):inferred.add(selection['inferred_handle'])
        if set(selection.get('handles',{}))!=names or len(inferred)>1 or not inferred<=names:return None
        actual_names=names-inferred;scores=selection.get('scores',{})
        strong=sum(scores.get(name,0)>=self.profile.get('handles',{}).get(name,{}).get('threshold',.86)
                   for name in actual_names)
        glyph_scores=selection.get('glyph_shape_scores',{})
        glyph_verified=(selection.get('glyph_shape_verified') and set(glyph_scores)==names and
                        all(math.isfinite(v) and v>=.90 for v in glyph_scores.values()) and
                        np.mean(list(glyph_scores.values()))>=.925)
        joint=(self.profile.get('joint_handle_fallback') and selection.get('joint_confidence_fallback') and
               not inferred and all(scores.get(name,0)>=.82 for name in names) and
               (sum(scores.get(name,0)>=.90 for name in names)>=2 or glyph_verified) and
               np.mean([scores.get(name,0) for name in names])>=.88)
        glyph_complete=(self.profile.get('glyph_handle_tracking') and selection.get('glyph_only_complete') and
            not inferred and glyph_verified and np.mean(list(glyph_scores.values()))>=.94 and
            set(selection.get('glyph_blue_fraction',{}))==names and
            min(selection['glyph_blue_fraction'].values())>=.30)
        if not glyph_complete and ((strong<3 and not joint) or any(scores.get(name,0)<.80 for name in actual_names)):return None
        tl,tr,bl,br=[np.asarray(selection['handles'][name],float) for name in ('duplicate','delete','scale','rotate')]
        horizontal=(tr-tl+br-bl)/2;vertical=(bl-tl+br-tr)/2
        ow=float(np.linalg.norm(horizontal));oh=float(np.linalg.norm(vertical))
        if (not np.isfinite([*tl,*tr,*bl,*br,ow,oh]).all() or min(ow,oh)<40 or
                np.linalg.norm(tl+br-tr-bl)>5 or abs(float(horizontal@vertical))/(ow*oh)>.05 or
                np.linalg.norm((tl+tr+bl+br)/4-selection['center'])>1 or
                abs(ow-selection['outer_width'])>2 or abs(oh-selection['outer_height'])>2):return None
        actual=self.read_pose(key,selection)
        if not self.check_geometry(layer,actual):return None

        # Remove UI pixels BEFORE smoothing, so button blue/shadows do not bleed
        # into the compared artwork. Small ruled lines and antialias phase cease
        # to dominate, while missing/extra solid shapes still fail overlap tests.
        mask=valid>0
        if int(mask.sum())<max(64,mask.size//2):return None
        coarse_check=lambda reference:coarse_ink_metrics(reference,observed,valid)
        passes=coarse_passes
        metrics=coarse_check(expected);planned_metrics=metrics;measured_prefix=False
        if not passes(metrics):
            if not self.profile.get('measured_prefix_verification'):return None
            completed=state.get('completed',[])
            if len(completed)!=index:return None
            measured=[]
            for wanted,done in zip(self.plan['layers'][:index],completed):
                known=done.get('actual')
                if (done.get('uid')!=wanted['uid'] or done.get('asset_key')!=wanted['asset_key'] or
                        not isinstance(known,dict) or not self.check_geometry(wanted,known)):
                    return None
                art=self.plan.get('assets',{}).get(wanted['asset_key'],{}).get('sha256')
                if not art or self.calibrations.get(wanted['asset_key'],{}).get('source_sha256')!=art:return None
                measured.append({**wanted,**{k:known[k] for k in ('x','y','width','angle')}})
            measured.append({**layer,**{k:actual[k] for k in ('x','y','width','angle')}})
            # Account for independently measured, already accepted placement
            # errors within the ORIGINAL geometry tolerance. A 1px paper shift
            # can expose much of a tiny black strip; never lower image limits.
            metrics=coarse_check(self.reference_renderer.render(measured))
            if not passes(metrics):return None
            measured_prefix=True
        coarse_mae=metrics['mae'];precision=metrics['precision'];recall=metrics['recall']
        count,current=self.count()
        if count!=index+1:raise RuntimeError('Button-first verification layer count differs; no addition repeated')
        if source=='live observed buttons':
            try:
                current_selection=self.selected(current)
            except RuntimeError:
                # Buttons can sit outside the editor after the final move; the
                # measured pose and the live layer count still stand.
                current_selection=None
            # Count-panel toggling must not silently change the chosen object.
            if current_selection is not None and not self.check_geometry(layer,self.read_pose(key,current_selection)):
                raise RuntimeError('Button-first verification geometry changed after count')
        return {'uid':layer['uid'],'source_sha256':fingerprint,'live_layer_count':count,
                'actual':actual,'observed_buttons':sorted(actual_names),'inferred_buttons':sorted(inferred),
                'selection_evidence':source,'coarse_rgb_mae':coarse_mae,
                'coarse_ink_precision_5px':precision,'coarse_ink_recall_5px':recall,
                'expected_coarse_ink_pixels':metrics['expected_pixels'],'observed_coarse_ink_pixels':metrics['observed_pixels'],
                'measured_prefix_verified':measured_prefix,'planned_prefix_coarse_metrics':planned_metrics,
                'prefix_geometry_tolerances_unchanged':True}

    def measured_prefix_comparison(self,index,observed,valid,actual=None):
        """Compare the canvas with the union of the already measured placements.

        Every accepted layer records the pose the game actually produced. The
        ideal render drifts from those poses by up to the accepted geometry
        tolerance, so a whole-card comparison against the ideal can fail on a
        correct card. This path rebuilds the reference from the measured poses
        and still requires every layer to be the planned material at a pose
        that satisfied the original tolerance; it never forgives a missing,
        extra or moved layer.
        """
        ideal=self.expected_prefix(index+1)  # also establishes the shared renderer
        state=getattr(self,'state',None) or {}
        completed=state.get('completed',[])
        if len(completed) not in (index,index+1):return None
        measured=[]
        for wanted,done in zip(self.plan['layers'][:len(completed)],completed):
            known=done.get('actual')
            if (done.get('uid')!=wanted['uid'] or done.get('asset_key')!=wanted['asset_key'] or
                    not isinstance(known,dict) or not self.check_geometry(wanted,known)):return None
            art=self.plan.get('assets',{}).get(wanted['asset_key'],{}).get('sha256')
            if not art or self.calibrations.get(wanted['asset_key'],{}).get('source_sha256')!=art:return None
            measured.append({**wanted,**{k:known[k] for k in ('x','y','width','angle')}})
        if len(completed)==index:
            # Per-layer check: the live layer is measured but not yet recorded.
            if not isinstance(actual,dict):return None
            wanted=self.plan['layers'][index]
            if not self.check_geometry(wanted,actual):return None
            art=self.plan.get('assets',{}).get(wanted['asset_key'],{}).get('sha256')
            if not art or self.calibrations.get(wanted['asset_key'],{}).get('source_sha256')!=art:return None
            measured.append({**wanted,**{k:actual[k] for k in ('x','y','width','angle')}})
        metrics=coarse_ink_metrics(self.reference_renderer.render(measured),observed,valid)
        if metrics is None or not coarse_passes(metrics):return None
        metrics=dict(metrics)
        metrics.update({'measured_layers':len(measured),'ideal_prefix_pixels':int((np.linalg.norm(ideal-1,axis=2)>.25).sum()),
                        'prefix_geometry_tolerances_unchanged':True,
                        'basis':"reference rebuilt from each accepted layer's measured pose"})
        return metrics

    def compare_prefix(self,index,frame,attempt=0):
        x,y,w,h=self.profile['canvas'];expected=self.expected_prefix(index+1)
        settings=getattr(getattr(self,'device',None),'settings',{})
        fast=isinstance(settings,dict) and settings.get('editor_transport',{}).get('mode')=='fast'
        temporal=np.zeros((h,w),np.uint8)
        if fast:
            first=frame[y:y+h,x:x+w].astype(np.int16)
            time.sleep(.06);frame=self.device.screenshot()
            delta=np.max(np.abs(frame[y:y+h,x:x+w].astype(np.int16)-first),axis=2)
            temporal=cv2.dilate((delta>2).astype(np.uint8),np.ones((9,9),np.uint8))
            if float(temporal.mean())>.05:
                # Large motion is not treated as a decorative effect.
                time.sleep(.5);frame=self.device.screenshot();temporal[:]=0
        observed=frame[y:y+h,x:x+w,::-1].astype(np.float32)/255
        state=getattr(self,'state',None)
        selection=self.vision.selection(frame,state.get('selection_hint') if state else None)
        valid=artwork_mask(self.profile,selection)
        valid[temporal>0]=0
        oldmask=np.linalg.norm(expected-1,axis=2)>.25;newmask=np.linalg.norm(observed-1,axis=2)>.25
        radius=max(1,round(3*self.profile.get('execution_view_scale',1.)))
        dilation=np.ones((radius*2+1,)*2,np.uint8)
        expd=cv2.dilate(oldmask.astype(np.uint8),dilation)>0;obsd=cv2.dilate(newmask.astype(np.uint8),dilation)>0
        mask=valid>0;oldmask&=mask;newmask&=mask
        precision=float((newmask&expd).sum()/max(1,newmask.sum()))
        recall=float((oldmask&obsd).sum()/max(1,oldmask.sum()))
        error=float(np.mean(np.abs(observed[mask]-expected[mask])))
        self.comparison_frame=frame
        self.comparison_valid_mask=valid
        addition={}
        if fast and settings.get('editor_transport',{}).get('layer_count_interval',1)>1:
            renderer=self.reference_renderer
            addition['new_layer_present']=addition_evidence(expected,observed,self.expected_prefix(index),mask)
            if index:
                alternative=self.expected_prefix(index-1).copy();renderer.paint(alternative,self.plan['layers'][index])
                addition['previous_layer_retained']=addition_evidence(expected,observed,alternative,mask)
        report={'rgb_mae':error,'ink_precision_3px':precision,'ink_recall_3px':recall,
                'read_only_retry':attempt,
                'temporally_varying_pixels_excluded':int(temporal.sum()),'maximum_temporal_mask_fraction':.05 if fast else 0,
                'addition_visual_proof':addition,
                'note':'Raster comparison with a 3-pixel edge tolerance; not exact game rendering equivalence.'}
        if error>.045 or min(precision,recall)<.65:
            button_proof=self.button_first_comparison(index,frame,selection,expected,observed,valid)
            if button_proof is not None:
                report['verification_method']='verified buttons and count; coarse artwork comparison'
                report['button_first_proof']=button_proof
                report['fine_texture_ink_metrics_advisory']=True
                return report
            if self.profile.get('measured_prefix_verification'):
                # Whole-card gate before saving: every layer is already accepted
                # and measured. Rebuild the reference from those measured poses;
                # a missing, extra, moved or wrong-material layer still fails.
                measured=self.measured_prefix_comparison(index,observed,valid,getattr(self,'last_actual',None))
                if measured is not None:
                    report['verification_method']='measured placement prefix; original geometry tolerances unchanged'
                    report['measured_prefix_proof']=measured
                    report['fine_texture_ink_metrics_advisory']=True
                    return report
            paper_keys=(self.profile.get('low_contrast_paper_asset_keys',[])
                        if self.profile.get('content_verification')!='buttons_first' else [])
            paper_only=bool(paper_keys) and all(p['asset_key'] in paper_keys for p in self.plan['layers'][:index+1])
            # A ruled white sheet on white has almost no semantic ink. Tiny
            # line-sampling differences make precision/recall unstable. Accept
            # ONLY this calibrated material prefix, with a much tighter RGB
            # bound plus independent live count AND original geometry checks.
            if (paper_only and error<=.0025 and
                    not np.any(np.linalg.norm(expected-1,axis=2)>.75)):
                count,current=self.count();layer=self.plan['layers'][index]
                if count!=index+1:raise RuntimeError('Low-contrast paper layer count differs; no addition repeated')
                actual=self.read_pose(layer['asset_key'],self.selected(current))
                if not self.check_geometry(layer,actual):raise RuntimeError('Low-contrast paper geometry differs')
                report['verification_method']='known low-contrast paper: tight RGB + live OCR count + measured geometry'
                report['low_contrast_paper_proof']={'live_layer_count':count,'actual':actual,'maximum_rgb_mae':.0025,
                    'ink_metrics_not_reliable_for_ruled_texture':True}
                return report
            if fast and attempt<3:
                # Sparse art is particularly sensitive to one lingering sparkle.
                # Recheck the same layer with unchanged thresholds, no input.
                time.sleep(.18*(attempt+1))
                return self.compare_prefix(index,self.device.screenshot(),attempt+1)
            raise RuntimeError(f'Actual artwork differs from planned prefix: {report}')
        return report

    def load_checkpoint(self,state=None,*,complete=False):
        if state is None:state=json.loads((self.folder/'state.json').read_text('utf8'))
        validate_checkpoint(self.plan,state,digest(self.folder/'plan.json'),complete=complete)
        for key,name in [('profile_sha256','profile.json'),('calibration_sha256','calibration.json'),
                         ('execution_view_sha256','execution_view.json')]:
            if key in state and state[key]!=digest(self.folder/name):
                raise RuntimeError('Checkpoint fingerprint differs: '+name)
        path=self.folder/'calibration.json'
        if path.exists():
            measured=json.loads(path.read_text('utf8'))
            for key,c in measured.items():
                if (c['source_sha256']!=self.plan['assets'][key]['sha256'] or
                        (key in self.calibrations and c!=self.calibrations[key])):
                    raise RuntimeError('Calibration artwork fingerprint differs')
            self.calibrations.update(measured)
        self.state=state
        return state

    def completed_reference(self):
        """Only the last committed rolling slot can certify a completed prefix."""
        state=self.state;done=state['completed'];_,_,w,h=self.profile['canvas']
        def image(name,field,mode):
            path=(self.folder/name).resolve()
            if path.parent!=self.folder.resolve() or path.name.lower()=='stopped.png':
                raise RuntimeError('Invalid checkpoint image path')
            raw=path.read_bytes()
            if field in state and hashlib.sha256(raw).hexdigest()!=state[field]:
                raise RuntimeError('Checkpoint screenshot or mask changed')
            result=cv2.imdecode(np.frombuffer(raw,np.uint8),mode) if raw else None
            if result is None:raise RuntimeError('Unreadable checkpoint image')
            return result
        name=state['last_screenshot']
        if 'last_screenshot_sha256' in state and done[-1].get('screenshot')!=name:
            raise RuntimeError('Last accepted screenshot differs from completed layer')
        previous=image(name,'last_screenshot_sha256',cv2.IMREAD_COLOR)
        x,y,w,h=self.profile['canvas']
        if previous.shape[:2]==(720,1280):previous=previous[y:y+h,x:x+w]
        elif not self.profile.get('crop_only_evidence'):raise RuntimeError('Invalid full checkpoint screenshot')
        mask=state.get('last_verification_mask')
        legacy=f'{len(done)-1:04d}_verification_mask.png'
        if not mask and (self.folder/legacy).is_file():mask=legacy
        if mask:valid=image(mask,'last_verification_mask_sha256',cv2.IMREAD_GRAYSCALE)>0
        elif 'last_verification_mask_sha256' in state:raise RuntimeError('Missing committed verification mask')
        else:valid=np.ones((h,w),bool)
        if previous.shape[:2]!=(h,w) or valid.shape!=(h,w) or valid.sum()<max(64,valid.size//2):
            raise RuntimeError('Invalid checkpoint canvas or mask')
        return previous,valid

    def verify_completed_canvas(self,frame,reference=None):
        previous,valid=reference if reference is not None else self.completed_reference()
        x,y,w,h=self.profile['canvas']
        difference=np.abs(frame[y:y+h,x:x+w].astype(float)-previous)
        if float(np.mean(difference[valid]))>1.5 or float(np.mean(difference.max(axis=2)[valid]>15))>.001:
            raise RuntimeError('Current artwork differs from saved checkpoint; not resuming')

    def recovery_actions(self,pending):
        """Find this UID's single material tap and last motion, excluding OCR taps."""
        index=len(self.state['completed']);path=self.folder/'actions.jsonl'
        tap=motion=None
        if path.exists():
            with path.open(encoding='utf8') as log:
                for line in log:
                    event=json.loads(line);op=event.get('layer')
                    if not op or op['index']<index:continue
                    if event['kind']=='tap' and event['points']==[1160,40]:continue
                    if (op['index']!=index or not pending or op['uid']!=pending['uid']
                            or op.get('asset_key',pending['asset_key'])!=pending['asset_key']):
                        if not pending and op['phase']=='prepare' and op['index']==index:continue
                        raise RuntimeError('Action history differs from the pending layer')
                    if op['phase'] in ('add_intent','duplicate_intent'):
                        if tap or event['kind']!='tap':raise RuntimeError('Ambiguous addition history')
                        tap=event
                    elif op['phase']=='transform':
                        if not tap:raise RuntimeError('Transform lacks an addition intent')
                        if event['kind'] in ('drag','path'):motion=event
                        elif event['kind']!='tap' or event['points']!=[1255,500]:
                            raise RuntimeError('Unknown action after addition')
                    elif tap:raise RuntimeError('Unexpected action after addition')
        if pending:
            if (not tap or pending['phase'] not in ('transform',tap['layer']['phase'])
                    or (pending['phase']!='transform' and motion)
                    or ('action_number' in pending and pending['action_number']!=tap.get('number'))
                    or ('point' in pending and pending['point']!=tap['points'])):
                raise RuntimeError('No matching durable addition intent; no tap repeated')
            if pending['asset_key'] not in self.calibrations:
                raise RuntimeError('Unfinished asset calibration cannot be recovered automatically')
        return tap,motion

    def verify_motion(self,pending,tap,motion,selection,prior_hint):
        """Constrain the measured selection to the recorded add/copy or gesture."""
        key=pending['asset_key'];i=pending['index'];pose=self.read_pose(key,selection)
        if (not all(math.isfinite(pose[k]) for k in ('x','y','width','angle')) or
                not 0<pose['width']<=3 or not 0<=pose['x']<=1 or not 0<=pose['y']<=1):
            raise RuntimeError('Invalid measured selection geometry')
        if tap['layer']['phase']=='duplicate_intent':
            source=tap['layer'].get('copy_source') or pending.get('copy_source')
            if source is None and (prior_hint or {}).get('source')=='measured_before_duplicate':source=prior_hint
            if (not i or self.state['completed'][-1]['asset_key']!=key or not source
                    or not self.check_geometry(self.plan['layers'][i-1],self.read_pose(key,source))
                    or np.linalg.norm(np.array(tap['points'])-duplicate_hit_point(source))>1):
                raise RuntimeError('Copy intent does not identify the accepted preceding layer')
            if motion is None:
                delta=np.array(selection['center'])-source['center']
                if (not 2<np.linalg.norm(delta)<=28 or max(abs(delta))>22 or
                        not self.check_geometry({**self.read_pose(key,source),'x':pose['x'],'y':pose['y']},pose)):
                    raise RuntimeError('Unconfirmed copy displacement or geometry')
        elif motion is None:
            default=self.calibrations[key].get('default_selection')
            if not default:raise RuntimeError('Missing measured default for pending material')
            x,y,w,h=self.profile['canvas'];scale=self.profile.get('execution_view_scale',1.)
            expected={**default,'center':[x+w/2,y+h/2],'outer_width':36+(default['outer_width']-36)*scale}
            if not self.check_geometry(self.read_pose(key,expected),pose):
                raise RuntimeError('Selected layer differs from the calibrated new material')
        if motion:
            origin=motion.get('selection_before')
            if origin:
                start,end=(np.array(motion['points'],float).reshape(-1,2)[[0,-1]])
                old=self.read_pose(key,origin)
                if self.check_geometry(old,pose):return pose
                if np.linalg.norm(start-origin['center'])<=2:
                    translated={**origin,'center':(np.array(origin['center'])+end-start).tolist()}
                    matches=self.check_geometry(self.read_pose(key,translated),pose)
                elif np.linalg.norm(start-origin['handles']['scale'])<=2:
                    matches=(np.linalg.norm(np.array(origin['center'])-selection['center'])<=2.5 and
                             abs(angle_error(origin['angle'],selection['angle']))<=1.6)
                elif np.linalg.norm(start-origin['handles']['rotate'])<=2:
                    matches=self.check_geometry({**old,'angle':pose['angle']},pose)
                else:matches=False
            else:
                # Legacy actions have no pre-gesture measurement. Require a
                # matching persisted pose in addition to the live raster.
                matches=prior_hint and self.check_geometry(self.read_pose(key,prior_hint),pose)
            if not matches:raise RuntimeError('Live transform does not match the recorded gesture')
        return pose

    def recover_live_layer(self,pending,actions,count,frame):
        """Verify a single existing extra layer before allowing any transform."""
        tap,motion=actions;key=pending['asset_key'];index=pending['index']
        hint=self.state.get('selection_hint')
        if motion and motion.get('selection_hint'):self.state['selection_hint']=motion['selection_hint']
        selection=self.selected(frame)
        if (selection.get('inferred_handle') or selection.get('inferred_handles') or
                set(selection.get('handles',{}))!={'duplicate','delete','scale','rotate'}):
            raise RuntimeError('Automatic recovery needs four observed selection handles')
        frame=self.latest_selection_frame
        pose=self.verify_motion(pending,tap,motion,selection,hint)
        x,y,w,h=self.profile['canvas'];renderer=Renderer(self.assets,w,h)
        base=renderer.blank()
        for layer,row in zip(self.plan['layers'],self.state['completed']):
            if layer['asset_key'] not in self.calibrations or not self.check_geometry(layer,row['actual']):
                raise RuntimeError('Completed geometry or calibration differs from the plan')
            renderer.paint(base,{**layer,**{k:row['actual'][k] for k in ('x','y','width','angle')}})
        valid=artwork_mask(self.profile,selection)>0
        observed=frame[y:y+h,x:x+w,::-1].astype(np.float32)/255
        layer={**self.plan['layers'][index],**pose}
        if index:
            previous,known=self.completed_reference()
            # Only the new material footprint may differ from the previous
            # committed image. Fill the old UI holes from measured placements.
            footprint=np.zeros((h,w),np.uint8);raster=renderer.raster(layer)
            if raster:
                (a,b,c,d),sprite=raster;footprint[b:d,a:c]=sprite[:,:,3]>0
            exposed=valid & known & (cv2.dilate(footprint,np.ones((7,7),np.uint8))==0)
            if exposed.sum()<max(64,valid.size*.02):
                raise RuntimeError('Too little of the completed prefix remains visible')
            self.verify_completed_canvas(frame,(previous,exposed))
            base[known]=previous[:,:,::-1][known].astype(np.float32)/255
        expected=renderer.paint(base,layer,inplace=False)
        metrics=coarse_ink_metrics(expected,observed,valid)
        addition=addition_evidence(expected,observed,base,valid)
        # A copied sticker can be moved exactly over its source on its way
        # to the destination. There are then zero *new* pixels. Require the
        # earlier visible proof for this exact copy plus the recorded move,
        # positive counter and four measured handles. Never infer a new add.
        prior=self.state.get('live_recovery') or {}
        if (not addition['verified'] and addition['pixels']==0 and index and count==index+1
                and pending['phase']=='transform' and tap['layer']['phase']=='duplicate_intent'
                and motion and motion['kind']=='drag' and motion.get('selection_before')
                and prior.get('uid')==pending['uid'] and prior.get('index')==index
                and prior.get('asset_key')==key and prior.get('count')==count
                and prior.get('source_sha256')==self.plan['assets'][key]['sha256']
                and prior.get('action_number')==tap['number'] and prior.get('addition',{}).get('verified')
                and self.check_geometry(prior['actual'],self.read_pose(key,motion['selection_before']))
                and self.check_geometry(self.state['completed'][-1]['actual'],pose)):
            addition.update(verified=True,reason='verified copy moved onto its source',prior_pixels=prior['addition']['pixels'])
        if not coarse_passes(metrics) or not addition['verified']:
            raise RuntimeError('Pending material is not independently visible over the completed prefix')
        self.state['live_recovery']={'uid':pending['uid'],'index':index,'prior_phase':pending['phase'],
            'asset_key':key,'source_sha256':self.plan['assets'][key]['sha256'],'count':count,
            'action_number':tap.get('number'),'actual':pose,'artwork':metrics,'addition':addition,'at':time.time()}
        return frame

    def reviewed_transform(self,pending):
        """Only an explicit review of the next, already-added layer can authorize a transform."""
        index=len(self.state['completed'])
        if (type(pending.get('index')) is not int or pending['index']!=index or index>=len(self.plan['layers']) or
                pending.get('uid')!=self.plan['layers'][index]['uid']):
            raise RuntimeError('Pending transform differs from the next planned layer')
        key=self.plan['layers'][index]['asset_key']
        if key not in self.calibrations:raise RuntimeError('Unfinished asset calibration cannot be recovered automatically')
        review=self.state.get('transform_review')
        if not isinstance(review,dict) or review.get('uid')!=pending['uid']:
            raise RuntimeError('A matching transform_review is required; stopped.png is diagnostic only')
        count=review.get('count',review.get('live_layer_count'))
        if type(count) is not int or count!=index+1 or review.get('live_layer_count',count)!=count:
            raise RuntimeError('Transform review layer count differs')
        pose=review.get('actual')
        if pose is None and review.get('actual_selection'):
            pose=self.read_pose(key,review['actual_selection'])
        if (not isinstance(pose,dict) or any(type(pose.get(k)) not in (int,float) or not math.isfinite(pose[k])
                for k in ('x','y','width','angle')) or pose['width']<=0):
            raise RuntimeError('Missing or invalid measured transform review pose')

        # Both legacy review writers recorded the filenames without hashes.
        # Pin the bytes on first use, before reading the live scene.
        hashes={}
        def read_image(field,mode):
            name=review.get(field)
            if not isinstance(name,str) or not name:raise RuntimeError('Missing transform review '+field)
            path=(self.folder/name).resolve()
            if path.parent!=self.folder.resolve() or path.name.lower()=='stopped.png' or not path.is_file():
                raise RuntimeError('Invalid transform review '+field)
            raw=path.read_bytes()
            label=field+'_sha256';hashes[label]=hashlib.sha256(raw).hexdigest()
            if label in review and hashes[label]!=review[label]:raise RuntimeError('Transform review '+field+' changed')
            image=cv2.imdecode(np.frombuffer(raw,np.uint8),mode) if raw else None
            if image is None:raise RuntimeError('Unreadable transform review '+field)
            return image
        previous=read_image('screenshot',cv2.IMREAD_COLOR)
        valid=read_image('mask',cv2.IMREAD_GRAYSCALE)>0
        x,y,w,h=self.profile['canvas']
        if previous.shape[:2]==(720,1280):previous=previous[y:y+h,x:x+w]
        elif not self.profile.get('crop_only_evidence'):raise RuntimeError('Expected a full editor review screenshot')
        if previous.shape[:2]!=(h,w) or valid.shape!=(h,w) or valid.sum()<max(64,valid.size//2):
            raise RuntimeError('Invalid transform review canvas or mask')
        review.update(hashes)
        return previous,valid,pose

    def run(self,resume=False,recover_current=False,*,auto_recover=False):
        statefile=self.folder/'state.json'
        settings=getattr(getattr(self,'device',None),'settings',{})
        fast_mode=isinstance(settings,dict) and settings.get('editor_transport',{}).get('mode')=='fast'
        evidence_mode=settings.get('editor_transport',{}).get('evidence_mode','checkpoint') if isinstance(settings,dict) else 'checkpoint'
        if evidence_mode not in ('checkpoint','full'):raise ValueError('Unknown local evidence retention mode')
        compact_evidence=evidence_mode=='checkpoint'
        interval=settings.get('editor_transport',{}).get('layer_count_interval',1) if fast_mode else 1
        if type(interval) is not int or not 1<=interval<=10:raise ValueError('Layer counter interval must be 1..10')
        pending=None;live_review=False
        if resume:
            self.state=json.loads(statefile.read_text(encoding='utf-8'))
            pending=self.state.get('inflight')
            # A prepare-only stop has not issued an add/duplicate intent.
            # Its count must still equal the last completed checkpoint below.
            if pending and pending.get('phase')=='prepare':pending=None
            if pending and not auto_recover and (not recover_current or pending.get('phase')!='transform'):
                raise RuntimeError('Interrupted layer is uncertain; automatic re-add is blocked. A stopped transform needs an explicit transform_review before resume --recover-current.')
            self.load_checkpoint(self.state)
            if auto_recover and self.state.get('capture_pending'):
                raise RuntimeError('A paused recorder requires its original review procedure')
            if pending and (not auto_recover or 'transform_review' in self.state):
                if pending['phase']!='transform':raise RuntimeError('Transform review cannot approve an uncertain add')
                previous_canvas,valid,reviewed_pose=self.reviewed_transform(pending)
            elif auto_recover:
                live_review=bool(pending)
                if pending:pending={**pending,'asset_key':self.plan['layers'][pending['index']]['asset_key']}
                actions=self.recovery_actions(pending)
        else:
            if statefile.exists():raise RuntimeError('Job already has execution state; use resume')
            self.vision.check_new_card_templates(self.device,self.plan,self.assets)
            self.state={'schema':'ournotes.execution-state/1','plan_sha256':digest(self.folder/'plan.json'),
                        'account_label':self.plan['account_label'],'completed':[],'inflight':None,'status':'starting'}
            if (self.folder/'profile.json').is_file():self.state['profile_sha256']=digest(self.folder/'profile.json')
            self.checkpoint()
        if self.state.get('error'):
            self.state.setdefault('prior_errors',[]).append(self.state.pop('error'))
        # selected() refreshes the live hint. Do not persist a rejected hint or
        # replace the original stop image when a resume check fails.
        resume_checkpoint=deepcopy(self.state) if resume else None
        try:
            self.check_stop()
            self.state['status']='running';self.checkpoint()
            self.state['evidence_mode']=evidence_mode
            if drawer_open(self.device.screenshot()):
                if pending:raise RuntimeError('Unconfirmed addition with drawer open; no tap repeated')
                self.act('tap',[1245,373])
            initial_count=None
            if not resume or (not self.state['completed'] and not pending and not (self.folder/'execution_view.json').exists()):
                from .view import prepare_view
                if auto_recover:
                    initial_count=self.count()
                    if initial_count[0]!=0 or not self.vision.is_blank(initial_count[1]):
                        raise RuntimeError('Interrupted New is not a blank zero-layer draft')
                prepare_view(self,self.device.screenshot())
            if (self.folder/'execution_view.json').is_file():
                self.state['execution_view_sha256']=digest(self.folder/'execution_view.json')
                initial_count=None
            count,frame=initial_count or self.count()
            if count!=len(self.state['completed'])+bool(pending):raise RuntimeError('Live layer count does not match checkpoint; no additions sent')
            if count==0 and not self.vision.is_blank(frame):raise RuntimeError('Starting card is not the verified blank white draft')
            if resume and count:
                if not pending:self.verify_completed_canvas(frame)
                elif live_review:frame=self.recover_live_layer(pending,actions,count,frame)
                else:
                    self.verify_completed_canvas(frame,(previous_canvas,valid))
                    key=self.plan['layers'][count-1]['asset_key']
                    if not self.check_geometry(reviewed_pose,self.read_pose(key,self.selected(frame))):
                        raise RuntimeError('Current selection differs from the reviewed transform pose')
            resume_checkpoint=None
            for index,layer in enumerate(self.plan['layers']):
                if index<len(self.state['completed']):continue
                self.check_stop();key=layer['asset_key']
                self.state['inflight']=({**pending,'phase':'transform'} if pending else
                    {'uid':layer['uid'],'asset_key':key,'index':index,'phase':'prepare'})
                self.checkpoint()
                save(self.folder/('checkpoint_inflight.png' if compact_evidence else f'{index:04d}_before.png'),frame)
                previous_key=self.state['completed'][-1]['asset_key'] if self.state['completed'] else None
                selection=self.vision.selection(frame,self.state.get('selection_hint'))
                if not pending and previous_key==key and selection is not None:
                    # compare_prefix may have read the counter after capturing
                    # its canvas. Re-measure the live controls, not that older
                    # frame, before choosing the next copy button.
                    selection=self.selected(self.device.screenshot());frame=self.latest_selection_frame
                    if not self.check_geometry(self.plan['layers'][index-1],self.read_pose(key,selection)):
                        raise RuntimeError('Selected copy source differs from the preceding layer')
                underlay=None
                recovering=bool(pending and pending['uid']==layer['uid'])
                if recovering:
                    pending=None
                elif previous_key==key and duplicate_is_safe(selection,self.profile.get('safe_duplicate_all_handles',False) or self.assets[key].kind=='background'):
                    self.state['selection_hint']={**selection,'source':'measured_before_duplicate'}
                    frame=self.add_once('duplicate_intent',duplicate_hit_point(selection))
                else:
                    if selection is not None:frame=self.act('tap',[1065,500])
                    underlay=frame.copy()
                    frame=self.add_from_inventory(key,frame)
                count_verified=(index==0 or recovering or (index+1)%interval==0 or index==len(self.plan['layers'])-1)
                if count_verified and not recovering:
                    count,frame=self.count()
                    if count!=index+1:raise RuntimeError('Layer count did not increase by exactly one; addition not repeated')
                else:count=index+1
                self.state['inflight']['phase']='transform';self.checkpoint()
                if key not in self.calibrations:self.calibrate(key,frame,underlay)
                self.last_commanded_move=None
                self.check_stop()
                for correction in range(3):
                    frame,actual=self.transform(layer,frame)
                    with (self.folder/'geometry.jsonl').open('a',encoding='utf-8') as log:
                        log.write(json.dumps({'uid':layer['uid'],'at':time.time(),'correction':correction,'expected':layer,'actual':actual})+'\n')
                    if self.check_geometry(layer,actual):break
                else:raise RuntimeError('Final layer geometry verification failed; see geometry.jsonl')
                comparison=self.compare_prefix(index,frame)
                if not count_verified and not all(p['verified'] for p in comparison['addition_visual_proof'].values()):
                    actual_count,_=self.count()
                    if actual_count!=index+1:raise RuntimeError('Ambiguous visual add and actual layer count differs; stopped')
                    count_verified=True
                frame=getattr(self,'comparison_frame',frame)
                # Two slots preserve the preceding committed checkpoint if a
                # process exits after the next image write but before JSON.
                screenshot=f'checkpoint_verified_{index%2}.png' if compact_evidence else f'{index:04d}_verified.png'
                save(self.folder/screenshot,frame)
                if hasattr(self,'comparison_valid_mask'):
                    maskname=f'checkpoint_mask_{index%2}.png' if compact_evidence else f'{index:04d}_verification_mask.png'
                    save(self.folder/maskname,self.comparison_valid_mask*255)
                    self.state['last_verification_mask']=maskname
                    self.state['last_verification_mask_sha256']=digest(self.folder/maskname)
                self.state['completed'].append({'uid':layer['uid'],'asset_key':key,'actual':actual,'layer_count':count,
                    'layer_count_verified_by_ocr':count_verified,'layer_count_source':'OCR' if count_verified else 'UI add plus local image hypotheses; bounded counter checkpoint',
                    'screenshot':screenshot,'screenshot_is_rolling_checkpoint':compact_evidence,'comparison':comparison})
                self.state['inflight']=None;self.state['last_screenshot']=screenshot
                self.state['last_screenshot_sha256']=digest(self.folder/screenshot)
                recovery=self.state.pop('live_recovery',None)
                if recovery:self.state['completed'][-1]['recovery']=recovery
                reviewed=self.state.pop('transform_review',None)
                if reviewed:self.state.setdefault('completed_transform_reviews',[]).append(reviewed)
                self.checkpoint()
                print(f'{index+1}/{len(self.plan["layers"])} placed and verified: {layer["uid"]}',flush=True)
            self.state['status']='completed_unsaved';self.checkpoint()
            clean=self.act('tap',[1065,500]);save(self.folder/'final.png',clean)
            x,y,w,h=self.profile['canvas'];save(self.folder/'actual_canvas.png',clean[y:y+h,x:x+w])
            expected=Renderer(self.assets,w,h).render(self.plan['layers'])
            from collage.render import save_rgb
            save_rgb(self.folder/'planned_canvas.png',expected)
            sheet=np.concatenate([np.uint8(np.clip(expected[:,:,::-1]*255,0,255)),clean[y:y+h,x:x+w]],axis=1)
            save(self.folder/'planned_vs_actual.png',sheet)
            return self.state
        except BaseException as exc:
            if resume_checkpoint is not None:self.state=resume_checkpoint
            self.state['status']='stopped';self.state['error']=str(exc);self.checkpoint()
            if resume_checkpoint is None:
                try:save(self.folder/'stopped.png',self.device.screenshot())
                except Exception:pass
            raise
