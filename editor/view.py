"""R00: measured editor-view zoom, separate from artwork transforms.

Only a verified blank draft may be zoomed automatically. Persist each intent
before input; measure each bounded zoom step instead of assuming a scale.
"""
import json,time
from pathlib import Path
import cv2,numpy as np
from .plan import digest
from collage.limits import selection_fits


def verified_zoom_step(previous,canvas,base,number):
    scale=canvas[2]/previous[2]
    regular=.60<=scale<=.72
    # The game clamps the third click at one third of the original canvas,
    # rather than applying another 2/3 step (live measured 362 -> 272).
    minimum=(number==3 and abs(canvas[2]-base[2]/3)<=1 and abs(canvas[3]-base[3]/3)<=1)
    return (regular or minimum) and abs(canvas[3]/previous[3]-scale)<=.008


def detect_canvas(frame,previous,border_only=False):
    if frame.shape[:2]!=(720,1280):raise RuntimeError('Unexpected editor screenshot size')
    white=(frame.min(axis=2)>247).astype(np.uint8)
    _,_,stats,_=cv2.connectedComponentsWithStats(white,8);result=[]
    px,py,pw,ph=previous;regions=[tuple(map(int,s)) for s in stats[1:]]
    if border_only:
        # A selected object's blue outline may divide the white canvas border
        # into disconnected left/right strips. Join only independently aligned
        # strips; the full outer border still has to pass four-side checks.
        for a in stats[1:]:
            aligned=[b for b in stats[1:] if abs(int(b[1])-int(a[1]))<=1 and abs(int(b[3])-int(a[3]))<=1 and b[4]>1000]
            if len(aligned)<2:continue
            x=min(int(b[0]) for b in aligned);right=max(int(b[0]+b[2]) for b in aligned)
            regions.append((x,int(a[1]),right-x,int(a[3]),sum(int(b[4]) for b in aligned)))
    for x,y,w,h,area in set(regions):
        if not 180<=w<=pw+2 or not 100<=h<=ph+2 or abs(w/h-16/9)>.02:continue
        if abs(x+w/2-(px+pw/2))>5 or abs(y+h/2-(py+ph/2))>30:continue
        if area<w*h*(.10 if border_only else .95):continue
        margin=max(20,min(80,w//5)) if border_only else 20
        strips=[white[y+2,x+margin:x+w-margin],white[y+h-3,x+margin:x+w-margin],
                white[y+20:y+h-20,x+2],white[y+20:y+h-20,x+w-3]]
        if any(s.size==0 or s.mean()<.97 for s in strips):continue
        result.append([int(x),int(y),int(w),int(h)])
    if len(result)!=1:raise RuntimeError(f'Cannot uniquely measure editor canvas: {result}')
    return result[0]


def measure_view(device,previous,border_only=False,timeout=5):
    """Wait read-only for click sparkles to stop joining the canvas border."""
    deadline=time.monotonic()+timeout;last=None;error=None
    while time.monotonic()<deadline:
        frame=device.screenshot()
        try:
            canvas=detect_canvas(frame,previous,border_only)
            if canvas==last:return frame,canvas
            last=canvas
        except RuntimeError as exc:error=exc;last=None
        time.sleep(.15)
    raise RuntimeError(f'Editor canvas did not settle after view input: {error}')


def wait_blank_view(device,vision,frame,timeout=5):
    """Keep the blank criterion unchanged while entry/click effects fade."""
    deadline=time.monotonic()+timeout;stable=0
    while time.monotonic()<deadline:
        stable=stable+1 if vision.is_blank(frame) and device.recognized(frame) else 0
        if stable>=2:return frame
        time.sleep(.15);frame=device.screenshot()
    raise RuntimeError('Automatic view zoom requires the verified blank draft after click effects settle')


def load_view(folder,profile):
    file=Path(folder)/'execution_view.json'
    if not file.exists():return profile
    s=json.loads(file.read_text('utf8'));base=Path(folder)/'profile.json'
    if s.get('schema')!='ournotes.execution-view/1' or digest(base)!=s.get('base_profile_sha256'):
        raise RuntimeError('Execution-view calibration no longer matches the frozen profile')
    reference=(Path(folder)/s['reference']).resolve()
    if reference.parent!=Path(folder).resolve() or digest(reference)!=s.get('reference_sha256'):
        raise RuntimeError('Execution-view reference changed')
    canvas=s['canvas'];prior=profile['canvas'];ratio=canvas[2]/prior[2]
    steps=s.get('zoom_steps',1)
    if type(steps) is not int or not 1<=steps<=3:raise RuntimeError('Unverified editor-view step count')
    lower,upper=(.60,.72) if steps==1 else (.25,.72)
    if not lower<=ratio<=upper or abs(canvas[3]/prior[3]-ratio)>.005:
        raise RuntimeError('Unverified editor-view scale')
    if steps>1:
        measured=s.get('steps',[])
        if len(measured)!=steps:raise RuntimeError('Missing measured zoom steps')
        previous=prior
        for number,step in enumerate(measured,1):
            box=step['canvas'];scale=box[2]/previous[2]
            if not verified_zoom_step(previous,box,prior,number):
                raise RuntimeError('Unverified intermediate zoom scale')
            ref=Path(folder)/step['reference']
            if ref.resolve().parent!=Path(folder).resolve() or digest(ref)!=step['reference_sha256']:
                raise RuntimeError('Intermediate view reference changed')
            observed=cv2.imdecode(np.frombuffer(ref.read_bytes(),np.uint8),1)
            if detect_canvas(observed,previous,step.get('border_only',False))!=box:raise RuntimeError('Intermediate canvas measurement differs')
            previous=box
        if previous!=canvas:raise RuntimeError('Final view differs from measured steps')
    frame=cv2.imdecode(np.frombuffer(reference.read_bytes(),np.uint8),1)
    if detect_canvas(frame,prior,s.get('border_only',False))!=canvas:
        raise RuntimeError('Execution-view screenshot does not support its declared canvas')
    return {**profile,'canvas':canvas,'execution_view_scale':ratio,
            'execution_view_reference':s['reference']}


def needs_smaller_view(plan,assets,profile=None):
    if not isinstance(profile,dict):
        return any((assets[p['asset_key']].kind=='background' or p.get('purpose')=='ink_fill') and p['width']>.8 for p in plan['layers'])
    for pose in plan['layers']:
        key=pose['asset_key'];asset=assets[key]
        if asset.kind!='background' and pose.get('purpose')!='ink_fill':continue
        calibration=profile.get('asset_calibrations',{}).get(key,{})
        if not selection_fits(pose,asset,profile['canvas'],calibration):return True
    return False


def prepare_view(executor,frame):
    from device import ROOT
    from .executor import atomic_json
    from .vision import EditorVision
    from .images import save
    e=executor;file=e.folder/'execution_view.json';intent=e.folder/'view_zoom_intent.json'
    if file.exists() or not needs_smaller_view(e.plan,e.assets,e.profile):return frame
    if intent.exists():raise RuntimeError('Interrupted view change needs explicit screenshot reconciliation; zoom not repeated')
    frame=wait_blank_view(e.device,e.vision,frame)
    anchors=e.device.settings.get('editor_transport',{}).get('anchors',[])
    anchor=next((a for a in anchors if Path(a['file']).stem=='fast_zoomminus'),None) or e.profile.get('zoom_out_anchor')
    if not anchor or anchor['roi']!=[764,24,30,30] or not e.device.recognized(frame):
        raise RuntimeError('Calibrated zoom-out control is unavailable')
    x,y,w,h=anchor['roi'];template=cv2.imdecode(np.frombuffer((ROOT/anchor['file']).read_bytes(),np.uint8),1)
    if cv2.matchTemplate(frame[y:y+h,x:x+w],template,cv2.TM_CCOEFF_NORMED)[0,0]<.94:
        raise RuntimeError('Zoom-out control not confidently recognized')
    base=e.profile;previous=base['canvas'];steps=[];save(e.folder/'view_before.png',frame)
    for number in range(1,4):
        e.check_stop()
        frame=wait_blank_view(e.device,e.vision,frame)
        if cv2.matchTemplate(frame[y:y+h,x:x+w],template,cv2.TM_CCOEFF_NORMED)[0,0]<.94:
            raise RuntimeError('Zoom-out control changed; no input sent')
        atomic_json(intent,{'at':time.time(),'kind':'editor_view_zoom_out','point':[779,40],'step':number,
            'measured_steps':steps,'base_profile_sha256':digest(e.folder/'profile.json'),
            'before_sha256':digest(e.folder/'view_before.png')})
        if not e.device.controller.post_click(779,40).wait().succeeded:raise RuntimeError('View zoom failed; not repeated')
        time.sleep(.2);after,canvas=measure_view(e.device,previous)
        scale=canvas[2]/previous[2]
        if not verified_zoom_step(previous,canvas,base['canvas'],number):
            raise RuntimeError('Unexpected zoom response; no further view input')
        reference=f'view_step_{number}.png';save(e.folder/reference,after)
        steps.append({'canvas':canvas,'reference':reference,'reference_sha256':digest(e.folder/reference)})
        current={**base,'canvas':canvas,'execution_view_scale':canvas[2]/base['canvas'][2]}
        vision=EditorVision(current)
        after=wait_blank_view(e.device,vision,after)
        # Persist the frame that passed the unchanged blank gate, rather than
        # an earlier sample with a transient entry/click effect.
        save(e.folder/reference,after);steps[-1]['reference_sha256']=digest(e.folder/reference)
        if not needs_smaller_view(e.plan,e.assets,current):
            atomic_json(file,{'schema':'ournotes.execution-view/1','base_profile_sha256':digest(e.folder/'profile.json'),
                'canvas':canvas,'reference':reference,'reference_sha256':digest(e.folder/reference),
                'zoom_steps':number,'steps':steps,'artwork_transforms_changed':False})
            e.profile=load_view(e.folder,base);e.vision=EditorVision(e.profile)
            return after
        e.profile=current;e.vision=vision;previous=canvas;frame=after
    raise RuntimeError('Three measured zoom steps cannot expose all controls; no artwork added')
