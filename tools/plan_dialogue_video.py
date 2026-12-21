"""Local CFR anime dialogue: per-cut landmarks and native portrait replay."""
from pathlib import Path
import cv2,json,sys,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import argparse
from tools.portrait_media import sample,video_writer
from collage.portrait_semantics import verify_runtime,structure_from_faces
from collage.expression_card import plan_expression,Face,_oval
from collage.temporal_portrait import replay_poses,verify_projection
from collage.portrait_stock import calibrated_assets
from collage.render import Renderer
from collage.limits import SizeLimits
from collage.assets import validate_stock

def landmarks(entries,out=None,*,progress=None):
    import torch
    verify_runtime((ROOT/'models/anime-face-28/runtime.json').read_text('utf8'))
    sys.path.insert(0,str(ROOT/'third_party/hysts_anime_face_detector'))
    from anime_face_detector import LandmarkDetector
    torch.set_num_threads(4)
    detector=LandmarkDetector(ROOT/'models/anime-face-28/hrnetv2.safetensors',
        face_detector_name='yolov3',face_detector_checkpoint_path=ROOT/'models/anime-face-28/yolov3.safetensors',
        device='cpu',flip_test=True)
    rows=[]
    for index,_,frame in entries:
        faces=[]
        for face in detector(frame):
            if face['bbox'][4]>=.75:
                faces.append(dict(bbox=face['bbox'].tolist(),keypoints=face['keypoints'].tolist()))
        rows.append(dict(index=index,sha=hashlib.sha256(frame.tobytes()).hexdigest(),faces=faces))
        if len(rows)%12==0:
            print('landmarks',len(rows),flush=True)
        if progress:
            progress(len(rows),len(entries))
    if out is not None:
        out.write_text(json.dumps(rows),'utf8')
    return rows

def face_axes(row):
    if not row['faces']:
        raise ValueError(f"No speaker at source frame {row['index']}")
    f=max(row['faces'],key=lambda d:d['bbox'][4]*np.prod(np.subtract(d['bbox'][2:4],d['bbox'][:2])))
    points=np.array(f['keypoints'])
    a,b=sorted([points[i:i+6,:2].mean(0) for i in (11,17)],key=lambda p:p[0])
    gap=np.linalg.norm(b-a)
    if gap<12:
        raise ValueError(f"Insufficient eye separation at frame {row['index']}")
    u=(b-a)/gap
    return f,points,(a+b)/2,gap,np.stack([u,[-u[1],u[0]]])

def geometry(row):
    _,p,c,g,b=face_axes(row)
    w,h=np.ptp(p[24:,:2]@b.T,axis=0)/g
    return np.array([*c,g,np.arctan2(*b[0,::-1]),w,h])

def shots(entries,rows):
    starts=[0]
    for i in range(1,len(rows)):
        if cv2.absdiff(entries[i][2],entries[i-1][2]).mean()>31:
            starts.append(i)
    for start,end in zip(starts,starts[1:]+[len(rows)]):
        data=np.stack([geometry(row) for row in rows[start:end]])
        target=np.median(data,axis=0)
        target[-1]=np.percentile(data[:,-1],85)
        score=np.abs(data-target)@np.array([.012,.012,.025,2,1,7])
        brows=np.array([np.median(face_axes(r)[1][5:11,2]) for r in rows[start:end]])
        if brows[score.argmin()]<.45:
            score+=4*np.maximum(.65-brows,0.)
        yield start,end,start+np.argsort(score,kind='stable')

def portrait(frame,row,width):
    f,p,c,g,b=face_axes(row)
    zoom=width/g
    origin=np.array([192,79])-zoom*c
    mat=np.column_stack([zoom*np.eye(2),origin])
    source=cv2.warpAffine(frame[:,:,::-1],mat,(384,216),borderValue=(255,255,255)).astype(np.float32)/255
    grid=np.indices((216,384))[::-1].transpose(1,2,0)
    local=(grid-[192,79])@b.T/width
    keep=(np.square(local/[1.45,1.77]).sum(2)<1)&np.all((grid>=origin)&(grid<origin+zoom*np.array([384,216])),axis=2)
    p[:,:2]=p[:,:2]*zoom+origin
    bbox=np.array(f['bbox'])
    bbox[:4]=bbox[:4]*zoom+np.tile(origin,2)
    hints=structure_from_faces(source,keep,[dict(bbox=bbox,keypoints=p)])
    return source,keep,hints,mat

def plan_key(entries,rows,order,assets,sizes,previous=()):
    for ix in order[:min(4,len(order))]:
        for width in (95.,87.,104.):
            source,keep,hints,mat=portrait(entries[ix][2],rows[ix],width)
            if sum(f['role']=='eye' for f in hints['features'])!=2:
                continue
            look=appearance(entries[ix],rows[ix])
            hints['prefer_lit_iris']=any(same_palette(look,prior) and lit for prior,lit in previous)
            layers,meta=plan_expression(assets,source,keep,hints,sizes,192)
            print('anchor',entries[ix][0],width,meta.get('component_layers',meta.get('reason')),flush=True)
            if layers:
                return dict(frame=entries[ix][0],layers=layers,fit=mat.tolist(),
                            lit=not any(e['low_light'] for e in meta['eyes']))
    raise ValueError('No reliable dual-eye anchor')

def library(owned, inventory=None):
    if inventory is None:
        account = json.loads((ROOT/'profiles/local.json').read_text('utf8'))['account_label']
        inventory = ROOT/'data/inventories'/(account+'.json')
    # Optional legacy local measurements belong to preview-only routes.
    measurements = ROOT/'outputs/calibration/motif_materials_20261104/results.json'
    return calibrated_assets(inventory, ROOT/'data/editor-execution-profile.json',
                             include_owned_backgrounds=owned,
                             motif_measurements=measurements if owned else None)


SCALE=816/384
PIVOT=np.array([192,79])*SCALE

def rotation(theta):
    a,b=np.cos(theta),np.sin(theta)
    return np.array([[a,-b],[b,a]])

def rigid(theta,delta):
    mat=np.eye(3)
    mat[:2,:2]=rotation(theta)
    mat[:2,2]=PIVOT+delta-mat[:2,:2]@PIVOT
    return mat

def appearance(entry,row):
    # Colour evidence at the cheek and temples, even on a truncated crown.
    _,_,c,g,b=face_axes(row)
    y,x=np.indices(entry[2].shape[:2])
    u,v=((np.stack([x,y],2)-c)@b.T/g).transpose(2,0,1)
    masks=[(abs(u)<.45)&(v>.17)&(v<.39),
           (abs(u)>.97)&(abs(u)<1.35)&(v>-.1)&(v<.45)]
    if not all(m.sum()>12 for m in masks):
        return None
    return np.array([np.median(entry[2][m],axis=0) for m in masks])

def same_palette(first,second):
    if first is None or second is None:
        return False
    cheek,temple=np.linalg.norm(first-second,axis=1)
    return cheek<60 and temple<75

def hair_source(keys,appearances,i):
    def matches(j):
        return same_palette(appearances[i],appearances[j])
    return max([i]+[j for j in range(len(keys)) if matches(j)],
               key=lambda j:sum(q['component_role']=='hair_tone' for q in keys[j]['layers']))

def hair_layers(renderer,key,donor,theta):
    if key is donor:
        return [q for q in key['layers'] if q['component_role']=='hair_tone']
    # Only transplant entire, independent words. Reject collisions with facial ink.
    canvas=renderer.render([q for q in key['layers'] if q['component_role']!='hair_tone'])
    lock=cv2.dilate(np.uint8(canvas.min(2)<.69),np.ones((5,5),np.uint8))>0
    mat=rigid(theta,np.zeros(2))
    result=[]
    original=[q for q in key['layers'] if q['component_role']=='hair_tone']
    inks=[q['asset_key'] for q in donor['layers'] if q['component_role']=='hair_tone']
    if original and inks:
        # Keep locally fitted locks when the new stamp has the same footprint.
        stamp=max(sorted(set(inks)),key=inks.count)
        def aspect(k):
            h,w=renderer.assets[k].rgba.shape[:2]
            return h/w
        if all(abs(aspect(q['asset_key'])/aspect(stamp)-1)<.10 for q in original):
            return [dict(q,asset_key=stamp) for q in original]
    for p in donor['layers']:
        if p['component_role']!='hair_tone':
            continue
        xy=mat[:2]@[p['x']*816,p['y']*459,1]
        if xy[1]<-24 or xy[1]>482:
            continue
        q=dict(p,x=xy[0]/816,y=np.clip(xy[1]/459,.02,.98),angle=p['angle']-np.degrees(theta))
        if not 0<=q['x']<=1:
            continue
        (x,y,r,b),rgba=renderer.raster(q)
        if np.sum(lock[y:b,x:r] & (rgba[:,:,3]>.5))<4:
            result.append(q)
    return result[:200-sum(p['component_role']!='hair_tone' for p in key['layers'])-5]

def pose_series(rows,key):
    values=np.stack([geometry(row) for row in rows])
    delta=values[:,:4]-values[key,:4]
    # Limit pan in card space, preserving relative movement across the cut.
    delta[:,:2]*=min(1.,.41*values[key,2]/max(1.,abs(delta[:,:2]).max()))
    delta[:,:2]*=np.array([1.,.62])
    prev=np.zeros(3)
    result=[]
    for dx,dy,_,turn in delta:
        current=np.array([dx,dy,turn])
        current=np.where(abs(prev-current)<[1.35,1.45,.018],prev,current)
        result.append(current)
        prev=current
    return np.array(result)-result[key]

def state(row):
    _,p,c,g,b=face_axes(row)
    w,h=geometry(row)[4:]
    eye=np.mean([np.ptp(group[:,:2]@b[1])/g for group in (p[11:17],p[17:23])])
    # Stable visemes. Do not average away a single blink or closed syllable.
    return (int(round(np.clip(w,.18,.75)*10)),int(h>=.068)*max(1,int(round(h*8))),bool(eye<.10))

def mouth_bank(renderer,sizes,keyrow,key,states):
    layers=key['layers']
    parts=lambda *roles:[q for q in layers if q['component_role'] in roles]
    _,p,c,g,b=face_axes(keyrow)
    scale=key['fit'][0][0]*SCALE
    gap=g*scale
    center=PIVOT+(p[24:,:2].mean(0)-c)*scale
    u,v=b
    bank={}
    iris=parts('iris')
    corners=[PIVOT+(group[:,:2]-c)*scale for group in (p[11:17],p[17:23])]
    for w,h,blink in sorted(set(states)):
        kw,kh=state(keyrow)[:2]
        if ((w,h)==(kw,kh) and bool(h)==bool(parts('open_lip'))) or (h>=3 and kh>=3 and abs(h-kh)<=1):
            bank[w,h]=parts('lip','open_lip')
            continue
        if (w,h) in bank:
            continue
        face=Face(renderer,sizes,200)
        face.layers=iris.copy()
        face.canvas=renderer.render(iris)
        face.protected=[cv2.convexHull(np.float32(poly))[:,0] for poly in corners]
        span=gap*w/10
        height=gap*h/8
        if h:
            poly=_oval(center,span*.5,height*.5,u,12)
            if not face.solid(poly,'open_lip',np.array([.92,.46,.58]),center,u,height,smooth_only=True):
                face.solid(poly,'opening',np.zeros(3),center,u,height)
        if len(face.layers)==len(iris):
            a=center-.50*span*u+v*2
            d=center+.50*span*u+v*2
            for start,end in [(a,center-v*2),(center-v*2,d)]:
                face.line(start,end,.015*gap,'lip')
        # The original opening may also mask a large iris donor.
        covers=[q for q in parts('open_lip') if q['asset_key']==face.paper]
        bank[w,h]=covers+face.layers[len(iris):] if not h else face.layers[len(iris):]
    blink_layers=[]
    if any(s[2] for s in states):
        eye=Face(renderer,sizes,30)
        for poly in corners:
            a,d=poly[[0,2]]
            mid=(a+d)*.5-v*.045*gap
            eye.line(a,mid,.026*gap,'lash')
            eye.line(mid,d,.026*gap,'lash')
        blink_layers=eye.layers
    return bank,blink_layers

def assemble(key,hair,bank,shut,viseme):
    w,h,blink=viseme
    layers=key['layers']
    face=[] if blink else [p for p in layers if p['component_role']=='iris']
    face.extend(bank[w,h])
    if blink:
        face.extend(shut)
    omit={'iris','lip','open_lip','hair_tone'}
    if blink:
        omit.update(['lash','lower_lid'])
    face.extend(q for q in layers if q['component_role'] not in omit)
    face.extend(hair[:max(0,200-len(face))])
    return [dict(q,z=z,uid=f"R8_{q['component_role']}_{z}") for z,q in enumerate(face)]


def prepare(entries,rows,keys,renderer,sizes):
    indices=[next(i for i,e in enumerate(entries) if e[0]==k['frame']) for k in keys]
    appearances=[appearance(entries[i],rows[i]) for i in indices]
    for j,(s,e,_) in enumerate(shots(entries,rows)):
        key=keys[j]
        k=indices[j]
        donor=hair_source(keys,appearances,j)
        theta=geometry(rows[k])[3]-geometry(rows[indices[donor]])[3]
        hair=hair_layers(renderer,key,keys[donor],theta)
        states=[state(row) for row in rows[s:e]]
        bank,shut=mouth_bank(renderer,sizes,rows[k],key,states)
        print('shot',j,'hair',len(hair),'from',donor,'lips',{str(v):len(group) for v,group in bank.items()},flush=True)
        poses=pose_series(rows[s:e],k-s)
        unique={st:assemble(key,hair,bank,shut,st) for st in set(states)}
        yield j,s,unique,states,poses,donor


def plan(entries,rows,keys,renderer,sizes):
    result=[]
    for j,s,unique,states,poses,donor in prepare(entries,rows,keys,renderer,sizes):
        variants=list(unique)
        idx=[variants.index(st) for st in states]
        result.append(dict(start=s,hair_reference=donor,key=keys[j]['frame'],
            scale=keys[j]['fit'][0][0]*SCALE,poses=poses.tolist(),
            variants=[dict(state=st,layers=unique[st]) for st in variants],indices=idx))
    return result


def replay_variant(layers,mat):
    # Edge words can slide along the border. Rigid facial donor/cover pairs cannot.
    core=[p for p in layers if p['component_role']!='hair_tone']
    xy=np.array([[q['x']*816,q['y']*459,1] for q in core])@mat[:2].T
    if (xy<0).any() or (xy>[816,459]).any():
        return None
    result=replay_poses(core,mat)
    turn=np.degrees(np.arctan2(mat[1,0],mat[0,0]))
    for p in layers[len(core):]:
        x,y=mat[:2]@[p['x']*816,p['y']*459,1]
        result.append(dict(p,x=float(np.clip(x/816,0,1)),y=float(np.clip(y/459,0,1)),angle=p['angle']-turn))
    return result

def project_dialogue(shot,renderer,limits):
    variants=shot['variants']
    references=[]
    for variant in variants:
        layers=variant['layers']
        validate_stock(layers,renderer.assets)
        if not 1<=len(layers)<=200 or any(not limits.minimum(q['asset_key'])-1e-8<=q['width']<=1 for q in layers):
            raise ValueError('Unusable layer count or width')
        # Audit all edges before adding independently sliding border words.
        references.append(renderer.render([p for p in layers if p['component_role']!='hair_tone']))
    for strength in (1.,.75,.5,.25,0.):
        offset=np.zeros(2)
        for attempt in range(2):
            result=[]
            cache={}
            shifts=[]
            for index,(dx,dy,turn) in zip(shot['indices'],shot['poses']):
                tag=(index,dx,dy,turn)
                if tag in cache:
                    result.append(cache[tag])
                    continue
                mat=rigid(strength*turn,np.array([dx,dy])*shot['scale']*strength+offset)
                layers=replay_variant(variants[index]['layers'],mat)
                if layers is None:
                    break
                core=[p for p in layers if p['component_role']!='hair_tone']
                image=renderer.render(core)
                spill,lost,shift=verify_projection(references[index],image,mat)
                if shift.any() or spill>40 or lost>65:
                    if attempt or not shift.any():
                        break
                    shifts.append(shift)
                for word in layers[len(core):]:
                    renderer.paint(image,word)
                right=np.uint8(np.clip(image[:,:,::-1]*255,0,255))
                meta=dict(matrix=mat.tolist(),strength=strength,count=len(layers),
                          correction=offset.tolist(),spill=spill,lost=lost,
                          preview_sha256=hashlib.sha256(right.tobytes()).hexdigest())
                cache[tag]=right,meta
                result.append(cache[tag])
            if len(result)!=len(shot['indices']):
                break
            if not shifts:
                return result
            move=np.array(shifts)
            offset=move[np.abs(move).argmax(0),[0,1]]
            if abs(offset).max()>36:
                break
    raise ValueError('Unable to replay shot')

def timing(source,entries,stop):
    """Re-time transitions to the largest observed change between two samples."""
    cap=cv2.VideoCapture(str(source))
    rate=cap.get(cv2.CAP_PROP_FPS)
    first=entries[0][0]
    last=round(stop*rate)
    points=[first]
    try:
        if not cap.set(cv2.CAP_PROP_POS_FRAMES,first):
            raise ValueError('Cannot seek to requested frame')
        prev=None
        diffs=[]
        for index in range(first,entries[-1][0]+1):
            ok,frame=cap.read()
            if not ok:
                raise ValueError('Unexpected end of video')
            small=cv2.resize(frame,(192,108),interpolation=cv2.INTER_AREA)
            if prev is not None:
                diffs.append(cv2.absdiff(prev,small).mean())
            prev=small
        for a,b in zip(entries,entries[1:]):
            change=np.array(diffs[a[0]-first:b[0]-first])
            if change.max()>max(.35,.44*change.sum()):
                points.append(a[0]+1+int(change.argmax()))
            else:
                points.append((a[0]+b[0]+1)//2)
    finally:
        cap.release()
    if last<=points[-1]:
        raise ValueError('Invalid final frame')
    return rate,points+[last]

def export(source,entries,stop,shots_data,renderer,limits,out,owned):
    rate,pts=timing(source,entries,stop)
    data=dict(schema='ournotes.dialogue/1',executable=False,uncalibrated_background_experiment=owned,
              frame_rate=rate,first=pts[0],stop=pts[-1],shots=shots_data,frames=[])
    review=[]
    # Validate every shot before opening either encoder.
    sequence=[]
    for j,shot in enumerate(shots_data):
        result=project_dialogue(shot,renderer,limits)
        print('replay',j,len(result),result[0][1]['strength'],flush=True)
        for n,(right,meta) in enumerate(result):
            i=shot['start']+n
            data['frames'].append(dict(shot=j,variant=shot['indices'][n],source_index=entries[i][0],
                start=pts[i],stop=pts[i+1],**meta))
            sequence.append(right)
    cap=cv2.VideoCapture(str(source))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES,pts[0])
        with video_writer(out/'compare.mp4',rate) as video, video_writer(out/'collage.mp4',rate,width=816) as solo:
            for i,(right,meta) in enumerate(zip(sequence,data['frames'])):
                still=cv2.copyMakeBorder(right,0,1,0,0,cv2.BORDER_REPLICATE).tobytes()
                for t in range(meta['start'],meta['stop']):
                    ok,frame=cap.read()
                    if not ok:
                        raise ValueError('Video truncated')
                    left=cv2.resize(frame,(816,459),interpolation=cv2.INTER_AREA)
                    pair=cv2.copyMakeBorder(np.hstack([left,right]),0,1,0,0,cv2.BORDER_REPLICATE)
                    solo.stdin.write(still)
                    video.stdin.write(pair.tobytes())
                    if t==meta['source_index'] and t==shots_data[meta['shot']]['key']:
                        review.append(cv2.resize(pair,(896,252),interpolation=cv2.INTER_AREA))
        if video.returncode or solo.returncode:
            raise RuntimeError('Video encoding failed')
    finally:
        cap.release()
    (out/'review.png').write_bytes(cv2.imencode('.png',np.vstack(review))[1].tobytes())
    (out/'sequence.json').write_text(json.dumps(data,separators=(',',':')),'utf8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--start',type=float,default=0.)
    parser.add_argument('--end',type=float,required=True,help='Exclusive stop in seconds')
    parser.add_argument('--fps',type=float,default=5.,help='Collage planning rate')
    parser.add_argument('--landmarks',type=Path,help='Reuse detections matching decoded frame hashes')
    parser.add_argument('--allow-owned-backgrounds',action='store_true')
    args=parser.parse_args()
    if args.fps<=0 or not 0<=args.start<args.end or not args.source.is_file():
        parser.error('Need a local CFR file, positive sampling rate and a valid interval')
    cv2.setNumThreads(1)
    entries=list(sample(args.source,args.start,args.end-args.start,args.fps))
    if not entries:
        parser.error('Interval shorter than a sample')
    args.output.mkdir(parents=True,exist_ok=False)
    if args.landmarks:
        cache={r['index']:r for r in json.loads(args.landmarks.read_text('utf8'))}
        rows=[]
        for i,_,frame in entries:
            if i not in cache or hashlib.sha256(frame.tobytes()).hexdigest()!=cache[i]['sha']:
                raise ValueError(f'Detection cache mismatch at frame {i}')
            rows.append(cache[i])
    else:
        rows=landmarks(entries,args.output/'faces.json')
    assets,sizes=library(args.allow_owned_backgrounds)
    renderer=Renderer(assets,816,459)
    keys=[]
    prior=[]
    for start,end,order in shots(entries,rows):
        key=plan_key(entries,rows,order,assets,sizes,prior)
        idx=next(i for i in range(start,end) if entries[i][0]==key['frame'])
        prior.append((appearance(entries[idx],rows[idx]),key['lit']))
        keys.append(key)
    layouts=plan(entries,rows,keys,renderer,sizes)
    export(args.source,entries,args.end,layouts,renderer,SizeLimits(assets,sizes),args.output,args.allow_owned_backgrounds)

if __name__=='__main__':
    main()

