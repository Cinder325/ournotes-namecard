"""R00/R35/R42. Refine a dialogue basis with local acting and trailing hair."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.plan_dialogue_video import (PIVOT, Face, Renderer, SizeLimits, face_axes,
    landmarks, library, mouth_bank, pose_series, replay_variant, rigid, rotation,
    sample, state, timing, validate_stock, video_writer)
from collage.expression_card import _edge_pair
from collage.eye_occlusion import aperture_track, articulate
from collage.eye_strokes import _ink, blink_arc, refine_strokes
from collage.eye_tracking import gaze_track, measure_pair
from collage.temporal_portrait import replay_poses,verify_projection
from collage.dialogue_identity import restyle


def observe(frame,row):
    """Extract eye darkness, aperture, inner brow slope and lip corners in head space."""
    _,p,c,g,b=face_axes(row)
    pts=(p[:,:2]-c)@b.T*200/g
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    eye_data=[]
    for side in (0,1):
        eye=pts[11+6*side:17+6*side]
        span=np.ptp(eye[:,0])
        height=np.ptp(eye[:,1])
        # Sample only the inner lid, excluding the dark rim and eyelashes.
        y,x=np.mgrid[-.32:.33:19j,-.4:.4:31j]
        uv=np.stack([x*span,y*height],2)+eye.mean(0)
        shade=cv2.remap(gray,np.float32(uv@b*g/200+c),None,cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE).astype(float)
        weight=np.maximum(0,np.percentile(shade,68)-shade)*(1.-3*x*x)
        position=(weight[:,:,None]*np.stack([x*span,y*height],2)).sum((0,1))/(weight.sum()+1)
        brow=pts[5+3*side:8+3*side][::1 if side==0 else -1]
        outer,mid,inner=brow
        good=(45<abs(inner[0]-outer[0])<158 and -150<mid[1]<-25
              and (1-2*side)*(inner[0]-outer[0])>0 and abs(inner[0])<88
              and np.median(p[5+3*side:8+3*side,2])>.42)
        # Cropped foreheads confuse the landmark network. Measure a dark
        # continuous ridge over the inner eye, in temple-to-nose direction.
        direction=1-2*side
        slope=(inner[1]-outer[1])/max(1,abs(inner[0]-outer[0]))
        if not good or g>145:
            steps=np.linspace(-42,42,27)
            levels,slopes=np.meshgrid(np.arange(-81,-36,3),np.arange(-.12,.58,.04))
            v=levels[:,:,None]+slopes[:,:,None]*steps
            u=direction*(steps-84)+np.zeros_like(v)
            samples=[]
            for dy in (-6,0,6):
                pos=np.stack((u,v+dy),axis=3)@b*g/200+c
                samples.append(cv2.remap(gray,np.float32(pos.reshape(-1,27,2)),None,
                    cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(v.shape).astype(float))
            ridge=np.clip(.5*(samples[0]+samples[2])-samples[1],-15,45).mean(2)
            best=np.unravel_index(np.argmax(ridge-.17*abs(levels+57)-8*abs(slopes-.28)),ridge.shape)
            level=levels[best]
            slope=slopes[best]
        else:
            level=mid[1]
        eye_data.extend([*position,height,level,slope])
    left,top,right,bottom=pts[24:]
    angle=np.arctan2(right[1]-left[1],max(right[0]-left[0],22))
    bend=((left+right-top-bottom)*.5)[1]
    return np.array([*eye_data,*pts[24:].mean(0),angle,bend])


def tracks(entries,rows):
    raw=np.stack([observe(e[2],row) for e,row in zip(entries,rows)])
    closed=np.array([state(row)[2] for row in rows])
    good=np.flatnonzero(~closed)
    if not len(good):
        raise ValueError('Shot lacks a visible eye reference')
    # Interpolate noisy estimates during a blink, retaining the actual
    # closed-lid event separately. Smooth in each cut independently.
    for k in range(10):
        raw[:,k]=np.interp(np.arange(len(raw)),good,raw[good,k])
    padded=np.pad(raw,((1,1),(0,0)),mode='edge')
    prev,after=padded[:-2],padded[2:]
    values=.6*raw+.2*(prev+after)
    values[:,10:]=raw[:,10:]
    deadband=np.array([1.2,1.2,2.5,3,.04]*2+[2,2,.045,1.7])
    for i in range(1,len(raw)):
        values[i]=np.where(abs(values[i]-values[i-1])<deadband,values[i-1],values[i])
    return values


def hold_strokes(entries, rows, poses, signals, openings, key):
    """Pool detector noise on repeated drawings, separately for each brow and eye.

    Compare to the first drawing of a run in fixed screen coordinates. Following
    the landmarks here would turn detector jitter into apparent source motion.
    """
    gray = [cv2.cvtColor(e[2],cv2.COLOR_BGR2GRAY) for e in entries]
    closed = [state(row)[2] for row in rows]
    y,x = np.mgrid[-82:34:2,-146:148:2]
    grid = np.stack([x,y],axis=2)
    h,w = gray[0].shape
    def runs(mask):
        start = 0
        while start < len(rows):
            _,_,center,gap,basis = face_axes(rows[start])
            xy = np.float32(grid@basis*(gap/202)+center)
            valid = mask & (xy[:,:,0]>1) & (xy[:,:,0]<w-2) & (xy[:,:,1]>1) & (xy[:,:,1]<h-2)
            end = start+1
            if valid.sum() >= .35*mask.sum():
                def detail(i):
                    patch = cv2.remap(gray[i],xy,None,cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
                    # Suppress soft illumination changes, retain shifting ink.
                    return (patch-cv2.GaussianBlur(patch,(0,0),2.))[valid]
                anchor = detail(start)
                while end < len(rows) and closed[end] == closed[start]:
                    if np.percentile(np.abs(detail(end)-anchor),97) > 6.:
                        break
                    end += 1
            if end-start > 1:
                yield slice(start,end)
            start = end

    holds = [[],[]]
    for side, region in enumerate((x < -30,x > 30)):
        pos = side*5
        for span in runs(region & (y < -36)):
            brow = signals[span,pos+3:pos+5]
            brow[:] = np.median(brow,axis=0)
        for span in runs(region & (y >= -36)):
            holds[side].append(span)
            eye = signals[span,pos:pos+3]
            eye[:] = np.median(eye,axis=0)
            openings[span,side] = np.median(openings[span,side],axis=0)
    for span in runs((abs(x)>30) & (y>=-36)):
        poses[span] = poses[key] if span.start <= key < span.stop else np.median(poses[span],axis=0)
    return holds


def source_pupils(raw,frame,row):
    """Remove detector letterboxing before sampling original-resolution eyes."""
    _,points,center,gap,basis=face_axes(row)
    target=np.array(frame.shape[1::-1])
    size=np.array(raw.shape[1::-1])
    fitted=np.maximum(1,np.rint(size*np.min(target/size)).astype(int))
    offset=(target-fitted)//2
    points[:,:2]-=offset
    return measure_pair(raw,fitted,center-offset,gap,basis,points)


def read_pupils(source,entries,rows):
    """Only keep the two small measurements from each full-resolution frame."""
    cap=cv2.VideoCapture(str(source))
    first=entries[0][0]
    result=[]
    try:
        if not cap.set(cv2.CAP_PROP_POS_FRAMES,first):
            raise ValueError('Cannot seek to the eye tracking interval')
        t=first
        for (index,_,frame),row in zip(entries,rows):
            while t<index:
                if not cap.grab():
                    raise ValueError(f'Short recording at frame {t}')
                t+=1
            ok,raw=cap.read()
            if not ok or t!=index:
                raise ValueError(f'Cannot align eye measurement at {index}')
            t+=1
            result.append(source_pupils(raw,frame,row))
    finally:
        cap.release()
    return result


def hair_motion(poses,scale):
    """A damped two-axis lag, with inertia from pan and angular velocity."""
    pos=poses[:,:2]*scale
    pos[:,0]-=poses[:,2]*195.
    velocity=np.zeros(2)
    offset=np.zeros(2)
    out=[offset.copy()]
    for step in np.diff(pos,axis=0):
        velocity=.55*velocity-.40*offset-np.clip(step,-30,30)*[.47,.23]
        offset=np.clip(offset+velocity,[-27,-10],[27,10])
        out.append(np.where(abs(offset)<.55,0.,offset).round(1))
    return out


def sway(letters,lag,mat):
    out=[]
    for q in letters:
        x,y=q['x']*816,q['y']*459
        root=np.clip((y-PIVOT[1]-14)/245,0,1)
        # Root stays attached. The tangent of the bend rotates each word.
        dx,dy=lag*root**1.8
        xy=mat[:2]@[x+dx,y+dy,1]
        angle=q['angle']+np.degrees(np.arctan2(lag[0]*1.8*root**.8,245)
                                     -np.arctan2(mat[1,0],mat[0,0]))
        out.append(dict(q,x=float(np.clip(xy[0]/816,0,1)),y=float(np.clip(xy[1]/459,0,1)),angle=angle))
    return out


def locate(layers,center,delta,theta=0.):
    mat=rigid(theta,np.zeros(2))
    mat[:2,2]=center+delta-mat[:2,:2]@center
    return replay_poses(layers,mat)


def brow_pressure(signals):
    """A low inward-sloping pair plus a narrowed gaze, measured per cut."""
    eye = np.median(signals[:, :10], axis=0).reshape(2, 5)
    low = np.clip((54 + eye[:, 3].mean())/10, 0., 1.)
    inward = np.clip((eye[:, 4].min() - .12)/.14, 0., 1.)
    narrow = np.clip((66 - eye[:, 2].mean())/12, 0., 1.)
    return float(low * inward * narrow)


def eyebrows(face,signals,basis,pressure=0.):
    minimum=max(face.limits.minimum(face.black),face.limits.minimum(face.paper)/1.07)
    result=[]
    for i,sign in enumerate((1,-1)):
        _,_,aperture,y,slope=signals[5*i:5*i+5]
        # Narrow eyes draw the inner tip down. Leave a gap over the eyelid.
        slope=np.clip(slope,-.32,.54)
        level=np.clip(.74*y-.26*52,-93,-43)
        level=min(level,-.47*aperture-11-38*max(0,slope))
        a=PIVOT+np.array([-137*sign,level-48*slope+2*pressure])@basis
        b=PIVOT+np.array([(-41+10*pressure)*sign,level+48*slope+10*pressure])@basis
        if a[0]>b[0]:
            a,b=b,a
        pair=next(_edge_pair(face.r.assets,face.black,face.paper,minimum,a,b,
                             3.6+1.9*max(0,slope)+3*pressure,face.size),None)
        if not pair or pair[0]['y']>np.mean([a[1],b[1]])/459:
            return []
        # Rotate the paper around the ink stroke, not around the sheet
        # centre. Keep an expressive inner tip and a thin outer tail.
        cover=locate(pair[1:],(a+b)/2,np.zeros(2),-.049*sign)[0]
        result.extend(dict(q,component_role='brow') for q in (pair[0],cover))
    return result


def blink(face,p,c,scale,basis):
    # Whole paper edges, angled slightly up toward the outer corners.
    for poly in [p[11:17],p[17:23]]:
        a,b=PIVOT+(poly[[0,2],:2]-c)*scale
        mid=(a+b)/2+basis[1]*7
        face.line(a,mid,5,'lash')
        face.line(mid,b,5,'lash')
    return face.layers

def variant_for(shot,w,h):
    def distance(v):
        a,b,shut=v['state']
        return 100*shut+20*(bool(h)!=bool(b))+abs(a-w)+1.7*abs(b-h)
    return min(shot['variants'],key=distance)


def animate(layers,features,neutral,basis,center,closed,blink_layers,brows,amount):
    # In head coordinates the donor plus covers of each feature move as a unit.
    parts={}
    for p in layers:
        parts.setdefault(p['component_role'],[]).append(p)
    delta=features-neutral
    dx=np.clip((delta[0]+delta[5])*.87+(neutral[0]+neutral[5])*.43,-10,10)
    dy=np.clip((delta[1]+delta[6])*.65,-4,4)
    squeeze=np.clip(-(delta[2]+delta[7])*.23,-6,10)
    iris_shift=np.array([dx,dy+min(squeeze,0)])@basis*amount
    lid_shift=basis[1]*squeeze*amount
    shift=np.clip(delta[10:12]*.6,[-10,-8],[10,7])@basis*amount
    tilt=np.clip(delta[12],-.19,.19)*amount
    final=[]
    if not closed:
        final.extend(locate(parts.get('iris',[]),center,iris_shift))
    if 'open_lip' in parts:
        # White-only groups also hide earlier donors, leave them in place.
        group=parts['open_lip']
        final.extend(group if 'lip' in parts else locate(group,center,shift,tilt))
    if 'lip' in parts:
        # A closed mouth is two separately masked strokes. Bend at their shared joint.
        lips=parts['lip']
        starts=[i for i,q in enumerate(lips) if ':MasterBackground:1:' in q['asset_key']]
        bend=np.clip((features[13]-3)*.042,-.16,.16)*amount
        if len(starts)==2 and starts[0]==0:
            final.extend(locate(lips[:starts[1]],center,shift,tilt-bend))
            final.extend(locate(lips[starts[1]:],center,shift,tilt+bend))
        else:
            final.extend(locate(lips,center,shift,tilt))
    if closed:
        final.extend(blink_layers)
    else:
        final.extend(locate(parts['lash'],center,lid_shift))
        final.extend(locate(parts.get('lower_lid',[]),center,-.35*lid_shift))
    final.extend(brows or parts.get('brow',[]))
    final.extend(q for q in layers if q['component_role'] not in
                 ('iris','lash','lower_lid','lip','open_lip','brow','hair_tone'))
    return final


def expand_openings(shot,rows,k,r,sizes):
    # A faster sample can reveal the short attack before a held vowel.
    states=sorted({state(row)[:2] for row in rows if not state(row)[2]})
    missing=[(w,h,False) for w,h in states if abs(variant_for(shot,w,h)['state'][1]-h)>=1]
    if not missing:
        return shot
    fit=[[shot['scale']*384/816]]
    base=variant_for(shot,*state(rows[k])[:2])['layers']
    bank,_=mouth_bank(r,sizes,rows[k],dict(layers=base,fit=fit),missing)
    variants=list(shot['variants'])
    for w,h,closed in missing:
        lips=bank[w,h]
        if lips:
            layers=[q for q in base if q['component_role']=='iris']+lips
            layers.extend(q for q in base if q['component_role'] not in ('iris','lip','open_lip'))
            variants.append(dict(state=[w,h,closed],layers=layers))
    return dict(shot,variants=variants)


def eye_corners(points, center, basis, scale):
    return ((points[[11,13,17,19],:2]-center)@basis.T*scale).reshape(2,2,2)


def refine_shot(entries,rows,shot,info,r,sizes,*,track_lids=True,pupils=None):
    k=next(i for i,e in enumerate(entries) if e[0]==shot['key'])
    shot=expand_openings(shot,rows,k,r,sizes)
    _,p,c,g,basis=face_axes(rows[k])
    center=PIVOT+(p[24:,:2].mean(0)-c)*shot['scale']
    features=tracks(entries,rows)
    openings=aperture_track([face_axes(row)[1][:,:2] for row in rows]) if track_lids else None
    poses=pose_series(rows,k)
    gaze=[None]*len(rows)
    if track_lids:
        holds=hold_strokes(entries,rows,poses,features,openings,k)
        if pupils is not None:
            gaze=gaze_track(pupils,[state(row)[2] for row in rows],holds)
    pressure=brow_pressure(features) if track_lids else 0.
    # A turned face pulls the pinched brow pair towards the visible nose.
    bridge = pressure*np.clip((p[23,:2]-c)@basis[0]*.13*202/g,-6.,6.)
    # Hold the secondary lash count through a cut, including detector chatter.
    wing=np.median(features[:,[3,8]].mean(1)) > -61
    lags=hair_motion(poses,shot['scale'])
    face=Face(r,sizes,200)
    corners=eye_corners(p,c,basis,shot['scale'])
    shut=[] if track_lids else blink(Face(r,sizes,32),p,c,shot['scale'],basis)
    guards={}
    grid=np.indices((459,816),dtype=np.float32)[::-1].transpose(1,2,0)
    for i,(row,(dx,dy,turn),signal,lag) in enumerate(zip(rows,poses,features,lags)):
        w,h,closed=state(row)
        variant=variant_for(shot,w,h)
        layers=variant['layers']
        letters=[q for q in layers if q['component_role']=='hair_tone']
        if id(variant) not in guards:
            core=[q for q in layers if q['component_role']!='hair_tone']
            guards[id(variant)]=r.render(core)
        reference=guards[id(variant)]
        brows=eyebrows(face,signal,basis,pressure)
        strength=info['strength']
        # Closed eyes have no iris donor. Use a little headroom for
        # expression changes that lower the jaw beyond the reference crop.
        mat=rigid(turn*strength,np.array([dx,dy])*shot['scale']*strength+info['correction'])
        points=np.array([[q['x']*816,q['y']*459,1] for q in layers
                         if q['component_role']!='hair_tone'])@mat[:2].T
        mat[:2,2]+=np.minimum([812,452]-points.max(0),0)
        if closed and track_lids:
            # Snap the fine lid fold after the head turn. Its final pixels
            # can detach if its tapered tip is snapped in the neutral pose.
            strokes=blink_arc(face,corners,basis@mat[:2,:2].T,mat[:2]@np.r_[PIVOT,1])
            shut=replay_poses(strokes,np.linalg.inv(mat))
        # Motion is allowed in the two eyes, brow line and mouth only.
        uv=(grid-mat[:2]@np.r_[PIVOT,1])@mat[:2,:2]@basis.T
        x,y=uv.transpose(2,0,1)
        lip=(center-PIVOT)@basis.T
        movable=((abs(x)<179)&(y>-128)&(y<68)) | ((abs(x-lip[0])<88)&(abs(y-lip[1])<67))
        expected=cv2.warpAffine(reference,mat[:2],(816,459),borderValue=(1.,1.,1.))
        spill=lost=None
        for amount in (1.,.5,0.):
            try:
                core=animate(layers,signal,features[k],basis,center,closed,shut,brows,amount)
            except ValueError as error:
                if str(error)!='Transformed layer leaves the canvas':
                    raise
                continue
            moved=replay_variant(core,mat)
            if moved is None:
                continue
            image=r.render(moved)
            masked=image.copy()
            masked[movable]=expected[movable]
            spill,lost,correction=verify_projection(expected,masked,np.eye(3))
            if spill<=36 and lost<=56 and not correction.any():
                break
        else:
            raise ValueError(f"Unsafe projection at {entries[i][0]}, spill {spill}, loss {lost}, pose {mat.tolist()}")
        hair=sway(letters,lag,mat)
        if len(moved)>200:
            raise ValueError('Face exceeds layer budget')
        for q in hair[:200-len(moved)]:
            r.paint(image,q)
            moved.append(q)
        ordered=[dict(q,uid=f'R9_{z}',z=z) for z,q in enumerate(moved)]
        eye_mode='closed' if closed else 'original'
        optics=[]
        if track_lids and not closed:
            ordered,image,eye_mode=articulate(ordered,image,face,openings[i],
                basis@mat[:2,:2].T,mat[:2]@np.r_[PIVOT,1],pressure,gaze=gaze[i],optics=optics)
        shaped=False
        if track_lids and (closed or eye_mode=='tracked'):
            ordered,image,shaped=refine_strokes(ordered,image,face,signal,
                basis@mat[:2,:2].T,mat[:2]@np.r_[PIVOT,1],pressure,wing,closed,bridge)
        yield ordered,dict(blink=closed,amount=amount,hair=lag.tolist(),brows=bool(brows),shaped=shaped,optics=optics,
                           matrix=mat.tolist(),spill=spill,loss=lost,eye_mode=eye_mode,brow_pressure=pressure),image


def blink_transitions(frames, corners, basis, face):
    """Ease a one-sample blink inside its existing display interval.

    Only the irises and their covers follow the adjacent gaze. The current
    drawing owns the mouth, head pose and hair for the entire blink interval.
    """
    def partial(donor, anchor, t, phase):
        mat=np.array(anchor['matrix'])
        axes=basis@mat[:2,:2].T
        origin=mat[:2]@np.r_[PIVOT,1]
        strokes=blink_arc(face,corners,axes,origin,half=True,opening=phase=='opening')
        layers=anchor['layers']
        parts=[p for p in donor['layers'] if p['component_role'] in ('iris','lid_mask','eye_crease')]
        if parts:
            parts=replay_variant(parts,mat@np.linalg.inv(donor['matrix']))
            if parts is None:
                return None
        index=next(i for i,p in enumerate(layers) if p['component_role']=='lash')
        candidate=parts+layers[:index]+strokes+[p for p in layers[index:] if p['component_role']!='lash']
        if any(not (0<=p['x']<=1 and 0<=p['y']<=1 and p['width']<=1) for p in strokes):
            return None
        candidate=[dict(p,uid=f'ACT_{i}',z=i) for i,p in enumerate(candidate)]
        im=face.r.render(candidate)
        # A lowered eyelid can fully cover iris donors. Recover only the
        # required places, only when removal is pixel-exact on replay.
        excess=len(candidate)-face.budget
        if excess>0:
            hidden=[q['uid'] for p,q in zip(candidate,face.r.visibility(candidate))
                    if p['component_role']=='iris' and q['visible_fraction']==0]
            if len(hidden)<excess:
                return None
            skip=set(hidden[:excess])
            kept=[p for p in candidate if p['uid'] not in skip]
            candidate=[dict(p,uid=f'ACT_{i}',z=i) for i,p in enumerate(kept)]
            if not np.array_equal(im,face.r.render(candidate)):
                return None
        before=face.r.render(layers)
        # Ignore changes to the faint paper ruling, but catch both exposed
        # colour and marks erased by the half-lid backing.
        changed=(_ink(im)|_ink(before)) & (np.max(abs(im-before),axis=2)>.22)
        y,x=np.nonzero(changed)
        u,v=((np.column_stack((x,y))-origin)@axes.T).T
        if np.any((abs(u)>180)|(abs(u)<16)|(v < -65)|(v > 30)):
            return None
        image=np.uint8(np.clip(im[:,:,::-1]*255,0,255))
        return dict(anchor,source=t,start=t,stop=t+1,layers=candidate,
                    blink=False,optics=donor.get('optics',[]),
                    eye_mode=phase,sha=hashlib.sha256(image.tobytes()).hexdigest())

    for i,f in enumerate(frames):
        if (f['blink'] and 0<i<len(frames)-1 and f['start']<f['source']<f['stop']-1
                and all(q['eye_mode']=='tracked' and q['shaped'] and q['shot']==f['shot']
                        for q in (frames[i-1],frames[i+1]))):
            closing=partial(frames[i-1],f,f['start'],'closing')
            opening=partial(frames[i+1],f,f['stop']-1,'opening')
            if closing and opening:
                yield closing
                yield dict(f,start=f['start']+1,stop=f['stop']-1)
                yield opening
                continue
        yield f


def build(source,ref,entries,rows,r,sizes,out,*,track_lids=True,save=True,progress=None):
    """Build an independent, replayable sequence at the denser cadence."""
    cap=cv2.VideoCapture(str(source))
    rate=cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if abs(rate-ref['frame_rate'])>.001 or entries[0][0]!=ref['first']:
        raise ValueError('Source timeline differs from basis')
    rate,pts=timing(source,entries,ref['stop']/rate)
    pupils=read_pupils(source,entries,rows) if track_lids else None
    data=perform(ref,entries,rows,r,sizes,pts,pupils,track_lids=track_lids,progress=progress)
    if save:
        save_sequence(out,data)
    return data


def perform(ref,entries,rows,r,sizes,pts,pupils,*,track_lids=True,progress=None):
    """One acting pass for a still, a newly detected clip or a saved basis."""
    rate=ref['frame_rate']
    limits=SizeLimits(r.assets,sizes)
    # Use the old cut boundaries in source frames, not rounded sample numbers.
    starts=[ref['frames'][sh['start']]['start'] for sh in ref['shots']]+[ref['stop']]
    offsets=np.searchsorted([e[0] for e in entries],starts)
    data=dict(schema='ournotes.dialogue/2',executable=False,frame_rate=rate,style='portrait_words',
              first=ref['first'],stop=ref['stop'],frames=[],
              uncalibrated_background_experiment=ref['uncalibrated_background_experiment'])
    for j,(a,b) in enumerate(zip(offsets,offsets[1:])):
        shot=ref['shots'][j]
        info=ref['frames'][shot['start']]
        print('shot',j+1,a,b,flush=True)
        frames=[]
        for i,(ls,meta,im) in enumerate(refine_shot(entries[a:b],rows[a:b],shot,info,r,sizes,
                                                   track_lids=track_lids,
                                                   pupils=pupils[a:b] if track_lids else None),int(a)):
            image=np.uint8(np.clip(im[:,:,::-1]*255,0,255))
            frames.append(dict(source=entries[i][0],shot=j,start=pts[i],stop=pts[i+1],
                layers=ls,sha=hashlib.sha256(image.tobytes()).hexdigest(),**meta))
            if progress:
                progress(i+1,len(entries))
        if track_lids and rate>=24:
            key=next(i for i in range(a,b) if entries[i][0]==shot['key'])
            _,p,c,_,basis=face_axes(rows[key])
            frames=blink_transitions(frames,eye_corners(p,c,basis,shot['scale']),basis,Face(r,sizes,200))
        for frame in frames:
            ls=frame['layers']
            validate_stock(ls,r.assets)
            if len(ls)>200 or any(not limits.minimum(p['asset_key'])-1e-8<=p['width']<=1 for p in ls):
                raise ValueError(f"Invalid sticker at source frame {frame['source']}")
            data['frames'].append(frame)
    return data


def save_sequence(out,data):
    with gzip.open(out/'sequence.json.gz','xt',encoding='utf8',compresslevel=5) as stream:
        json.dump(data,stream,separators=(',',':'))


def style_performance(style, acting, ref, entries, rows, renderer, sizes, *, progress=None):
    """Start every route from the same neutral performance, including the bust."""
    if style == 'portrait_color':
        draw = restyle
    elif style in ('portrait_words', 'portrait_bust'):
        if not ref['uncalibrated_background_experiment']:
            if style == 'portrait_bust':
                raise ValueError('Upper-body preview requires the offline portrait inventory')
            return acting
        if style == 'portrait_bust':
            from collage.upper_body import portrait_bust as draw
        else:
            from collage.word_locks import restyle_words as draw
    else:
        raise ValueError(f'Unknown portrait style {style}')
    keys = {s['key'] for s in ref['shots']}
    images = {t: image for t, _, image in entries if t in keys}
    axes = {row['index']: face_axes(row) for row in rows if row['index'] in keys}
    return draw(acting, ref, images, axes, PIVOT, renderer, sizes, progress=progress)


def checked_replay(r,frame):
    image=np.uint8(np.clip(r.render(frame['layers'])[:,:,::-1]*255,0,255))
    if hashlib.sha256(image.tobytes()).hexdigest()!=frame['sha']:
        raise ValueError(f"Replay differs at source frame {frame['source']}")
    return cv2.copyMakeBorder(image,0,1,0,0,cv2.BORDER_REPLICATE)


def check_alignment(data,baseline):
    """A side-by-side comparison must cover the very same acting intervals."""
    def timeline(seq):
        return [(f['start'],f['source'],f['stop'],f['shot']) for f in seq['frames']]
    if (any(data[k]!=baseline[k] for k in ('frame_rate','first','stop'))
            or timeline(data)!=timeline(baseline)):
        raise ValueError('Comparison has different timing, samples or cuts')


def encode(source,data,r,out,*,baseline=None,keys=(),progress=None,save_review=True):
    """Encode from the actual saved layout, checking every pre-encode frame."""
    if baseline is not None:
        check_alignment(data,baseline)
    cap=cv2.VideoCapture(str(source))
    rate=data['frame_rate']
    review=[]
    previous=None
    try:
        if not cap.set(cv2.CAP_PROP_POS_FRAMES,data['first']):
            raise ValueError('Cannot seek to recording start')
        width=2448 if baseline else 1632
        blink_shown=False
        with video_writer(out/'compare.mp4',rate,width=width) as comparison, video_writer(out/'collage.mp4',rate,width=816) as solo:
            for i,f in enumerate(data['frames']):
                still=checked_replay(r,f)
                right=np.hstack([checked_replay(r,baseline['frames'][i]),still]) if baseline else still
                for t in range(f['start'],f['stop']):
                    ok,raw=cap.read()
                    if not ok:
                        raise ValueError('Recording ended early')
                    left=cv2.resize(raw,(816,459),interpolation=cv2.INTER_AREA)
                    pair=np.hstack([cv2.copyMakeBorder(left,0,1,0,0,cv2.BORDER_REPLICATE),right])
                    comparison.stdin.write(pair.tobytes())
                    solo.stdin.write(still.tobytes())
                    if not save_review:
                        continue
                    if baseline:
                        if t in keys or (f['blink'] and not blink_shown and t==f['source']):
                            review.append(cv2.resize(pair,(1440,270),interpolation=cv2.INTER_AREA))
                            blink_shown |= f['blink']
                    elif t==f['source'] and (previous!=f['shot'] or f['blink']):
                        review.append(cv2.resize(pair,(800,225),interpolation=cv2.INTER_AREA))
                previous=f['shot']
                if progress:
                    progress(i+1,len(data['frames']))
        if comparison.returncode or solo.returncode:
            raise RuntimeError('Video encoder failed')
    finally:
        cap.release()
    if save_review:
        (out/'review.jpg').write_bytes(cv2.imencode('.jpg',np.vstack(review))[1].tobytes())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('basis',type=Path,help='R8 sequence.json for the same source recording')
    parser.add_argument('output',type=Path)
    parser.add_argument('--fixed-pupils',action='store_true',help='Keep original iris and eyelid stacks')
    parser.add_argument('--style',choices=('portrait_words','portrait_color','portrait_bust'),
                        help='Choose printed locks, coloured panels, or an offline bust with clothing')
    parser.add_argument('--identity',nargs='?',const=True,type=Path,metavar='SEQUENCE',
                        help='Fit native hair and collar over fresh acting or a frozen sequence.json.gz')
    parser.add_argument('--acting',type=Path,metavar='SEQUENCE',
                        help='Reuse a frozen word performance as the input for the selected style')
    parser.add_argument('--compare-with',type=Path,metavar='SEQUENCE',
                        help='Display an aligned previous sequence.json.gz in the middle column only')
    parser.add_argument('--cache',type=Path,nargs='*',default=[],help='Landmark caches verified by frame hashes')
    args=parser.parse_args()
    if args.style not in (None,'portrait_color') and args.identity:
        parser.error('--identity requires portrait_color')
    if isinstance(args.identity,Path) and args.acting:
        parser.error('Supply just one frozen performance')
    style=args.style or ('portrait_color' if args.identity else 'portrait_words')
    frozen=args.identity if isinstance(args.identity,Path) else args.acting
    cv2.setNumThreads(1)
    ref=json.loads(args.basis.read_text('utf8'))
    if ref['schema']!='ournotes.dialogue/1':
        parser.error('Need an R8 dialogue basis')
    if (style!='portrait_words' or frozen) and not ref['uncalibrated_background_experiment']:
        parser.error('Identity previews require the offline owned-background experiment')
    if frozen and args.fixed_pupils:
        parser.error('Frozen acting cannot be combined with --fixed-pupils')
    rate=ref['frame_rate']
    start=ref['first']/rate
    duration=(ref['stop']-ref['first'])/rate
    entries=list(sample(args.source,start,duration,10))
    indices={e[0] for e in entries}
    if any(s['key'] not in indices for s in ref['shots']):
        parser.error('Keyframes must lie on the new sampling grid. Use a 5 fps basis.')
    cache={}
    for path in args.cache:
        cache.update({r['index']:r for r in json.loads(path.read_text('utf8'))})
    for i,_,frame in entries:
        if i in cache and cache[i]['sha']!=hashlib.sha256(frame.tobytes()).hexdigest():
            parser.error(f'Detection cache mismatch at frame {i}')
    args.output.mkdir(parents=True,exist_ok=False)
    required={s['key'] for s in ref['shots']} if frozen else indices
    missing=[e for e in entries if e[0] in required and e[0] not in cache]
    if missing:
        more=landmarks(missing,args.output/'added.json')
        cache.update({r['index']:r for r in more})
    rows=[cache[e[0]] for e in entries if e[0] in required]
    assets,sizes=library(ref['uncalibrated_background_experiment'])
    r=Renderer(assets,816,459)
    baseline=None
    if frozen:
        with gzip.open(frozen,'rt',encoding='utf8') as stream:
            saved=json.load(stream)
        acting=saved.get('acting',{}).get('words',saved)
    else:
        acting=build(args.source,ref,entries,rows,r,sizes,args.output,
                     track_lids=not args.fixed_pupils,save=False)
    data=style_performance(style,acting,ref,entries,rows,r,sizes)
    save_sequence(args.output,data)
    if style in ('portrait_color','portrait_bust'):
        baseline=acting
    if args.compare_with:
        with gzip.open(args.compare_with,'rt',encoding='utf8') as stream:
            baseline=json.load(stream)
    with gzip.open(args.output/'sequence.json.gz','rt',encoding='utf8') as stream:
        encode(args.source,json.load(stream),r,args.output,baseline=baseline,
               keys={shot['key'] for shot in ref['shots']})


if __name__=='__main__':
    main()

