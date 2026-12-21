"""Original, reviewable cartoon/portrait landmark heuristics (R00).

Finds a compact interior mouth candidate, then pairs nearby short dark strokes.
Also checks paired eye components inside a pale warm face region, supported by
a smaller mouth below. This is not a general face model: low-confidence cases
return no landmarks. Confidence values are heuristic, not calibrated probabilities.
No reference-image-specific coordinates or character names are used.
"""
import math
import cv2
import numpy as np


def _detect_cartoon(target,foreground):
    h,w=foreground.shape
    gray=cv2.cvtColor(target.astype(np.float32),cv2.COLOR_RGB2GRAY)
    inside=cv2.distanceTransform(foreground.astype(np.uint8),cv2.DIST_L2,3)
    contrast=cv2.GaussianBlur(gray,(0,0),max(1,w/180))-gray
    area=max(1,int(foreground.sum()))
    fy,fx=np.nonzero(foreground)
    empty={'method':'cartoon mouth-and-eye-stroke geometry','eye_pair':[],
           'review_required':True,'is_general_face_detector':False,'candidates':[]}
    if not len(fx):return empty
    center=np.array([fx.mean(),fy.mean()]);diagonal=max(1,float(np.hypot(np.ptp(fx),np.ptp(fy))))
    dark=(gray<.34)&foreground&(inside>max(1,w*.004))
    n,labels,stats,_=cv2.connectedComponentsWithStats(dark.astype(np.uint8))
    mouths=[]
    for i in range(1,n):
        x,y,bw,bh,size=map(int,stats[i]);mask=labels==i
        if not max(12,area*.002)<size<area*.055:continue
        aspect=bw/max(1,bh);compact=size/max(1,bw*bh)
        # Tall filled irises must not become the mouth reference, which used
        # to promote two unrelated fringe strokes to an apparent eye pair.
        if not .95<aspect<2.4 or compact<.25:continue
        yy,xx=np.nonzero(mask);at=np.array([xx.mean(),yy.mean()])
        halo=cv2.dilate(mask.astype(np.uint8),np.ones((9,9),np.uint8)).astype(bool)&~mask&foreground
        separation=float(gray[halo].mean()-gray[mask].mean()) if halo.any() else 0
        halo_color=np.median(target[halo],axis=0) if halo.any() else np.zeros(3,np.float32)
        halo_hsv=cv2.cvtColor(halo_color.astype(np.float32).reshape(1,1,3),cv2.COLOR_RGB2HSV)[0,0]
        if not (10<float(halo_hsv[0])<90 and float(halo_hsv[1])>.35):continue
        score=separation*2+compact*.3-float(np.linalg.norm(at-center))/diagonal
        mouths.append({'bbox':[x,y,x+bw,y+bh],'center':at.tolist(),'area':size,
                       'score':score,'label':i,'contrast':separation})
    if not mouths:return empty
    mouths.sort(key=lambda a:-a['score']);mouth=mouths[0]
    mx,my=mouth['center'];mw=mouth['bbox'][2]-mouth['bbox'][0];mh=mouth['bbox'][3]-mouth['bbox'][1]
    strokes=(contrast>.045)&(gray<.58)&foreground&(inside>max(1,w*.003))
    strokes[labels==mouth['label']]=False
    n,components,stats,_=cv2.connectedComponentsWithStats(strokes.astype(np.uint8))
    candidates=[]
    for i in range(1,n):
        x,y,bw,bh,size=map(int,stats[i]);mask=components==i
        if not 3<=size<=max(12,mouth['area']*.35):continue
        yy,xx=np.nonzero(mask);at=np.array([xx.mean(),yy.mean()])
        distance=float(np.linalg.norm(at-[mx,my]))
        if not mw*.35<distance<mw*2.6 or at[1]>my+mh*.3:continue
        points=np.column_stack((xx,yy)).astype(float)
        cov=np.cov(points.T);values,vectors=np.linalg.eigh(cov)
        elongation=float(values[-1]/max(values[0],.2))
        if elongation<1.5:continue
        vector=vectors[:,-1];angle=-math.degrees(math.atan2(float(vector[1]),float(vector[0])))
        candidates.append({'id':i,'bbox':[x,y,x+bw,y+bh],'center':at.tolist(),'area':size,
                           'angle':angle,'elongation':elongation,
                           'stroke_pixels':[[int(px),int(py)] for px,py in zip(xx,yy)],
                           'contrast':float(contrast[mask].mean())})
    pairs=[]
    for i,a in enumerate(candidates):
        for b in candidates[i+1:]:
            pa=np.array(a['center']);pb=np.array(b['center']);axis=pb-pa
            length=float(np.linalg.norm(axis))
            if not mw*.5<length<mw*1.8:continue
            projection=float(np.dot(np.array([mx,my])-pa,axis)/max(length**2,1))
            delta=np.array([mx,my])-pa
            perpendicular=abs(float(axis[0]*delta[1]-axis[1]*delta[0]))/length
            if not -.25<projection<1.25 or not length*.25<perpendicular<length*1.1:continue
            ratio=min(a['area'],b['area'])/max(a['area'],b['area'])
            direction=abs((a['angle']-b['angle']+90)%180-90)
            if ratio<.15 or direction>60:continue
            midpoint=(pa+pb)/2
            if midpoint[1]>=my:continue
            symmetry=1-abs(projection-.5)
            score=symmetry+ratio*.5+(a['contrast']+b['contrast'])*2-direction/180
            pairs.append((score,a,b))
    result={**empty,'mouth_candidate':{k:v for k,v in mouth.items() if k!='label'},'candidates':candidates}
    if pairs:
        score,a,b=max(pairs,key=lambda p:p[0])
        result['eye_pair']=sorted([a,b],key=lambda item:item['center'][0])
        result['pair_score']=score
    return result


def _landmark(mask,offset=(0,0),number=0):
    yy,xx=np.nonzero(mask);ox,oy=offset
    points=np.column_stack((xx,yy)).astype(float)
    cov=np.cov(points.T) if len(points)>2 else np.eye(2)
    values,vectors=np.linalg.eigh(cov);vector=vectors[:,-1]
    return {'id':number,'bbox':[int(xx.min()+ox),int(yy.min()+oy),int(xx.max()+ox+1),int(yy.max()+oy+1)],
            'center':[float(xx.mean()+ox),float(yy.mean()+oy)],'area':len(xx),
            'angle':-math.degrees(math.atan2(float(vector[1]),float(vector[0]))),
            'elongation':float(values[-1]/max(.2,values[0])),
            'stroke_pixels':[[int(x+ox),int(y+oy)] for x,y in zip(xx,yy)]}


def _detect_portrait(target,foreground):
    """Conservative eye-first fallback, independent of any reference coordinates.

    A light warm connected region supplies face evidence, not a face claim.
    Paired local color/dark components must also have skin-like surroundings,
    similar scale and a separate small mouth below. Hair alone is insufficient.
    """
    h,w=foreground.shape;rgb=np.asarray(target,np.float32)
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    r,g,b=rgb[:,:,0],rgb[:,:,1],rgb[:,:,2]
    skin=foreground&(gray>.60)&(hsv[:,:,1]<.40)&(r>=g-.015)&(g>=b-.025)&((r-b)>.025)
    kernel=max(1,round(min(h,w)/250))|1
    cleaned=cv2.morphologyEx(skin.astype(np.uint8),cv2.MORPH_OPEN,np.ones((kernel,kernel),np.uint8))
    cleaned=cv2.morphologyEx(cleaned,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    count,labels,stats,_=cv2.connectedComponentsWithStats(cleaned)
    faces=[];minimum=max(35,int(foreground.sum()*.001))
    for i in sorted(range(1,count),key=lambda j:-int(stats[j,4]))[:16]:
        x,y,bw,bh,area=map(int,stats[i])
        if area<minimum or min(bw,bh)<10 or not .42<bw/max(1,bh)<2.2:continue
        local=labels[y:y+bh,x:x+bw]==i
        yy,xx=np.nonzero(local);hull=np.zeros(local.shape,np.uint8)
        cv2.fillConvexPoly(hull,cv2.convexHull(np.column_stack((xx,yy)).astype(np.int32)),1)
        inset=cv2.erode(hull,np.ones((3,3),np.uint8))>0
        if int(inset.sum())<35:continue
        sample=rgb[y:y+bh,x:x+bw];luma=gray[y:y+bh,x:x+bw]
        color=np.median(sample[local],axis=0);level=float(np.median(luma[local]))
        # Differences from the surrounding skin include colored irises, not
        # just black strokes. Region clipping prevents most boundary hair.
        different=np.linalg.norm(sample-color,axis=2)>.15
        unclosed=inset&different&(luma<level-.08)&foreground[y:y+bh,x:x+bw]
        raw=cv2.morphologyEx(unclosed.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        n,parts,boxes,_=cv2.connectedComponentsWithStats(raw)
        components=[]
        for j in range(1,n):
            cx,cy,cw,ch,size=map(int,boxes[j])
            if size<3 or cw>bw*.50 or ch>bh*.42 or size>area*.20:continue
            component=parts==j
            halo=cv2.dilate(component.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)&~component&hull.astype(bool)
            support=float(local[halo].mean()) if halo.any() else 0.
            if support<.35:continue
            mark=_landmark(component,(x,y),j)
            mark['skin_halo_support']=support;mark['contrast']=float(level-luma[component].mean())
            mark['mean_rgb']=sample[component].mean(axis=0).tolist()
            components.append(mark)
        # White sclera/highlight islands can remain disconnected even when a
        # black eye outline touches the hair. Seed the whole adjacent eye ink
        # from those islands instead of rejecting a connected hair/eye blob.
        shsv=hsv[y:y+bh,x:x+bw]
        white=inset&(luma>.85)&(shsv[:,:,1]<.16)
        wn,wl,ws,_=cv2.connectedComponentsWithStats(white.astype(np.uint8))
        for j in range(1,wn):
            wx,wy,ww,wh,size=map(int,ws[j])
            if size<max(8,area*.012) or ww>bw*.4 or wh>bh*.40 or wh<bh*.07:continue
            seed=wl==j;radius=max(2,round(min(ww,wh)*.45))
            near=cv2.dilate(seed.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1)))>0
            pigment=near&(luma<.60)&hull.astype(bool)
            if int(pigment.sum())<size*.12:continue
            mark=_landmark(pigment,(x,y),n+j)
            mark['sclera_seed']=True;mark['skin_halo_support']=.8
            mark['contrast']=float(level-luma[pigment].mean())
            mark['mean_rgb']=sample[pigment].mean(axis=0).tolist()
            components.append(mark)
        for ai,first in enumerate(components):
            for bmark in components[ai+1:]:
                a,bmark=sorted([first,bmark],key=lambda e:e['center'][0])
                pa,pb=np.asarray(a['center']),np.asarray(bmark['center']);gap=pb[0]-pa[0]
                if not bw*.25<gap<bw*.82 or abs(pa[1]-pb[1])>gap*.25:continue
                mid=(pa+pb)/2
                if not y+bh*.12<mid[1]<y+bh*.72 or abs(mid[0]-(x+bw/2))>bw*.23:continue
                if min(a['area'],bmark['area'])/max(a['area'],bmark['area'])<.28:continue
                aw,ah=a['bbox'][2]-a['bbox'][0],a['bbox'][3]-a['bbox'][1]
                bw2,bh2=bmark['bbox'][2]-bmark['bbox'][0],bmark['bbox'][3]-bmark['bbox'][1]
                if max(aw,bw2)>gap*.70 or min(ah,bh2)/max(ah,bh2)<.32:continue
                # A separate mouth is mandatory; symmetric bangs, pockets and
                # buttons without this third feature must not become eyes.
                mouths=[]
                for m in components:
                    if m['id'] in (a['id'],bmark['id']):continue
                    if m.get('sclera_seed'):continue
                    mx,my=m['center'];mw=m['bbox'][2]-m['bbox'][0];mh=m['bbox'][3]-m['bbox'][1]
                    if mw<mh*1.05:continue  # a narrow vertical nose is not a mouth
                    if not gap*.25<my-mid[1]<gap*1.2 or abs(mx-mid[0])>gap*.30:continue
                    if mw>gap*.85 or mh>gap*.85 or m['area']>max(min(a['area'],bmark['area'])*1.8,gap*gap*.4):continue
                    if m['skin_halo_support']<.5:continue
                    mouths.append(m)
                # At some scales a narrow skin bridge joins face, neck and
                # clothing. Global component filtering then rejects a valid
                # mouth together with the clothing. Inspect only the region
                # below a supported eye pair; never infer a mouth from a nose
                # or from the eye pair alone (R00, original heuristic).
                if not mouths and a.get('sclera_seed') and bmark.get('sclera_seed'):
                    rx0=max(0,int(mid[0]-gap*.5)-x);rx1=min(bw,int(mid[0]+gap*.5)+1-x)
                    ry0=max(0,int(mid[1]+gap*.30)-y);ry1=min(bh,int(mid[1]+gap*1.3)+1-y)
                    warm_pigment=(sample[:,:,0]-sample[:,:,1]>.08)&(sample[:,:,0]-sample[:,:,2]>.08)
                    region=np.zeros(raw.shape,np.uint8);region[ry0:ry1,rx0:rx1]=(raw&warm_pigment)[ry0:ry1,rx0:rx1]
                    mn,ml,ms,_=cv2.connectedComponentsWithStats(region)
                    for mi in range(1,mn):
                        cx,cy,cw,ch,size=map(int,ms[mi])
                        if size<max(6,gap*gap*.035) or cw<ch*.75 or cw>gap*.85 or ch>gap*.85:continue
                        if size>max(min(a['area'],bmark['area'])*1.8,gap*gap*.4):continue
                        component=ml==mi;yy2,xx2=np.nonzero(component);mx,my=x+xx2.mean(),y+yy2.mean()
                        if not gap*.25<my-mid[1]<gap*1.2 or abs(mx-mid[0])>gap*.30:continue
                        halo=cv2.dilate(component.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)&~component&hull.astype(bool)
                        support=float(local[halo].mean()) if halo.any() else 0.
                        if support<.55:continue
                        # Recover the lip boundary around a warm mouth seed
                        # without the 3px close that joined it to the collar.
                        bounded=np.zeros(raw.shape,np.uint8);bounded[ry0:ry1,rx0:rx1]=unclosed[ry0:ry1,rx0:rx1]
                        gn,gl,gs,_=cv2.connectedComponentsWithStats(bounded)
                        overlap=[(int(((gl==gi)&component).sum()),gi) for gi in range(1,gn)]
                        if overlap:
                            hits,gi=max(overlap);gx,gy,gw,gh,garea=map(int,gs[gi])
                            if hits>=size*.5 and gx>rx0 and gy>ry0 and gx+gw<rx1 and gy+gh<ry1 and gw<=gap*.85 and gh<=gap*.85 and gw>=gh*.75:
                                component=gl==gi
                        mark=_landmark(component,(x,y),-(mi+1));mark['skin_halo_support']=support
                        mark['mean_rgb']=sample[component].mean(axis=0).tolist();mark['contrast']=float(level-luma[component].mean())
                        mark['eye_conditioned_roi']=True;mouths.append(mark)
                if not mouths:continue
                mouth=min(mouths,key=lambda m:abs(m['center'][0]-mid[0])/gap+abs((m['center'][1]-mid[1])/gap-.6))
                area_ratio=min(a['area'],bmark['area'])/max(a['area'],bmark['area'])
                color_similarity=max(0,1-float(np.linalg.norm(np.array(a['mean_rgb'])-bmark['mean_rgb'])))
                # The hard pair gate already rejects a steep eye axis. A
                # modest head tilt inside that gate must not erase nearly
                # the whole alignment score after one-pixel resampling.
                alignment=max(0,1-abs(pa[1]-pb[1])/(gap*.5))
                support=min(a['skin_halo_support'],bmark['skin_halo_support'])
                score=.25*area_ratio+.20*color_similarity+.20*alignment+.20*support+.15*mouth['skin_halo_support']
                if score<.73:continue
                faces.append({'method':'pale-face paired eye components and small mouth','eye_pair':[a,bmark],
                              'mouth_candidate':mouth,'confidence':float(score),'pair_score':float(score),
                              'face_bbox':[x,y,x+bw,y+bh],'candidates':components})
    return max(faces,key=lambda f:f['confidence']) if faces else None


def detect_focus(target,foreground):
    """Compatible landmarks plus explicit detection/uncertainty metadata."""
    portrait=_detect_portrait(target,foreground)
    if portrait:
        return {**portrait,'status':'detected','review_required':True,'is_general_face_detector':False,
                'confidence_basis':'uncalibrated geometric heuristic','failure_reason':None}
    classic=_detect_cartoon(target,foreground)
    if len(classic['eye_pair'])==2:
        return {**classic,'status':'detected','confidence':min(.9,.65+classic.get('pair_score',0)*.05),
                'confidence_basis':'uncalibrated geometric heuristic','failure_reason':None}
    # A dark blob alone is insufficient evidence for a mouth; return no usable
    # landmarks rather than directing a scaffold at an uncertain hair patch.
    return {'method':'cartoon and pale-face component heuristics','status':'not_detected','confidence':0.,
            'confidence_basis':'uncalibrated geometric heuristic','failure_reason':'no supported eye pair and mouth geometry',
            'review_required':True,'is_general_face_detector':False,'eye_pair':[],'candidates':[]}


def focus_masks(focus,shape):
    """Small reviewable ROIs around detected strokes; no source recoloring."""
    masks=[]
    for eye in focus.get('eye_pair',[]):
        mask=np.zeros(shape,np.uint8);x0,y0,x1,y1=eye['bbox']
        pad=max(1,round(shape[1]*.002))
        mask[max(0,y0-pad):min(shape[0],y1+pad),max(0,x0-pad):min(shape[1],x1+pad)]=1
        masks.append(mask.astype(bool))
    return masks
