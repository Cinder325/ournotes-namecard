"""R00/R09/R42: whole-word colour masses rather than isolated contour marks.

Player videos inform the large same-colour hair regions, not their layouts.
Masks and the structure tensor are search descriptors only. Exported artwork
uses complete original words at owned, measured sizes without recolouring.
"""
import heapq
import math

import cv2
import numpy as np

from .assets import validate_stock
from .limits import SizeLimits
from .render import Renderer
from .subject import fill_holes
from .portrait_palette import pigment_family
from .region_flow import crown_geodesic_flow,boundary_hair_flow
from .semantic_hair_flow import source_semantic_hair_flow


def observed_hair_region(source,eyes,*,preserve_accessories=False,min_saturation=.13):
    h,w=source.shape[:2];centers=np.array([e['center'] for e in eyes],float)
    mid=centers.mean(0);gap=float(np.linalg.norm(centers[0]-centers[1]))
    yy,xx=np.indices((h,w));hsv=cv2.cvtColor(source,cv2.COLOR_RGB2HSV)
    hue,sat,value=np.moveaxis(hsv,2,0)
    seed=(abs(xx-mid[0])<gap*.95)&(yy>mid[1]-gap*1.8)&(yy<mid[1]-gap*.45)&(sat>min_saturation)&(value>.2)
    if int(seed.sum())<40:raise ValueError('No supported chromatic hair seed above the eyes')
    bins=np.floor(hue[seed]/10).astype(int)%36
    histogram=np.bincount(bins,weights=sat[seed],minlength=36)
    principal=int(histogram.argmax());at=principal*10+5
    dh=abs(hue-at);dh=np.minimum(dh,360-dh)
    mask=(dh<30)&(sat>min(.10,min_saturation*.77))&(value>.20)&(abs(xx-mid[0])<gap*2.8)
    mask&=yy<mid[1]+gap*4.2
    if 280<at<350:
        # Pale pink skin can wrap through hue zero and connect to pink hair.
        # The supported pink/purple seed has blue above green; warm skin does
        # not. Keep its face/neck pixels out before closing small hair gaps.
        mask&=source[:,:,2]>source[:,:,1]+.005
    mask=cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask)
    choices=sorted([i for i in range(1,n) if ((labels==i)&seed).any()],key=lambda i:-stats[i,4])
    if not choices:raise ValueError('Hair seed has no connected source region')
    chosen=choices[0];region=labels==chosen
    holes=fill_holes(region)&~region
    count,hole_labels,hole_stats,hole_centers=cv2.connectedComponentsWithStats(holes.astype(np.uint8))
    filled=0;accessory_holes=0
    for i in range(1,count):
        # An enclosed face is intentional negative space, not a hole in hair.
        if hole_stats[i,4]<=gap*gap*.06 or hole_centers[i,1]<mid[1]-gap*.25:
            hole=hole_labels==i;foreign=hole&(dh>45)&(sat>.15)&(value<.8)
            if preserve_accessories and hole_centers[i,1]>mid[1]+gap*.35 and abs(hole_centers[i,0]-mid[0])>gap*.55 and int(foreign.sum())>int(hole.sum())*.2:
                accessory_holes+=1;continue
            region|=hole_labels==i;filled+=int(hole_stats[i,4])
    colour=np.median(source[(labels==chosen)&seed],axis=0)
    return region,colour,{'source_hue_bin_center':at,'source_pixels':int(region.sum()),
        'seed_pixels':int(seed.sum()),'filled_small_or_crown_holes':filled,
        'large_face_holes_retained':True,'chromatic_accessory_holes_retained':accessory_holes,
        'is_general_hair_segmenter':False,'source_rgb_modified':False}


def observed_clothing_region(source,eyes,hair):
    """Bounded chromatic garment proposal; preserve large skin/hand openings.

    This is an offline proposal, not a general clothing or hand recognizer.
    In particular, a coloured sleeve stripe is not merged into the main coat.
    """
    h,w=source.shape[:2];centers=np.array([e['center'] for e in eyes],float)
    mid=centers.mean(0);gap=float(np.linalg.norm(centers[0]-centers[1]))
    yy,xx=np.indices((h,w));hue,sat,value=np.moveaxis(cv2.cvtColor(source,cv2.COLOR_RGB2HSV),2,0)
    bounded=(yy>mid[1]+gap*1.4)&(abs(xx-mid[0])<gap*3.4)&~hair
    seed=bounded&(yy>mid[1]+gap*2.1)&(sat>.13)&(value>.12)
    if int(seed.sum())<40:raise ValueError('No supported chromatic garment below the head')
    histogram=np.bincount((hue[seed]/10).astype(int)%36,weights=sat[seed],minlength=36)
    at=int(histogram.argmax())*10+5;dh=abs(hue-at);dh=np.minimum(dh,360-dh)
    mask=bounded&(dh<27)&(sat>.13)&(value>.10)
    mask=cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask)
    chosen=[i for i in range(1,n) if stats[i,4]>gap*gap*.08 and ((labels==i)&seed).any()]
    region=np.isin(labels,chosen);original=region.copy()
    if not region.any():raise ValueError('No bounded garment component connects to the lower-body seed')
    holes=fill_holes(region)&~region
    n,holes,stats,_=cv2.connectedComponentsWithStats(holes.astype(np.uint8));filled=0
    for i in range(1,n):
        if stats[i,4]<gap*gap*.04:region|=holes==i;filled+=int(stats[i,4])
    colour=np.median(source[original&seed],axis=0)
    return region,colour,{'source_hue_bin_center':at,'source_pixels':int(region.sum()),
        'connected_panels':len(chosen),'filled_small_holes':filled,'large_skin_openings_retained':True,
        'is_general_clothing_or_hand_segmenter':False,'source_rgb_modified':False}


def _lock_ends(poses,w,h):
    center = np.array([[p['x']*w,p['y']*h] for p in poses])
    theta = -np.radians([p['angle'] for p in poses])
    unit = np.column_stack((np.cos(theta),np.sin(theta)))
    reach = np.array([p['width']*w*.5 for p in poses])[:,None]
    return center[:,None,:]+np.array([-1.,1.])[None,:,None]*(reach*unit)[:,None,:],unit


def _lock_links(ends,unit,ref,direction,free,radius):
    """Reward only end-to-end continuations across supported hair."""
    delta = ends[:,:,None,:]-ref
    dist = np.sum(delta**2,axis=3)
    alignment = unit@direction
    # Parallel axes join opposite ends. Reversed lettering joins like ends.
    same = np.eye(2,dtype=bool)[None,:,:]
    dist[same==(alignment[:,None,None]>0)] = np.inf
    near = dist.min(axis=(1,2))
    bonus = np.zeros(len(unit))
    ids = np.flatnonzero((near<radius**2)&(abs(alignment)>.88))
    if len(ids):
        i,j = np.divmod(dist[ids].reshape(-1,4).argmin(1),2)
        line = np.rint(np.linspace(ends[ids,i],ref[j],int(np.ceil(radius))+1)).astype(int)
        y,x = line[:,:,1],line[:,:,0]
        h,w = free.shape
        safe = ((x>=0)&(y>=0)&(x<w)&(y<h)&free[y.clip(0,h-1),x.clip(0,w-1)]).all(0)
        bonus[ids] = safe*(1-near[ids]/radius**2)*abs(alignment[ids])**4
    return bonus


def pack_region_words(assets,source,region,colour,sizes,base=(),protected=None,budget=100,*,suffix_layers=(),component_role='hair',flow_blur=0.,flow_guide='source_tensor',region_importance=None,feature_poses=(),palette_keys=None,tone_target=None,flow_eyes=None,sample_step=6,cell_limit=10,pool_limit=1800,size_factors=(1.,1.35,1.8),distance_slack=8.,merit_floor=None,uid_prefix=None,max_outside_ratio=.04,protect_ink_only=False,halo_penalty=0.,min_gain=1.,strict_guard=False,link_locks=False):
    if type(budget) is not int or not 0<=budget or len(base)+len(suffix_layers)+budget>200:raise ValueError('All native words, covers and base objects share the 200 layer cap')
    if not component_role.isidentifier() or not 0<=flow_blur<=8:raise ValueError('A region role and bounded flow smoothing are required')
    if flow_guide not in ('source_tensor','geodesic','boundary','semantic','fabric','locks'):raise ValueError('Unknown region flow guide')
    if not np.any(region):raise ValueError('The observed region is empty')
    h,w=region.shape;renderer=Renderer(assets,w,h);limits=SizeLimits(assets,sizes)
    prefix=renderer.render(base);actual=prefix.copy();transmission=np.ones((h,w),np.float32)
    for pose in suffix_layers:
        renderer.paint(actual,pose)
        raster=renderer.raster(pose)
        if raster:
            (x,y,r,b),rgba=raster;transmission[y:b,x:r]*=1-rgba[:,:,3]
    protected=np.zeros((h,w),bool) if protected is None else protected
    source_hsv=cv2.cvtColor(np.array(colour,np.float32).reshape(1,1,3),cv2.COLOR_RGB2HSV)[0,0]
    family=int(pigment_family(np.array(colour,np.float32).reshape(1,1,3))[0][0,0])
    keys=[]
    for k,a in assets.items():
        if not a.text:continue
        hsv=cv2.cvtColor(a.color.reshape(1,1,3).astype(np.float32),cv2.COLOR_RGB2HSV)[0,0]
        dh=abs(float(hsv[0]-source_hsv[0]));dh=min(dh,360-dh)
        actual_family=int(pigment_family(a.color.reshape(1,1,3).astype(np.float32))[0][0,0])
        if dh<35 and hsv[1]>.1 and hsv[2]>=source_hsv[2]*.65 and actual_family==family:keys.append((dh,k))
    keys=[k for _,k in sorted(keys)[:2]]
    if palette_keys is not None:
        keys=list(dict.fromkeys(palette_keys))
        if not 1<=len(keys)<=6 or any(k not in assets or not assets[k].text for k in keys):raise ValueError('Bounded owned native text palette required')
    if not keys:raise ValueError('No owned native word in the source region colour family')
    if tone_target is not None:
        tone_target=np.asarray(tone_target,np.float32)
        if tone_target.shape!=source.shape or not np.isfinite(tone_target).all() or np.any(tone_target<0) or np.any(tone_target>1):raise ValueError('Aligned normalized tonal analysis target required')
    gray=cv2.cvtColor(source,cv2.COLOR_RGB2GRAY)
    if flow_blur:gray=cv2.GaussianBlur(gray,(0,0),flow_blur)
    gx=cv2.Sobel(gray,cv2.CV_32F,1,0);gy=cv2.Sobel(gray,cv2.CV_32F,0,1)
    jxx=cv2.GaussianBlur(gx*gx,(0,0),4);jxy=cv2.GaussianBlur(gx*gy,(0,0),4);jyy=cv2.GaussianBlur(gy*gy,(0,0),4)
    flow=.5*np.arctan2(2*jxy,jxx-jyy)+np.pi/2
    coherence=np.sqrt((jxx-jyy)**2+4*jxy*jxy)/np.maximum(jxx+jyy,1e-8)
    flow_report={'route':'source_tensor'}
    if flow_guide in ('geodesic','boundary','fabric'):
        guided,stable,flow_report=(crown_geodesic_flow if flow_guide=='geodesic' else boundary_hair_flow)(region)
        flow=np.where(stable,guided,flow);coherence=np.where(stable,1.,coherence)
    if flow_guide=='locks':
        # Double angles keep both directions of the same strand equivalent.
        # Interior contrast follows painted streaks, weak edges borrow the rim.
        rim,stable,flow_report=boundary_hair_flow(region)
        flow_report=dict(flow_report,route='locks')
        strength=np.where(stable,np.clip(1.3*coherence-.24,0.,1.),1.)
        field=strength*np.exp(2j*flow)+(1.-strength)*np.exp(2j*rim)
        if link_locks:
            # Smooth axes modulo 180 degrees, ignoring non-hair pixels.
            # Retain local turns at boundaries of a parting.
            vectors = np.float32(np.dstack((field.real,field.imag)))*region[:,:,None]
            smooth = cv2.GaussianBlur(vectors,(0,0),7.)
            field += 1.4*(smooth[:,:,0]+1j*smooth[:,:,1])
        flow=.5*np.angle(field)
        coherence=np.where(stable,1.,coherence)
    if flow_guide=='semantic':
        if flow_eyes is None:raise ValueError('Two source eye centres required for semantic hair flow')
        guided,stable,flow_report=source_semantic_hair_flow(source,region,flow_eyes)
        flow=np.where(stable,guided,flow);coherence=np.where(stable,1.,coherence)
    distance=cv2.distanceTransform((region|(transmission<.001)).astype(np.uint8),cv2.DIST_L2,3)
    if region_importance is not None:
        region_importance=np.asarray(region_importance,np.float32)
        if region_importance.shape!=(h,w) or not np.isfinite(region_importance).all() or np.any(region_importance<0):raise ValueError('Aligned finite nonnegative region importance required')
    weight=np.where(region,1.,-5.).astype(np.float32)
    if region_importance is not None:weight*=region_importance
    def mass(rgb):return np.clip(np.ptp(rgb,axis=2)/.4,0,1)
    def merit(rgb,box):
        if tone_target is None:return mass(rgb)
        l,t,r,b=box
        # A palette target ranks complete original sprites; it is never an
        # output texture or an instruction to recolour a game asset.
        score=1-8*((rgb-tone_target[t:b,l:r])**2).sum(2)
        if merit_floor is not None:score=np.maximum(merit_floor,score)
        return mass(rgb)*score
    def halo_cost(old,rgba,box,local_t):
        if halo_penalty<=0.:return 0.
        l,t,r,b=box;alpha=rgba[:,:,3]
        is_halo=(alpha>.45)&(rgba[:,:,:3].min(2)>.82*alpha)
        already_colored=region[t:b,l:r]&(mass(old)>.25)
        if not np.any(is_halo&already_colored):return 0.
        return float(((is_halo&already_colored)*local_t*np.maximum(0.,weight[t:b,l:r])).sum())*float(halo_penalty)
    candidates=[];seen=set();raw_count=0
    def consider(pose):
        nonlocal raw_count
        key=pose['asset_key'];x=pose['x']*w;y=pose['y']*h;width=pose['width'];angle=pose['angle']
        signature=(key,round(x,3),round(y,3),round(width,5),round(angle,3))
        if signature in seen:return
        seen.add(signature);raw_count+=1;raster=renderer.raster(pose)
        if raster is None:return
        (l,t,r,b),rgba=raster;local_t=transmission[t:b,l:r]
        ink=mass(rgba[:,:,:3]+1-rgba[:,:,3:4])*local_t>.25
        inside=int((ink&region[t:b,l:r]).sum());outside=int((ink&~region[t:b,l:r]).sum())
        if inside<8 or outside>max(3,inside*max_outside_ratio):return
        threshold = 1.e-7 if strict_guard else .001
        hit_mask = ink if protect_ink_only else (rgba[:,:,3]*local_t>threshold)
        if np.any(protected[t:b,l:r]&hit_mask):return
        old=actual[t:b,l:r];pre=prefix[t:b,l:r]
        new_pre=rgba[:,:,:3]+pre*(1-rgba[:,:,3:4])
        new=old+(new_pre-pre)*local_t[:,:,None]
        gain=float(((merit(new,(l,t,r,b))-merit(old,(l,t,r,b)))*weight[t:b,l:r]).sum())-halo_cost(old,rgba,(l,t,r,b),local_t)
        if gain>min_gain:candidates.append((gain,pose,(l,t,r,b)))
    yy,xx=np.nonzero(region)
    for y in range(int(yy.min()),int(yy.max())+1,sample_step):
        for x in range(int(xx.min()),int(xx.max())+1,sample_step):
            if not region[y,x]:continue
            angle=-math.degrees(float(flow[y,x])) if coherence[y,x]>.22 else 90.
            angle_step=5 if flow_guide in ('boundary','semantic','locks') else 15
            angle=((round(angle/angle_step)*angle_step+90)%180)-90
            sem_deltas=(-6.,0.,6.) if halo_penalty>0. else (-12.,0.,12.)
            angles=(0.,float(np.clip(angle,-67.5,67.5))) if flow_guide=='fabric' else tuple(
                angle+delta for delta in (sem_deltas if flow_guide=='semantic' else ((0.,) if flow_guide in ('geodesic','boundary','locks') else (-15.,0.,15.))))
            for key in keys:
                a=assets[key];aspect=a.rgba.shape[0]/a.rgba.shape[1]
                for factor in size_factors:
                    width=limits.minimum(key)*factor
                    if width>1 or width*w*aspect>distance[y,x]*2+distance_slack:continue
                    for direction in angles:
                        pose=dict(asset_key=key,x=x/w,y=y/h,width=width,angle=direction)
                        consider(pose)
    for pose in feature_poses:
        values=np.array([pose[k] for k in ('x','y','width','angle')],float)
        if pose['asset_key'] not in keys or not np.isfinite(values).all() or not 0<=values[0]<=1 or not 0<=values[1]<=1 or not limits.minimum(pose['asset_key'])<=values[2]<=1:raise ValueError('Feature pose must be a whole supported native word in the region palette')
        consider(pose)
    pool=[];cells={}
    for gain,pose,box in sorted(candidates,key=lambda p:-p[0]):
        cell=(round(pose['x']*w/15),round(pose['y']*h/15))
        if cells.get(cell,0)>=cell_limit:continue
        cells[cell]=cells.get(cell,0)+1;pool.append((gain,pose,box))
        if len(pool)>=pool_limit:break
    bonus = np.zeros(len(pool))
    if link_locks and pool:
        free = region & ~protected
        ends,unit = _lock_ends([p for _,p,_ in pool],w,h)
        for p in base:
            if p.get('component_role')==component_role:
                ref,direction = _lock_ends([p],w,h)
                bonus = np.maximum(bonus,_lock_links(ends,unit,ref[0],direction[0],free,.016*w))
    link_gain = 1.55
    heap=[(-gain*(1+link_gain*bonus[i]),i,0) for i,(gain,_,_) in enumerate(pool)];heapq.heapify(heap)
    active=np.ones(len(pool),bool);versions=np.zeros(len(pool),np.int32);layers=[];trace=[]
    def evaluate(i):
        _,pose,box=pool[i];(l,t,r,b),rgba=renderer.raster(pose)
        old=actual[t:b,l:r];pre=prefix[t:b,l:r]
        new_pre=rgba[:,:,:3]+pre*(1-rgba[:,:,3:4])
        local_t=transmission[t:b,l:r]
        new=old+(new_pre-pre)*local_t[:,:,None]
        gain=float(((merit(new,(l,t,r,b))-merit(old,(l,t,r,b)))*weight[t:b,l:r]).sum())-halo_cost(old,rgba,box,local_t)
        return gain,new,new_pre
    used={k:sum(p['asset_key']==k for p in (*base,*suffix_layers)) for k in keys}
    while heap and len(layers)<budget:
        negative,i,version=heapq.heappop(heap)
        if not active[i] or version!=versions[i]:continue
        if negative>=-min_gain:break
        gain,new,new_pre=evaluate(i)
        if gain<=min_gain:active[i]=False;continue
        _,pose,(l,t,r,b)=pool[i];key=pose['asset_key'];capacity=assets[key].capacity
        if capacity is not None and used[key]>=capacity:active[i]=False;continue
        active[i]=False;used[key]+=1
        prefix_tag=uid_prefix or component_role.upper()
        layers.append(dict(pose,uid=f'{prefix_tag}{len(layers):03d}',purpose=f'whole_native_word_fills_observed_{component_role}_region',component_role=component_role))
        actual[t:b,l:r]=new;prefix[t:b,l:r]=new_pre;trace.append({'layers':len(layers),'gain':gain})
        if link_locks:
            links = _lock_links(ends,unit,ends[i],unit[i],free,.016*w)
            changed = links>bonus
            bonus = np.maximum(bonus,links)
        for j in np.flatnonzero(active):
            a,c,d,e=pool[j][2]
            if (a<r and d>l and c<b and e>t) or (link_locks and changed[j]):
                value,_,_=evaluate(j)
                versions[j]+=1
                heapq.heappush(heap,(-value*(1+link_gain*bonus[j]),int(j),int(versions[j])))
    full=[dict(p) for p in base]+layers+[dict(p) for p in suffix_layers]
    for z,p in enumerate(full):p['z']=z
    validate_stock(full,assets)
    replay=renderer.render(full)
    if not np.allclose(actual,replay,atol=2e-6,rtol=0):raise RuntimeError('Whole word packing differs from native replay')
    actual=replay
    coverage=float((mass(actual)[region]>.25).mean())
    return full,actual,{'hair_words':len(layers) if component_role=='hair' else 0,'region_words':len(layers),
        'component_role':component_role,'flow_blur':flow_blur,'palette_keys':keys,'raw_candidates':raw_count,
        'source_region_importance_requested':region_importance is not None,
        'explicit_original_palette_requested':palette_keys is not None,'source_tonal_target_requested':tone_target is not None,
        'pointed_feature_pose_candidates':len(feature_poses),
        'direction_field':flow_report,
        'fit_candidates':len(candidates),'pool':len(pool),'native_coloured_hair_coverage':coverage if component_role=='hair' else None,
        'native_coloured_region_coverage':coverage,
        'shared_suffix_layers':len(suffix_layers),
        'shared_suffix_paper_layers':sum(assets[p['asset_key']].kind=='background' and float(assets[p['asset_key']].color.mean())>.8 for p in suffix_layers),
        'whole_sources_only':True,'all_original_colours_retained':True,'trace':trace}
