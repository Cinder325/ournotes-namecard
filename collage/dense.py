"""R00/R01/R10: useful boundary refinements under the shared layer cap.

Every accepted single/bundle uses whole native materials and exact compositing.
Do not worsen foreground IoU or erase already retained enclosed negative space.
There is no duplicate/hidden-layer padding fallback when the floor is infeasible.
"""
import math,heapq
import cv2,numpy as np
from .primitives import rectangle_layers
from .refine import InsertionContext
from .assets import validate_stock


class SilhouetteRefiner:
    def __init__(self,planner):
        self.p=planner;self.uid=max([int(p['uid'][1:]) for p in planner.layers if p.get('uid','').startswith('D') and p['uid'][1:].isdigit()]+[0])
        black=planner.target.mean(axis=2)<.5
        self.foreground=~black if black.mean()>.5 else black
        self.holes=np.zeros(black.shape,bool)
        n,labels,stats,_=cv2.connectedComponentsWithStats((~self.foreground).astype(np.uint8))
        for j in range(1,n):
            x,y,w,h,area=map(int,stats[j])
            if x>0 and y>0 and x+w<planner.w and y+h<planner.h and area>=4:self.holes|=labels==j
        self.light=bool(black.mean()>.5)

    def mask(self,rgb):return (rgb.mean(axis=2)>.5)==self.light

    def baseline(self):
        actual=self.mask(self.p.canvas)
        self.intersection=int((actual&self.foreground).sum());self.union=int((actual|self.foreground).sum())

    def safe(self,box,before,after):
        x0,y0,x1,y1=box;wanted=self.foreground[y0:y1,x0:x1]
        a,b=self.mask(before),self.mask(after)
        region=getattr(self.p,'refinement_region',None)
        if region is not None:
            # Facial subplans spend refinement layers on geometry, not just
            # rearranging paper texture in the surrounding blank canvas.
            local=region[y0:y1,x0:x1]
            if int(((b!=wanted)&local).sum())>=int(((a!=wanted)&local).sum()):return False
        inter=self.intersection-int((a&wanted).sum())+int((b&wanted).sum())
        union=self.union-int((a|wanted).sum())+int((b|wanted).sum())
        if inter/max(1,union)+1e-12<self.intersection/max(1,self.union):return False
        holes=self.holes[y0:y1,x0:x1]
        return int((holes&b).sum())<=int((holes&a).sum())

    def anchors(self,expanded=False):
        p=self.p;error=np.mean((p.canvas-p.target)**2,axis=2)*p.weights
        local=cv2.GaussianBlur(error.astype(np.float32),(0,0),2)
        contours,_=cv2.findContours(self.foreground.astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
        rows=[]
        for contour in contours:
            points=contour[:,0];n=len(points)
            if n<5:continue
            for i in range(0,n,max(2,round(p.w*.008))):
                at=points[i].astype(float);x,y=map(int,at)
                if local[y,x]<(0.0001 if expanded else .002):continue
                span=min(max(2,round(p.w*.012)),max(2,n//4))
                tangent=points[(i+span)%n].astype(float)-points[(i-span)%n]
                norm=np.linalg.norm(tangent)
                if norm<1:continue
                rows.append((float(local[y,x]),at,tangent/norm))
        selected=[];counts={}
        for score,at,tangent in sorted(rows,key=lambda r:-r[0]):
            cell=(int(at[0]/p.w*8),int(at[1]/p.h*6))
            if counts.get(cell,0)>=3:continue
            counts[cell]=counts.get(cell,0)+1;selected.append((at,tangent))
            if len(selected)>=(84 if expanded else 42):break
        if expanded:
            # Within already-correct light regions, original paper texture can
            # still be improved. These are visible RGB refinements, not blank
            # or hidden padding; exact gain and reference-view visibility apply.
            white=(p.target.mean(axis=2)>.5)&(p.canvas.mean(axis=2)>.5)
            interior=cv2.erode(white.astype(np.uint8),np.ones((9,9),np.uint8))>0
            ranked=local*interior
            for _ in range(12):
                _,score,_,at=cv2.minMaxLoc(ranked)
                if score<=.0001:break
                selected.append((np.asarray(at,float),np.array([1.,0.])))
                cv2.circle(ranked,at,max(5,round(p.w*.025)),0,-1)
        return selected

    def run(self,minimum,maximum,progress=None):
        p=self.p
        if not 0<=minimum<=maximum<=200:raise ValueError('Invalid dense refinement budget')
        physical=type(p.renderer)(p.assets,816,459)
        visible={v['uid']:v['visible_fraction'] for v in physical.visibility(p.layers)}
        p.layers=[q for q in p.layers if visible[q['uid']]>1e-8];p.canvas=p.renderer.render(p.layers)
        expanded=False
        for step in range(2*(maximum-len(p.layers))+2):
            if len(p.layers)>=minimum:break
            if progress:progress(len(p.layers),p.objective(p.canvas))
            self.baseline();anchors=self.anchors(expanded)
            depths=sorted(set([0,len(p.layers)//2,len(p.layers)]))
            context=InsertionContext(p.renderer,p.layers,depths)
            choices=[];choice_number=0;best_gain=1e-8
            def remember(poses,depth,gain):
                nonlocal choice_number,best_gain
                choice_number+=1;heapq.heappush(choices,(gain,choice_number,poses,depth))
                if len(choices)>24:heapq.heappop(choices)
                if len(choices)>=24:best_gain=choices[0][0]
            for ai,(at,tangent) in enumerate(anchors):
                if progress and ai%8==0:progress(len(p.layers),p.objective(p.canvas))
                normal=np.array([-tangent[1],tangent[0]])
                angle=-math.degrees(math.atan2(float(tangent[1]),float(tangent[0])))
                for key in p.keys:
                    aspect=p.assets[key].rgba.shape[0]/p.assets[key].rgba.shape[1]
                    for factor in ((1.,1.1,1.3,1.8) if expanded else (1.,1.3,1.8)):
                        width=min(1,p.sizes.minimum(key)*factor);fullw=width*p.w;fullh=fullw*aspect
                        for sign in (-1,1):
                            for shift in (-.45,0,.45):
                                for pad in ((-.75,.5,1.75) if expanded else (.5,)):
                                    center=at+normal*sign*(fullh/2+pad)+tangent*fullw*shift
                                    pose={'asset_key':key,'x':float(center[0]/p.w),'y':float(center[1]/p.h),'width':width,'angle':angle}
                                    if not 0<=pose['x']<=1 or not 0<=pose['y']<=1:continue
                                    gain=p.gain(pose)
                                    if gain<=best_gain:continue
                                    raster=p.renderer.raster(pose)
                                    if not raster:continue
                                    box,rgba=raster;x0,y0,x1,y1=box;old=p.canvas[y0:y1,x0:x1]
                                    new=rgba[:,:,:3]+old*(1-rgba[:,:,3:4])
                                    if self.safe(box,old,new):remember([pose],len(p.layers),gain)
                    if expanded:
                        for rotation in (0.,30.,60.,90.,120.,150.):
                            pose={'asset_key':key,'x':float(at[0]/p.w),'y':float(at[1]/p.h),
                                  'width':p.sizes.minimum(key),'angle':rotation}
                            gain=p.gain(pose)
                            if gain<=best_gain:continue
                            raster=p.renderer.raster(pose)
                            if not raster:continue
                            box,rgba=raster;x0,y0,x1,y1=box;old=p.canvas[y0:y1,x0:x1]
                            new=rgba[:,:,:3]+old*(1-rgba[:,:,3:4])
                            if self.safe(box,old,new):remember([pose],len(p.layers),gain)
                    if len(p.layers)+3>maximum:continue
                    cover=next(k for k in p.keys if k!=key)
                    full=max(p.sizes.minimum(key),p.sizes.minimum(cover))+.002
                    for length,thickness in ((p.w*.032,1.5),(p.w*.05,2.5)):
                        full=max(full,length/p.w*1.1)
                        if full*1.07>1:continue
                        for side in (-1,1):
                            center=at+normal*side
                            poses=rectangle_layers(p.assets,key,cover,center,length,thickness,angle,full,(p.w,p.h))
                            if any(not 0<=q['x']<=1 or not 0<=q['y']<=1 for q in poses):continue
                            for depth in depths:
                                patch=context.bundle_patch(poses,depth)
                                if not patch:continue
                                box,after,_,_=patch;x0,y0,x1,y1=box;before=p.canvas[y0:y1,x0:x1];target=p.target[y0:y1,x0:x1]
                                gain=float((((before-target)**2-(after-target)**2)*p.weights[y0:y1,x0:x1,None]).sum()/p.scale)-3*p.penalty
                                if gain>best_gain and self.safe(box,before,after):remember(poses,depth,gain)
            best=None
            for gain,number,poses,depth in sorted(choices,reverse=True):
                for i,pose in enumerate(poses):pose['uid']=f'__candidate_{number}_{i}'
                trial=p.layers[:depth]+poses+p.layers[depth:]
                visible={v['uid']:v['visible_fraction'] for v in physical.visibility(trial)}
                filtered=[q for q in trial if visible[q['uid']]>1e-8]
                if len(filtered)<=len(p.layers):continue
                rendered=p.renderer.render(filtered)
                net=p.objective(p.canvas)-p.objective(rendered)-(len(filtered)-len(p.layers))*p.penalty
                if net>1e-8 and self.safe((0,0,p.w,p.h),p.canvas,rendered):
                    best=(filtered,rendered,net);break
            if best is None:
                if not expanded:expanded=True;continue
                break
            filtered,rendered,net=best
            for pose in filtered:
                if pose['uid'].startswith('__candidate_'):
                    self.uid+=1;pose.update(uid=f'D{self.uid:04d}',purpose='visible_boundary_budget_refinement')
            p.layers=filtered;p.canvas=rendered
            p.trace.append({'step':len(p.layers),'phase':'dense_boundary_refinement','gain':net,'objective':p.objective(p.canvas)})
        for i,pose in enumerate(p.layers):pose['z']=i
        validate_stock(p.layers,p.assets)
        return len(p.layers)>=minimum
