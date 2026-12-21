"""R00/R10: whole black and ruled-paper layers, optimized as a silhouette.

Constant rectangles are only a fast proposal model. Every accepted operation
is rescored and rendered with original RGBA, native aspect and measured sizes.
No synthetic white eraser, crop mask or uncounted covering layer is exported.
"""
import math
from collections import Counter
import cv2,numpy as np
from .render import Renderer
from .assets import validate_stock
from .limits import SizeLimits
from .primitives import choose_background_pair,rectangle_layers
from .refine import InsertionContext

def prepare_silhouette_target(target,mask=None,fit=None,*,detail=False):
    """Opt in to close-up analysis only for opaque sources or inferred masks.

    Leave detail off for original alpha artwork. Only opaque whole frames
    supply fit. Pass report.get('detail') to the planner for the same frame.
    """
    gray=cv2.cvtColor(np.ascontiguousarray(target,np.float32),cv2.COLOR_RGB2GRAY)
    selected=np.ones(gray.shape,bool) if mask is None else np.asarray(mask,bool)
    samples=np.uint8(np.clip(gray[selected]*255,0,255)).reshape(-1,1)
    if not samples.size:raise ValueError('Empty silhouette subject')
    threshold,_=cv2.threshold(samples,0,255,cv2.THRESH_BINARY|cv2.THRESH_OTSU)
    threshold=float(np.clip(threshold/255,.25,.8))
    # A colored portrait can have a very dark pupil mode: Otsu alone then
    # discards the whole medium-tone hairstyle. For tonal interpretation keep
    # that major mass, while existing two-tone video frames stay unchanged.
    binary_share=float(np.mean((samples<24)|(samples>239)))
    # Binary frames must not change interpretation when a caller supplies a
    # foreground mask instead of the full rectangular source (R00).
    if binary_share>=.9:threshold=.5
    if binary_share<.9:threshold=max(threshold,min(.8,float(np.quantile(samples,.65))/255))
    dark=(gray<=threshold)&selected
    padding=None
    # Only callers with an opaque WHOLE image may pass fit. Preserve a clear
    # binary frame's ground across contain-padding; do not invent white side
    # strips around a black video frame. This changes the interpreted target,
    # never the game canvas base or the real materials (R00/R13).
    if fit is not None:
        x,y=fit['offset'];sw,sh=fit['original_size'];ratio=fit['scale']
        cw,ch=round(sw*ratio),round(sh*ratio);content=gray[y:y+ch,x:x+cw]
        border=np.concatenate((content[0],content[-1],content[:,0],content[:,-1]))
        binary=float(np.mean((content<24/255)|(content>239/255)))>=.9
        if binary and float(np.mean(border<.5))>=.9:
            inside=np.zeros(gray.shape,bool);inside[y:y+ch,x:x+cw]=True
            dark[~inside]=True;padding={'method':'opaque binary source border extension','ground_rgb':[0,0,0],
                'content_rect':[x,y,cw,ch],'padded_pixels':int((~inside).sum())}
    if binary_share<.9:
        hsv=cv2.cvtColor(np.ascontiguousarray(target,np.float32),cv2.COLOR_RGB2HSV)
        hue,saturation,value=np.moveaxis(hsv,2,0)
        pale_warm=((hue<65)|(hue>350))&(saturation<.45)&(value>.78)&(gray>.70)
        # A tonal portrait is a deliberate mass interpretation: unify colored
        # hair/clothing rather than turning every mid-tone into a thin edge.
        chromatic=(saturation>.12)&(gray<.87)&~pale_warm
        dark|=chromatic&selected
    report={'method':'fixed midpoint for binary video; tonal mass interpretation for color',
            'threshold':threshold,'padding':padding,'faithful_color_mode':False}
    if detail and binary_share<.9 and padding is None and (chromatic&selected).sum()>.04*samples.size:
        from .silhouette_detail import interpret_color
        dark,extra=interpret_color(np.ascontiguousarray(target,np.float32),selected,dark,
                                   whole=fit is not None or mask is None)
        report.update(extra)
    return np.repeat((~dark)[:,:,None],3,axis=2).astype(np.float32),report


def silhouette_diagnostics(image,target):
    """Symmetric shape diagnostics; a large background cannot hide a lost limb.

    These are engineering measurements, not aesthetic or identity scores. The
    minority class is reported explicitly; either polarity may be foreground.
    """
    actual=np.mean(image,axis=2)<.5;wanted=np.mean(target,axis=2)<.5
    def iou(a,b):return float((a&b).sum()/max(1,(a|b).sum()))
    black=iou(actual,wanted);white=iou(~actual,~wanted)
    light_foreground=float(wanted.mean())>.5
    foreground=~wanted if light_foreground else wanted
    result=~actual if light_foreground else actual
    kernel=np.ones((3,3),np.uint8)
    edge=lambda m:cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_GRADIENT,kernel)>0
    a,b=edge(result),edge(foreground)
    radius=max(1,round(target.shape[1]*2/816))
    near=lambda e:cv2.dilate(e.astype(np.uint8),np.ones((radius*2+1,)*2,np.uint8))>0
    precision=float((a&near(b)).sum()/max(1,a.sum()));recall=float((b&near(a)).sum()/max(1,b.sum()))
    distance=cv2.distanceTransform(foreground.astype(np.uint8),cv2.DIST_L2,3)
    thin=foreground&(distance<=max(1.5,target.shape[1]*3/816))
    n,labels,stats,_=cv2.connectedComponentsWithStats((~foreground).astype(np.uint8))
    holes=[]
    for j in range(1,n):
        x,y,w,h,area=map(int,stats[j])
        if x==0 or y==0 or x+w==target.shape[1] or y+h==target.shape[0] or area<4:continue
        region=labels==j;retained=float((region&~result).sum()/area)
        holes.append({'area_px':area,'negative_space_retained':retained})
    return {'black_iou':black,'white_iou':white,'balanced_iou':(black+white)/2,
        'foreground_is_light':light_foreground,'foreground_polarity_method':'minority pixel class, not semantic subject detection',
        'foreground_iou':white if light_foreground else black,
        'boundary_f1':2*precision*recall/max(1e-9,precision+recall),'boundary_tolerance_px':radius,
        'thin_foreground_recall':float((thin&result).sum()/max(1,thin.sum())),
        'negative_space_holes':holes,'aesthetic_quality_verified':False}

class SilhouettePlanner:
    def __init__(self,assets,target,size_profile,base_strategy='auto',hole_priority=4.,stroke_proposals=False,*,detail=None):
        if base_strategy not in ('auto','white'):raise ValueError('Unknown silhouette base strategy')
        if not math.isfinite(hole_priority) or not 0<=hole_priority<=20:raise ValueError('Hole priority must be 0..20')
        if type(stroke_proposals) is not bool:raise ValueError('Stroke proposals must be boolean')
        self.stroke_proposals=stroke_proposals
        pair=choose_background_pair(assets)
        if not pair:raise ValueError('Owned calibrated black and paper backgrounds are required')
        self.assets={k:assets[k] for k in pair};self.keys=pair
        self.h,self.w=target.shape[:2];self.target=target.astype(np.float32)
        self.renderer=Renderer(self.assets,self.w,self.h);self.sizes=SizeLimits(self.assets,size_profile)
        self.canvas=self.renderer.blank();self.layers=[];self.trace=[];self.used=Counter()
        mask=np.mean(target,axis=2)<.5
        edge=cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))>0
        foreground=~mask if mask.mean()>.5 else mask
        distance=cv2.distanceTransform(foreground.astype(np.uint8),cv2.DIST_L2,3)
        thin=foreground&(distance<=max(1.5,self.w*3/816))
        self.weights=np.ones(mask.shape,np.float32)+edge*5+foreground+thin*3
        # An arm/body gap or an eye hole is often tiny compared with the mass.
        # Preserve these bounded negative spaces before a large fill closes
        # them. This is a target-derived weight, not a fabricated clipping mask.
        n,labels,stats,_=cv2.connectedComponentsWithStats((~foreground).astype(np.uint8))
        for j in range(1,n):
            x,y,bw,bh,area=map(int,stats[j])
            if x>0 and y>0 and x+bw<self.w and y+bh<self.h and 4<=area<=self.w*self.h*.05:
                self.weights[labels==j]+=hole_priority
        self.detail=detail
        if detail:
            from .silhouette_detail import feature_weights
            feature_weights(self.weights,detail)
        self.scale=float(self.weights.sum()*3)
        side=math.ceil(math.hypot(self.w,self.h))+4;self.transforms=[]
        for angle in range(0,180,10 if self.w>=384 else 15):
            m=cv2.getRotationMatrix2D((self.w/2,self.h/2),-angle,1)
            m[:,2]+=[side/2-self.w/2,side/2-self.h/2]
            self.transforms.append((angle,m,cv2.invertAffineTransform(m),side))
        self.colors={k:np.mean(a.rgba[:,:,:3],axis=(0,1)) for k,a in self.assets.items()}
        self.penalty=3e-7
        self.bundle_counter=0;self.uid_counter=0
        self.base_strategy=base_strategy;self.base_seeded=False;self.hole_priority=hole_priority
        # R13: the player's black-ground/white-figure example suggests painting
        # the dominant ground first. It is a REAL full black layer, counted in
        # stock/budget and redrawn by the ordinary white-base Renderer.
        if base_strategy=='auto' and mask.mean()>.5:
            p={'uid':'ground_black','z':0,'asset_key':self.keys[0],'x':.5,'y':.5,
               'width':1.,'angle':0.,'purpose':'counted_black_ground'}
            seeded=self.renderer.paint(self.canvas,p,inplace=False)
            if self.objective(seeded)+self.penalty<self.objective(self.canvas):
                self.layers=[p];self.canvas=seeded;self.base_seeded=True

    def objective(self,im):return float((((im-self.target)**2)*self.weights[:,:,None]).sum()/self.scale)

    def gain(self,p):
        if not 0<=p['x']<=1 or not 0<=p['y']<=1 or p['width']<self.sizes.minimum(p['asset_key']):return -math.inf
        raster=self.renderer.raster(p)
        if not raster:return -math.inf
        (x0,y0,x1,y1),rgba=raster;old=self.canvas[y0:y1,x0:x1]
        new=rgba[:,:,:3]+old*(1-rgba[:,:,3:4]);t=self.target[y0:y1,x0:x1]
        return float((((old-t)**2-(new-t)**2)*self.weights[y0:y1,x0:x1,None]).sum()/self.scale)-self.penalty

    def proposals(self):
        rows=[]
        for key,color in self.colors.items():
            delta=(((self.canvas-self.target)**2-(color-self.target)**2)*self.weights[:,:,None]).sum(axis=2).astype(np.float32)
            widths=sorted(set([max(self.sizes.minimum(key),v) for v in (.106,.14,.19,.26,.36,.50,.70,1.)]))
            # Local facial subplans can restrict proposals to nearby sheets;
            # a canvas-wide paper cover is wasteful for a small eye highlight.
            widths=[v for v in widths if v<=getattr(self,'proposal_width_ceiling',1.)]
            aspect=self.assets[key].rgba.shape[0]/self.assets[key].rgba.shape[1]
            for angle,m,inverse,side in self.transforms:
                rotated=cv2.warpAffine(delta,m,(side,side),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
                for width in widths:
                    kw=max(2,round(width*self.w));kh=max(2,round(kw*aspect))
                    if kw>side or kh>side:continue
                    sums=cv2.boxFilter(rotated,-1,(kw,kh),normalize=False,borderType=cv2.BORDER_CONSTANT)
                    # Search two separated maxima rather than queueing many
                    # nearly identical boxes around the largest black mass.
                    for _ in range(2):
                        _,score,_,at=cv2.minMaxLoc(sums)
                        if score<=0:break
                        x,y=inverse@np.array([at[0],at[1],1.])
                        cv2.circle(sums,at,max(3,min(kw,kh)//3),-1e9,-1)
                        if 0<=x<self.w and 0<=y<self.h:
                            rows.append((score,{'asset_key':key,'x':float(x/self.w),'y':float(y/self.h),
                                'width':float(width),'angle':float(angle)}))
        # Paper's constant-color proposal is intentionally optimistic about
        # its rules. Keep independent black candidates so those optimistic
        # paper scores cannot monopolize the exact-art shortlist.
        ordered=sorted(rows,key=lambda r:-r[0]);selected=[]
        for key in self.keys:selected.extend(p for _,p in [r for r in ordered if r[1]['asset_key']==key][:24])
        return selected

    def run(self,budget=200,progress=None,minimum_layers=0):
        if type(budget) is not int or not 1<=budget<=200 or len(self.layers)>budget:raise ValueError('Shared game layer cap is 200')
        if type(minimum_layers) is not int or not 0<=minimum_layers<=budget:raise ValueError('Invalid minimum layer count')
        if self.detail and not self.layers and not minimum_layers:
            from .silhouette_detail import plan_detail
            layers=plan_detail(self,budget,progress)
            if layers:
                self.layers=layers
                self.canvas=self.renderer.render(layers)
                return self._result()
        for _ in range(budget-len(self.layers)):
            best=None;best_gain=2e-7
            for p in self.proposals():
                g=self.gain(p)
                if g>best_gain:best,best_gain=p,g
            if best is None:break
            for step in (2.,.75):
                for dx,dy,dw,da in [(-step,0,0,0),(step,0,0,0),(0,-step,0,0),(0,step,0,0),
                    (0,0,-step/self.w,0),(0,0,step/self.w,0),(0,0,0,-step),(0,0,0,step)]:
                    p={**best,'x':best['x']+dx/self.w,'y':best['y']+dy/self.h,
                        'width':min(1,best['width']+dw),'angle':best['angle']+da}
                    g=self.gain(p)
                    if g>best_gain:best,best_gain=p,g
            self.uid_counter+=1
            best={**best,'uid':f'S{self.uid_counter:04d}','z':len(self.layers),'purpose':'whole_background_silhouette'}
            self.layers.append(best);self.renderer.paint(self.canvas,best)
            self.trace.append({'step':len(self.layers),'gain':best_gain,'objective':self.objective(self.canvas)})
            if progress and len(self.layers)%10==0:progress(len(self.layers),self.objective(self.canvas))
        self.bundle_refine(budget,progress)
        # Only remove a layer when a complete original-art redraw confirms that
        # the score is preserved. Covers always count toward the same budget.
        for i in range(len(self.layers)-1,-1,-1):
            reduced=self.layers[:i]+self.layers[i+1:];im=self.renderer.render(reduced)
            if self.objective(im)<=self.objective(self.canvas)+self.penalty:
                self.layers=reduced;self.canvas=im
        if len(self.layers)<minimum_layers:
            from .dense import SilhouetteRefiner
            refiner=SilhouetteRefiner(self)
            for _ in range(2):
                old=len(self.layers);refiner.run(budget,budget,progress)
                visibility={x['uid']:x['visible_fraction'] for x in Renderer(self.assets,816,459).visibility(self.layers)}
                self.layers=[p for p in self.layers if visibility[p['uid']]>1e-8]
                self.canvas=self.renderer.render(self.layers)
                if len(self.layers)>=minimum_layers or len(self.layers)==old:break
        return self._result()

    def _result(self):
        for i,p in enumerate(self.layers):p['z']=i
        validate_stock(self.layers,self.assets)
        dark=np.mean(self.canvas,axis=2)<.5;wanted=np.mean(self.target,axis=2)<.5
        return self.layers,{'layers':len(self.layers),'objective':self.objective(self.canvas),
            'silhouette_iou':float((dark&wanted).sum()/max(1,(dark|wanted).sum())),
            'shape_diagnostics':silhouette_diagnostics(self.canvas,self.target),
            'base_strategy':self.base_strategy,'counted_black_ground_retained':any(p['uid']=='ground_black' for p in self.layers),
            'negative_space_priority':self.hole_priority,
            'experimental_stroke_proposals':self.stroke_proposals,
            'all_covers_counted':True,'original_artwork_rendered':True,
            'note':'Shape diagnostic, not proof of successful real-device placement.'}

    def bundle_refine(self,budget,progress=None):
        """Real 3-layer windows can be finer than one material's minimum size.

        Both black-with-paper and paper-with-black are searched at several
        insertion depths; later original layers can hide the spare material.
        This is physical occlusion, not a renderer clipping shortcut.
        """
        for _ in range(min(32,max(0,(budget-len(self.layers))//3))):
            missing=np.mean(np.abs(self.canvas-self.target),axis=2)>.4
            # Separate missing white and black before component extraction:
            # touching overspill and a missing leg need opposite materials.
            components=[]
            for want_dark in (True,False):
                part=missing&((self.target.mean(axis=2)<.5)==want_dark)
                n,labels,stats,_=cv2.connectedComponentsWithStats(part.astype(np.uint8))
                ranked=sorted(range(1,n),key=lambda j:-float(self.weights[labels==j].sum()))[:4]
                for j in ranked:
                    if stats[j,4]<5:continue
                    yy,xx=np.nonzero(labels==j);components.append((want_dark,xx,yy))
                # A bent outline can be one enormous connected error region.
                # Reserve local windows as well as whole components so a
                # small ankle/hand is not forced into its parent's rectangle.
                tile=max(12,round(self.w*.07));tiles=[]
                for y in range(0,self.h,tile):
                    for x in range(0,self.w,tile):
                        yy,xx=np.nonzero(part[y:y+tile,x:x+tile])
                        if len(xx)>=5:
                            xx=xx+x;yy=yy+y;tiles.append((float(self.weights[yy,xx].sum()),xx,yy))
                for _,xx,yy in sorted(tiles,key=lambda t:-t[0])[:3]:components.append((want_dark,xx,yy))
                # R14: existing OpenCV probabilistic Hough transform proposes
                # long narrow missing strokes (brooms, wrists, hair strands).
                # It only proposes poses; acceptance still uses full RGBA.
                wanted=(self.target.mean(axis=2)<.5)==want_dark
                distance=cv2.distanceTransform(wanted.astype(np.uint8),cv2.DIST_L2,3)
                narrow=part&(distance<=max(2.,self.w*3/816))
                lines=(cv2.HoughLinesP(narrow.astype(np.uint8)*255,1,np.pi/180,
                    threshold=max(7,round(self.w*.025)),minLineLength=max(10,round(self.w*.04)),maxLineGap=3)
                    if self.stroke_proposals else None)
                if lines is not None:
                    # OpenCV 5 bindings can return Nx4 instead of Nx1x4.
                    ranked=sorted(np.asarray(lines).reshape(-1,4),key=lambda line:-float(np.hypot(line[2]-line[0],line[3]-line[1])))
                    for x0,y0,x1,y1 in ranked[:3]:
                        length=int(np.hypot(x1-x0,y1-y0))+1
                        xx=np.rint(np.linspace(x0,x1,length)).astype(int);yy=np.rint(np.linspace(y0,y1,length)).astype(int)
                        if float(wanted[yy,xx].mean())>.85:components.append((want_dark,xx,yy))
            depths=sorted(set([0,1 if self.base_seeded and self.stroke_proposals else 0,len(self.layers)//3,2*len(self.layers)//3,len(self.layers)]))
            context=InsertionContext(self.renderer,self.layers,depths);best=None;best_gain=2e-6
            for want_dark,xx,yy in components:
                cx,cy=float(xx.mean()),float(yy.mean())
                core,cover=self.keys if want_dark else tuple(reversed(self.keys))
                # The missing foreground can be a diagonal broom or ankle;
                # axis-aligned bounding boxes erase precisely these details.
                points=np.column_stack((xx-cx,yy-cy)).astype(np.float32)
                _,vectors=np.linalg.eigh(points.T@points)
                direction=vectors[:,-1];normal=np.array([-direction[1],direction[0]])
                major=max(3,float(np.ptp(points@direction))+1)
                minor=max(1.5,float(np.ptp(points@normal))+1)
                axis=-math.degrees(math.atan2(float(direction[1]),float(direction[0])))
                for angle in (axis-15,axis,axis+15):
                    for factor in (.5,.85,1.1):
                        length=max(3,major*factor);thickness=max(1.5,minor*factor)
                        minimum=max(self.sizes.minimum(core),self.sizes.minimum(cover))
                        full=max(minimum,length/self.w*1.08,thickness/(self.w*9/16)*1.08)
                        if full*1.07>1:continue
                        poses=rectangle_layers(self.assets,core,cover,(cx,cy),length,thickness,angle,full,(self.w,self.h))
                        if any(not 0<=p['x']<=1 or not 0<=p['y']<=1 for p in poses):continue
                        for depth in depths:
                            patch=context.bundle_patch(poses,depth)
                            if not patch:continue
                            (x0,y0,x1,y1),after,_,_=patch;before=self.canvas[y0:y1,x0:x1];target=self.target[y0:y1,x0:x1]
                            gain=float((((before-target)**2-(after-target)**2)*self.weights[y0:y1,x0:x1,None]).sum()/self.scale)-3*self.penalty
                            if gain>best_gain:best_gain=gain;best=(poses,depth)
            if best is None:break
            poses,depth=best
            for p in poses:
                self.bundle_counter+=1;p.update(uid=f'B{self.bundle_counter:04d}',purpose='real_background_occlusion_window')
            self.layers[depth:depth]=poses;self.canvas=self.renderer.render(self.layers)
            self.trace.append({'step':len(self.layers),'gain':best_gain,'phase':'three_layer_occlusion','inserted_at':depth,'objective':self.objective(self.canvas)})
            if progress:progress(len(self.layers),self.objective(self.canvas))
