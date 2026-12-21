"""Local text-only landmark refinement with exact layer insertion (R00/R09).

R09: standard premultiplied source-over composition, see source ledger.
The insertion delta is evaluated through all later layers: a whole sticker can
be partly hidden, but is never arbitrarily cut, recolored or shrunk below limits.
"""
from collections import Counter
from copy import deepcopy
import math
import cv2
import numpy as np
from .assets import validate_stock
from .render import Renderer
from .limits import SizeLimits
from .focus import focus_masks
from .primitives import choose_background_pair,rectangle_layers,composite_bundle


class InsertionContext:
    def __init__(self,renderer,layers,depths):
        self.renderer=renderer;self.layers=layers;self.prefix={};self.suffix={}
        self.base=renderer.render(layers)
        selected=set(depths);canvas=renderer.blank()
        for i in range(len(layers)+1):
            if i in selected:self.prefix[i]=canvas.copy()
            if i<len(layers):renderer.paint(canvas,layers[i])
        remaining=np.ones((renderer.height,renderer.width),np.float32)
        for i in range(len(layers),-1,-1):
            if i in selected:self.suffix[i]=remaining.copy()
            if i:
                raster=renderer.raster(layers[i-1])
                if raster:
                    (x0,y0,x1,y1),rgba=raster
                    remaining[y0:y1,x0:x1]*=1-rgba[:,:,3]

    def patch(self,pose,depth):
        raster=self.renderer.raster(pose)
        if not raster:return None
        (x0,y0,x1,y1),rgba=raster
        transmission=self.suffix[depth][y0:y1,x0:x1,None]
        prefix=self.prefix[depth][y0:y1,x0:x1]
        delta=(rgba[:,:,:3]-prefix*rgba[:,:,3:4])*transmission
        return (x0,y0,x1,y1),self.base[y0:y1,x0:x1]+delta,rgba,transmission[:,:,0]

    def bundle_patch(self,poses,depth):
        return self.composite_patch(composite_bundle(self.renderer,poses),depth)

    def change_patch(self,pose,depth):
        """Analysis-only tight delta bounds; original art/pose stays whole.

        A large donor can be visible through a tiny hole in later paper.
        Avoid evaluating the target loss over unchanged/fully covered pixels.
        The existing patch() API keeps its original full-footprint behavior.
        """
        patch=self.patch(pose,depth)
        if patch is None:return None
        (x,y,r,b),after,rgba,transmission=patch
        changed=np.any(after!=self.base[y:b,x:r],axis=2)
        yy,xx=np.nonzero(changed)
        if not len(xx):return None
        a,c=int(xx.min()),int(xx.max()+1);d,e=int(yy.min()),int(yy.max()+1)
        return (x+a,y+d,x+c,y+e),after[d:e,a:c],rgba[d:e,a:c],transmission[d:e,a:c]

    def composite_patch(self,bundle,depth):
        """Reuse a whole-bundle raster while testing several insertion depths."""
        if not bundle:return None
        (x0,y0,x1,y1),rgba=bundle
        transmission=self.suffix[depth][y0:y1,x0:x1,None]
        prefix=self.prefix[depth][y0:y1,x0:x1]
        delta=(rgba[:,:,:3]-prefix*rgba[:,:,3:4])*transmission
        return (x0,y0,x1,y1),self.base[y0:y1,x0:x1]+delta,rgba,transmission[:,:,0]


class FocusRefiner:
    def __init__(self,assets,target,layers,focus,size_profile=None,background=(1,1,1),foreground=None,primitive_mode='auto'):
        self.assets=assets;self.target=target;self.layers=deepcopy(layers);self.focus=focus
        self.h,self.w=target.shape[:2];self.renderer=Renderer(assets,self.w,self.h,background)
        self.sizes=SizeLimits(assets,size_profile,.06)
        self.foreground=np.ones(target.shape[:2],bool) if foreground is None else np.asarray(foreground,dtype=bool)
        if self.foreground.shape!=target.shape[:2]:raise ValueError('Foreground shape mismatch')
        validate_stock(self.layers,assets)
        ids=[p['uid'] for p in self.layers]
        if len(ids)!=len(set(ids)):raise ValueError('Duplicate UIDs in starting layout')
        for pose in self.layers:
            if pose['width']+1e-9<self.sizes.minimum(pose['asset_key']):
                raise ValueError('Starting layout violates current size policy')
        self.rois=focus_masks(focus,(self.h,self.w));self.strokes=[];self.cores=[]
        for eye,roi in zip(focus.get('eye_pair',[]),self.rois):
            mask=np.zeros((self.h,self.w),bool)
            for x,y in eye.get('stroke_pixels',[]):mask[y,x]=True
            self.strokes.append(mask if mask.any() else roi)
            chosen=self.strokes[-1];yy,xx=np.nonzero(chosen)
            colors=self.target[yy,xx];luma=colors@np.array([.299,.587,.114])
            keep=np.argsort(luma)[:max(1,math.ceil(len(luma)*.35))]
            core=np.zeros((self.h,self.w),bool);core[yy[keep],xx[keep]]=True;self.cores.append(core)
        self.union=np.logical_or.reduce(self.rois) if self.rois else np.zeros((self.h,self.w),bool)
        self.all_strokes=np.logical_or.reduce(self.strokes) if self.strokes else self.union.copy()
        self.weights=(1+self.union*24+self.all_strokes*70).astype(np.float32)
        if self.cores:self.weights+=np.logical_or.reduce(self.cores)*150
        self.scale=float(self.weights.sum()*3)
        self.trace=[];self.uid_counter=0
        self.background_pair=choose_background_pair(assets) if primitive_mode!='off' else None
        self.primitive_mode=primitive_mode

    def eye_palette(self,mask):
        samples=self.target[mask];lum=samples@np.array([.299,.587,.114])
        samples=samples[np.argsort(lum)[:max(1,math.ceil(len(lum)*.35))]]
        color=np.mean(samples,axis=0).astype(np.float32)
        hue,saturation,value=cv2.cvtColor(color.reshape(1,1,3),cv2.COLOR_RGB2HSV)[0,0]
        ranked=[];used=Counter(p['asset_key'] for p in self.layers)
        for key,a in self.assets.items():
            if not a.text or (a.capacity is not None and used[key]>=a.capacity):continue
            ah,ass,_=cv2.cvtColor(a.color.astype(np.float32).reshape(1,1,3),cv2.COLOR_RGB2HSV)[0,0]
            luma=float(np.dot(a.color,[.299,.587,.114]))
            if luma>min(.43,float(np.dot(color,[.299,.587,.114]))+.16):continue
            distance=abs(float(hue-ah));distance=min(distance,360-distance)
            if saturation>.4 and value>.4 and (ass<.25 or distance>28):continue
            ranked.append((float(np.linalg.norm(a.color-color)),key))
        ranked.sort();return [k for _,k in ranked[:3]]

    def depths(self,roi):
        zone=cv2.dilate(roi.astype(np.uint8),np.ones((31,31),np.uint8))>0
        hits=[]
        for i,layer in enumerate(self.layers):
            raster=self.renderer.raster(layer)
            if not raster:continue
            (x0,y0,x1,y1),rgba=raster
            if np.any((rgba[:,:,3]>.1)&zone[y0:y1,x0:x1]):hits.append(i)
        if len(hits)>7:
            hits=[hits[i] for i in np.linspace(0,len(hits)-1,7).astype(int)]
        return sorted(set([0,len(self.layers),*hits]))

    def candidates(self,eye,palette):
        x0,y0,x1,y1=eye['bbox'];cx,cy=eye['center']
        for key in palette:
            minimum=math.ceil(self.sizes.minimum(key)*self.w)/self.w
            for factor in (1.,1.2,1.45):
                width=minimum*factor
                for angle_offset in (-25,-12,0,12,25,155,180,205):
                    for dx in (-.35,0,.35):
                        for dy in (-.35,0,.35):
                            yield {'asset_key':key,'x':(cx+dx*max(4,x1-x0))/self.w,
                                   'y':(cy+dy*max(4,y1-y0))/self.h,
                                   'width':width,'angle':float(eye['angle']+angle_offset)}

    def primitive_candidates(self,eye):
        if not self.background_pair:return
        dark,cover=self.background_pair
        used=Counter(p['asset_key'] for p in self.layers)
        if any(self.assets[k].capacity is not None and used[k]+n>self.assets[k].capacity for k,n in ((dark,1),(cover,2))):return
        width=math.ceil(max(self.sizes.minimum(dark),self.sizes.minimum(cover))*self.w)/self.w
        points=np.array(eye.get('stroke_pixels',[]),float)
        if len(points)<2:return
        radians=math.radians(eye['angle']);axis=np.array([math.cos(radians),-math.sin(radians)])
        projected=points@axis;span=max(4,float(np.ptp(projected))+1)
        x0,y0,x1,y1=eye['bbox'];cx,cy=eye['center']
        for factor in (.65,.85,1.05):
            for thickness in (1.,1.8,2.6):
                for offset in (-15,0,15,165,180,195):
                    for dx in (-.2,0,.2):
                        for dy in (-.2,0,.2):
                            poses=rectangle_layers(self.assets,dark,cover,(cx+dx*(x1-x0),cy+dy*(y1-y0)),
                                                   span*factor,thickness,eye['angle']+offset,width,(self.w,self.h))
                            if all(0<=p['x']<=1 and 0<=p['y']<=1 for p in poses):yield poses

    def run(self,max_per_eye=2,max_additions=8):
        before=self.renderer.render(self.layers)
        reports=[];total_added=0;per_eye_budget=max_additions//max(1,len(self.rois))
        for index,(eye,roi,stroke,core) in enumerate(zip(self.focus.get('eye_pair',[]),self.rois,self.strokes,self.cores)):
            initial=float(np.mean((self.renderer.render(self.layers)[stroke]-self.target[stroke])**2))
            initial_core=float(np.mean((self.renderer.render(self.layers)[core]-self.target[core])**2))
            added=0;palette=self.eye_palette(stroke)
            for _ in range(max_per_eye):
                if total_added>=max_additions or added>=per_eye_budget:break
                depths=self.depths(roi);context=InsertionContext(self.renderer,self.layers,depths)
                base=context.base;best=None;best_gain=1e-7
                text_candidates=self.candidates(eye,self.eye_palette(stroke)) if self.primitive_mode!='only' else ()
                for pose in text_candidates:
                    for depth in depths:
                        patch=context.patch(pose,depth)
                        if not patch:continue
                        (x0,y0,x1,y1),new,rgba,transmission=patch
                        local_roi=roi[y0:y1,x0:x1];local_stroke=stroke[y0:y1,x0:x1]
                        if not local_stroke.any():continue
                        visible=rgba[:,:,3]*transmission
                        if float(visible.sum())<.2:continue
                        if float((visible*local_roi).sum()/max(float(visible.sum()),1e-6))<.12:continue
                        pigment=np.linalg.norm(rgba[:,:,:3]-rgba[:,:,3:4]*self.renderer.background,axis=2)*transmission
                        if float((pigment*self.foreground[y0:y1,x0:x1]).sum()/max(float(pigment.sum()),1e-6))<.95:continue
                        old=base[y0:y1,x0:x1];target=self.target[y0:y1,x0:x1]
                        difference=np.mean((old-target)**2-(new-target)**2,axis=2)
                        if float(difference[local_stroke].mean())<=1e-5:continue
                        local_core=core[y0:y1,x0:x1]
                        if not local_core.any() or float(difference[local_core].mean())<=1e-5:continue
                        other=self.all_strokes[y0:y1,x0:x1]&~local_stroke
                        if other.any() and float(difference[other].mean())<-.0001:continue
                        gain=float((difference*self.weights[y0:y1,x0:x1]).sum()*3/self.scale)-1e-6
                        if gain>best_gain:
                            best_gain=gain;best=([pose],depth,float(visible.sum()/max(float(rgba[:,:,3].sum()),1e-6)),'text')
                if per_eye_budget-added>=3 and max_additions-total_added>=3:
                    for poses in self.primitive_candidates(eye):
                        # Put the masking sheets below the established artwork.
                        # Their actual rules/texture remain in the evaluated patch.
                        patch=context.bundle_patch(poses,0)
                        if not patch:continue
                        (x0,y0,x1,y1),new,rgba,transmission=patch
                        local_roi=roi[y0:y1,x0:x1];local_stroke=stroke[y0:y1,x0:x1];local_core=core[y0:y1,x0:x1]
                        if not local_core.any():continue
                        rgb=rgba[:,:,:3]/np.maximum(rgba[:,:,3:4],1e-6)
                        black=(np.max(rgb,axis=2)<.3)*rgba[:,:,3]*transmission
                        if black.sum()<.2:continue
                        if float((black*local_roi).sum()/black.sum())<.4:continue
                        if float((black*self.foreground[y0:y1,x0:x1]).sum()/black.sum())<.95:continue
                        old=base[y0:y1,x0:x1];target=self.target[y0:y1,x0:x1]
                        difference=np.mean((old-target)**2-(new-target)**2,axis=2)
                        if float(difference[local_stroke].mean())<=1e-5 or float(difference[local_core].mean())<=1e-5:continue
                        other=self.all_strokes[y0:y1,x0:x1]&~local_stroke
                        if other.any() and float(difference[other].mean())<-.0001:continue
                        collateral=np.sum(np.mean((new-old)**2,axis=2)*~local_roi)
                        gain=float((difference*self.weights[y0:y1,x0:x1]).sum()*3/self.scale)-float(collateral/self.scale)*.5-3e-6
                        if gain>best_gain:best_gain=gain;best=(poses,0,float(black.sum()),'masked_background_rectangle')
                if best is None:break
                poses,depth,visible,method=best
                existing={p['uid'] for p in self.layers}
                uids=[]
                for j,pose in enumerate(poses):
                    while True:
                        self.uid_counter+=1;uid=f'F{self.uid_counter:04d}'
                        if uid not in existing:break
                    uids.append(uid)
                    self.layers.insert(depth+j,{**pose,'uid':uid,'purpose':'automatic_eye_refinement','placement_method':method})
                self.trace.append({'eye':index+1,'uids':uids,'gain':best_gain,'method':method,
                                   'insertion_depth':depth,'visible_measure_at_insertion':visible})
                added+=len(poses);total_added+=len(poses)
            after=self.renderer.render(self.layers)
            final=float(np.mean((after[stroke]-self.target[stroke])**2))
            reports.append({'eye':index+1,'bbox':eye['bbox'],'palette':palette,'added_layers':added,
                            'stroke_rgb_mse_before':initial,'stroke_rgb_mse_after':final,
                            'dark_core_rgb_mse_before':initial_core,
                            'dark_core_rgb_mse_after':float(np.mean((after[core]-self.target[core])**2)),
                            'status':'improved' if final<initial-1e-5 else 'no_safe_improvement'})
        for i,layer in enumerate(self.layers):layer['z']=i
        validate_stock(self.layers,self.assets)
        for layer in self.layers:
            if layer['width']+1e-9<self.sizes.minimum(layer['asset_key']):raise ValueError('Size policy violation')
        after=self.renderer.render(self.layers)
        difference=np.max(np.abs(after-before),axis=2)>1e-5
        yy,xx=np.nonzero(difference)
        changed_box=[int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)] if len(xx) else None
        return self.layers,{'eyes':reports,'trace':self.trace,'changed_pixel_bbox':changed_box,
                            'existing_layer_transforms_preserved':True,
                            'existing_relative_layer_order_preserved':True,
                            'source_art_cropped_or_recolored':False,
                            'uses_whole_sticker_occlusion':True,
                            'background_pair':self.background_pair,
                            'cover_texture_preserved':True}
