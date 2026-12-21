"""R00/R09/R10/R42: jointly remove harmful restoring planes between parts.

Only original background/word assemblies are accepted here. Removing a
plane changes the approximation, so every choice is scored in the complete
native composition, with false ink outside both parts charged as well.
"""
import math
import cv2
import numpy as np

from .assets import validate_stock
from .render import Renderer
from .limits import SizeLimits
from .primitives import choose_background_pair


def _ink(rgb):
    return (rgb.mean(2)<.5)|((np.ptp(rgb,axis=2)>.12)&(rgb.min(2)<.7))


def remove_fully_hidden(renderer,layers):
    """Remove only zero-transmission layers, preserving the exact native image.

    A faint visible layer is not hidden. This is layout simplification, not
    deletion of any source asset or on-disk experiment.
    """
    # Resampled opaque alpha may overshoot one by floating-point roundoff.
    # Its transmission can therefore report a tiny negative value for an
    # occluded plane. Positive faint exposure remains protected; the exact
    # full-render comparison below must still prove every proposed removal.
    candidates=[r for r in renderer.visibility(layers) if r['visible_fraction']<=0.]
    kept=[dict(p) for p in layers];after=renderer.render(layers);removed=[];retained=[]
    # Visibility is a proposal statistic, not proof of zero RGB contribution.
    # Cancellation of tiny resampling errors can make a visible contribution
    # report nonpositive exposure. Keep it if exact replay cannot prove removal.
    for row in candidates:
        trial=[p for p in kept if p['uid']!=row['uid']];image=renderer.render(trial)
        if np.array_equal(after,image):kept,after=trial,image;removed.append(row['uid'])
        else:retained.append(dict(row,max_float_rgb_delta=float(np.abs(after-image).max())))
    for z,p in enumerate(kept):p['z']=z
    return kept,after,{'removed_uids':removed,'removed_layers':len(removed),
                       'retained_nonpositive_visibility_candidates':retained,'native_float_replay_equal':True}


def reuse_eye_paper(renderer,layers,paper,irises):
    """Remove white-on-white eye covers before packing hair.

    Record which pixels have any non-paper contribution below a cover.
    In reverse, release a sheet only if all exposed pixels outside the eye
    land on more paper or blank canvas. Removed sheets cannot mask earlier
    ones. Texture may change, unlike the exact hidden-layer cleanup.
    """
    ink = np.zeros((renderer.height,renderer.width),bool)
    guard = np.zeros(ink.shape,np.uint8)
    for poly in irises:
        cv2.fillConvexPoly(guard,np.rint(poly).astype(np.int32),1)
    guard = cv2.dilate(guard,np.ones((3,3),np.uint8))>0
    stack = []
    for layer in layers:
        (x,y,r,b),sprite = renderer.raster(layer)
        box = np.s_[y:b,x:r]
        alpha = sprite[:,:,3]
        white = layer['asset_key']==paper
        risk = None
        if white and layer['component_role']=='iris':
            risk = ink[box] | guard[box]
        stack.append((box,alpha,risk))
        ink[box] &= alpha!=1.
        if not white:
            ink[box] |= alpha>0
    exposed = np.ones_like(ink)
    released = []
    keep = []
    for layer,(box,alpha,risk) in zip(reversed(layers),reversed(stack)):
        if risk is not None and not np.any(exposed[box] & (alpha>0) & risk):
            released.append(layer['uid'])
            continue
        exposed[box] &= alpha!=1.
        keep.append(layer)
    return [dict(p,z=i) for i,p in enumerate(reversed(keep))],released


def repair_part_interference(assets,layers,target,weights=None,max_removals=24,colour_weight=0.,wanted_mask=None):
    if not 0 <= max_removals <= 64:
        raise ValueError('Bounded plane removal count required')
    if any(assets[p['asset_key']].kind!='background' and not assets[p['asset_key']].text for p in layers):
        raise ValueError('Only native background/word region assemblies are allowed')
    if not 0<=colour_weight<=10:raise ValueError('Bounded colour objective required')
    layers=[dict(p) for p in layers]
    validate_stock(layers,assets)
    h,w=target.shape[:2]
    renderer=Renderer(assets,w,h)
    wanted=_ink(target) if wanted_mask is None else np.asarray(wanted_mask,bool)
    if wanted.shape!=(h,w):raise ValueError('Unaligned semantic ink mask')
    weights=np.ones((h,w),np.float32) if weights is None else np.asarray(weights,np.float32)
    if weights.shape!=(h,w):raise ValueError('Unaligned part weights')

    def cost(image,box):
        x,y,r,b=box
        actual=_ink(image)
        shape=(actual!=wanted[y:b,x:r]).astype(np.float32)
        colour=((image-target[y:b,x:r])**2).sum(2)*wanted[y:b,x:r]*colour_weight
        return float((weights[y:b,x:r]*(shape+colour)).sum())

    canvas=renderer.render(layers)
    initial=cost(canvas,(0,0,w,h))
    initial_shape=float((weights*(_ink(canvas)!=wanted)).sum())
    trace=[]
    for _ in range(max_removals):
        # Cache only each layer's footprint prefix, not a full canvas per layer.
        prefix=[];rasters=[];before=renderer.blank()
        for p in layers:
            raster=renderer.raster(p);rasters.append(raster)
            if raster is None:
                prefix.append(None);continue
            (x,y,r,b),rgba=raster
            prefix.append(before[y:b,x:r].copy())
            before[y:b,x:r]=rgba[:,:,:3]+before[y:b,x:r]*(1-rgba[:,:,3:4])
        remaining=np.ones((h,w),np.float32)
        best=None;best_gain=0.
        for i in range(len(layers)-1,-1,-1):
            raster=rasters[i]
            if raster is None:continue
            box,rgba=raster;x,y,r,b=box
            transmission=remaining[y:b,x:r]
            delta=(rgba[:,:,:3]-prefix[i]*rgba[:,:,3:4])*transmission[:,:,None]
            after=canvas[y:b,x:r]-delta
            gain=cost(canvas[y:b,x:r],box)-cost(after,box)
            if gain>best_gain:
                best_gain=gain;best=i,box,after
            transmission*=1-rgba[:,:,3]
        if best is None:break
        i,(x,y,r,b),after=best
        proposed=layers[:i]+layers[i+1:]
        replay=renderer.render(proposed)
        expected=canvas.copy();expected[y:b,x:r]=after
        if not np.allclose(expected,replay,atol=2e-6,rtol=0):
            raise RuntimeError('Native deletion delta disagrees with full replay')
        trace.append({'removed_uid':layers[i]['uid'],'shape_gain':best_gain,'layers':len(proposed)})
        layers=proposed;canvas=replay
    for z,p in enumerate(layers):p['z']=z
    validate_stock(layers,assets)
    return layers,canvas,{'before_shape_error':initial_shape,'after_shape_error':float((weights*(_ink(canvas)!=wanted)).sum()),
                          'before_objective':initial,'after_objective':cost(canvas,(0,0,w,h)),'colour_weight':colour_weight,
                          'removed_planes':len(trace),'trace':trace,'paper_texture_not_scored_as_ink':True}


def finalize_part_scene(assets,layers,target,weights=None,max_removals=24,colour_weight=0.,wanted_mask=None):
    """Finish occluder repair before discarding latent, currently hidden parts."""
    layers,image,report=repair_part_interference(assets,layers,target,weights,max_removals,colour_weight,wanted_mask)
    h,w=target.shape[:2]
    layers,image,hidden=remove_fully_hidden(Renderer(assets,w,h),layers)
    report['hidden_cleanup']=hidden
    return layers,image,report


def cut_observed_highlights(assets,layers,target,regions,sizes,budget=200,wanted_mask=None):
    """At most one whole paper corner per observed eye, with iris guards.

    This may make an open notch rather than a closed source highlight. The
    approximation is reported; it is never represented as a synthetic white dot.
    """
    layers=[dict(p) for p in layers]
    if not len(layers)<=budget<=200:raise ValueError('Physical cap is 200')
    h,w=target.shape[:2];renderer=Renderer(assets,w,h)
    _,paper=choose_background_pair(assets)
    width=SizeLimits(assets,sizes).minimum(paper)
    aspect=assets[paper].rgba.shape[0]/assets[paper].rgba.shape[1]
    fw,fh=width*w,width*w*aspect
    wanted=_ink(target) if wanted_mask is None else np.asarray(wanted_mask,bool)
    if wanted.shape!=(h,w):raise ValueError('Unaligned semantic ink mask')
    weights=np.ones((h,w),np.float32)
    masks=[];bright=[]
    for r in regions:
        mask=np.zeros((h,w),np.uint8)
        cv2.fillConvexPoly(mask,np.rint(r['polygon']).astype(np.int32),1)
        masks.append((mask>0)&wanted);weights[mask>0]=4
        holes=np.zeros((h,w),np.uint8)
        for p in r['highlights']:cv2.fillConvexPoly(holes,np.rint(p).astype(np.int32),1)
        bright.append(holes>0);weights[holes>0]=20
    canvas=renderer.render(layers);trace=[]
    for eye,region in enumerate(regions):
        if len(layers)>=budget:break
        if not region['highlights']:continue
        if assets[paper].capacity is not None and sum(p['asset_key']==paper for p in layers)>=assets[paper].capacity:break
        dark=_ink(canvas)
        counts=[int((dark&m).sum()) for m in masks]
        best=None;best_gain=0.
        for poly in region['highlights']:
            at=np.mean(poly,axis=0)
            for angle in range(0,360,15):
                rad=math.radians(angle);u=np.array([math.cos(rad),-math.sin(rad)]);v=np.array([math.sin(rad),math.cos(rad)])
                for sx in (-1,1):
                    for sy in (-1,1):
                        for overlap in (0.,1.5,3.):
                            center=at-sx*u*(fw/2-overlap)-sy*v*(fh/2-overlap)
                            if not 0<=center[0]<=w or not 0<=center[1]<=h:continue
                            pose={'asset_key':paper,'x':float(center[0]/w),'y':float(center[1]/h),'width':width,'angle':float(angle)}
                            raster=renderer.raster(pose)
                            if raster is None:continue
                            (x,y,r,b),rgba=raster
                            old=canvas[y:b,x:r];new=rgba[:,:,:3]+old*(1-rgba[:,:,3:4])
                            before=_ink(old);after=_ink(new)
                            lost=[int(((before&~after)&m[y:b,x:r]).sum()) for m in masks]
                            if any(n>(max(1,counts[j]*.10) if j==eye else 0) for j,n in enumerate(lost)):continue
                            corrected=int((before&~after&bright[eye][y:b,x:r]).sum())
                            if corrected<2:continue
                            desired=wanted[y:b,x:r];weight=weights[y:b,x:r]
                            gain=float((weight*((before!=desired).astype(np.int8)-(after!=desired))).sum())
                            if gain>best_gain:best_gain=gain;best=pose,(x,y,r,b),new,corrected,lost
        if best is None:continue
        pose,box,new,corrected,lost=best
        pose.update(uid=f'HIGHLIGHT{eye}',z=len(layers),purpose='whole_native_paper_corner_at_observed_highlight')
        layers.append(pose);canvas=renderer.render(layers)
        trace.append({'eye':eye,'shape_gain':best_gain,'corrected_bright_pixels':corrected,'lost_iris_ink':lost})
    for z,p in enumerate(layers):p['z']=z
    validate_stock(layers,assets)
    return layers,canvas,{'accepted_covers':len(trace),'trace':trace,'closed_highlight_shape_guaranteed':False}
