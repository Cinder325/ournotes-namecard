"""R00/R42. Fit an unmodified, locally owned theme background under an iris."""
import cv2
import numpy as np


def _theme(colour):
    r,g,b = colour
    # The muted end of the gold and blue strips is closer to amber and
    # grey-green eyes than the saturated centre of the rose strip.
    if np.ptp(colour)<.16:
        if r>g and r>b and g>=b-.016:
            return 8
        if g>=r and (b>=r or g>=b):
            return 4
    if b>max(r,g):
        return 7 if r-g>.055 and b-g>.105 else 4
    if r>max(g,b):
        return 8 if g-b>.13 else 6
    return 4


def iris_palette(colours):
    """Pool pigment, not exposure. Keep genuinely different hues separate."""
    if len(colours)!=2:
        return list(colours)
    a,b = np.asarray(colours)
    ca,cb = a-a.mean(),b-b.mean()
    if ((np.linalg.norm(ca-cb)>.17 and ca@cb<.88*np.linalg.norm(ca)*np.linalg.norm(cb)) or
            (min(np.ptp(a),np.ptp(b))>.085 and ca@cb<0)):
        return [a,b]
    shared = (a+b)*.5
    return [shared,shared]


def aperture_light(rgb,aperture,center,axis,span):
    """A bright tear can sit on the lid above the fitted iris."""
    mask = np.zeros(rgb.shape[:2],np.uint8)
    cv2.fillConvexPoly(mask,np.rint(aperture).astype(np.int32),1)
    pixels = rgb[mask>0]
    if len(pixels)<16:
        return {}
    light = pixels.mean(1)
    peak = np.percentile(light,95)
    weights = np.maximum(0.,light-peak)
    if peak-np.median(light)<.065:
        return {}
    # Flat cel highlights can occupy the entire brightest five percent.
    if weights.sum()<.10:
        weights = (light>=peak).astype(np.float32)
    xy = np.argwhere(mask>0)[:,::-1]
    spot = np.average(xy,axis=0,weights=weights)
    down = np.array([-axis[1],axis[0]])
    if (spot-center)@down>.05*span or abs((spot-center)@axis)>.7*span:
        return {}
    shade = np.average(pixels,axis=0,weights=weights)
    return dict(cool_reflection=bool(shade[2]-shade[0]>.15),
                light_offset=float(np.clip((spot-center)@axis/span,-.32,.32)))


def shadow_candidates(renderer,limits,polygon,cut,axis,colour,avoid=()):
    """Rank smooth sky or wall patches in *owned* backgrounds for low light.

    Work on small image pyramids for ranking. The poses use the entire
    original sheet, including the portions hidden behind counted covers.
    """
    cool = colour[2]>colour[0]
    themes = (19,) if cool else (17,19,15)
    x,y,w,h = cv2.boundingRect(polygon)
    region = np.zeros((h,w),np.uint8)
    cv2.fillConvexPoly(region,np.int32(polygon-[x,y]),1)
    iy,ix = np.nonzero(region)
    down = np.array([-axis[1],axis[0]])
    z = (np.column_stack((ix+x,iy+y))-cut)@down
    if (z>0).sum()<28:
        return []
    # Sample an even grid over the exposed lower iris, excluding logos,
    # hard texture transitions, and weak contrast against the black pupil.
    ids = np.flatnonzero(z>0)
    ids = ids[np.linspace(0,len(ids)-1,min(100,len(ids))).astype(int)]
    upper = z[ids]<z.max()*.38
    lower = z[ids]>z.max()*.62
    if not upper.any() or not lower.any():
        return []
    target = np.clip(colour.mean()+(.13 if cool else .06),.21,.46)
    ranked = []
    for theme in themes:
        key = f'intl:MasterBackground:{theme}:zh-Hans'
        if key not in renderer.assets:
            continue
        art = renderer.assets[key].rgba
        for width in (220,310,420,540,680):
            height = round(width*art.shape[0]/art.shape[1])
            if (width>renderer.width or width<limits.minimum(key)*renderer.width
                    or height<h or width<w):
                continue
            image = cv2.resize(art[:,:,:3],(width,height),interpolation=cv2.INTER_AREA)
            step = max(4,width//60)
            yy,xx = np.mgrid[0:height-h+1:step,0:width-w+1:step]
            left,top = x-xx,y-yy
            valid = ((left+width/2>=0)&(left+width/2<=renderer.width)&
                     (top+height/2>=0)&(top+height/2<=renderer.height))
            for other in avoid:
                ox,oy,ow,oh = cv2.boundingRect(other)
                valid &= ~((left<ox+ow+3)&(left+width>ox-3)&(top<oy+oh+3)&(top+height>oy-3))
            if not valid.any():
                continue
            rows,cols = yy[valid],xx[valid]
            for angle,img in ((0.,image),(180.,image[::-1,::-1])):
                pixels = img[rows[:,None]+iy[ids],cols[:,None]+ix[ids]]
                mean = pixels.mean(1)
                light = pixels.mean(2)
                lift = light[:,lower].mean(1)-light[:,upper].mean(1)
                # Penalize details inside each tonal band, not the ramp itself.
                rough = light[:,upper].std(1)+light[:,lower].std(1)
                hue = mean[:,2]-mean[:,0] if cool else mean[:,0]-mean[:,2]
                lum = light.mean(1)
                # A warm wall can supply a wider ramp than the dark sky.
                # Prefer that ramp over an otherwise similar flat panel.
                ramp = .75*abs(lift-.115) if cool else 1.10*abs(lift-.105)
                loss = (abs(lum-target)+.5*abs(hue-(.21 if cool else .12))
                        +ramp+.8*rough+.00005*width)
                if cool:
                    # Reject blue water crossing into a brown building:
                    # low luminance variation alone misses colour seams.
                    loss[((pixels[:,:,2]-pixels[:,:,0]).min(1)<.09)|
                         (mean[:,1]>mean[:,0]+.038)] = np.inf
                else:
                    # A shelf can masquerade as a strong gradient. Require
                    # a smooth ramp even through the middle of the iris.
                    depth = z[ids]-z[ids].mean()
                    slope = (light*depth).sum(1)/(depth@depth)
                    residual = light-lum[:,None]-slope[:,None]*depth
                    loss += 1.8*residual.std(1)
                    loss[(hue>max(.20,colour[0]-colour[2]+.055))|(rough>.065)] = np.inf
                loss[(hue<.065)|(lift<(.020 if cool else .034))|(lum<.16)|(rough>.105)|
                     (light.max(1)>lum+.24)|(light.min(1)<lum-.24)] = np.inf
                # Verify the exposed surface, including the pixels between
                # samples, before accepting an architecture or sky patch.
                for i in np.argsort(loss)[:8]:
                    if loss[i]>=(.31 if cool else .37):
                        break
                    crop = img[rows[i]:rows[i]+h,cols[i]:cols[i]+w]
                    edge = np.abs(crop-cv2.GaussianBlur(crop,(0,0),1.25))
                    visible = edge[iy[z>0],ix[z>0]]
                    if visible.max()>.087:
                        continue
                    pose = dict(asset_key=key,width=width/renderer.width,
                                x=float((x-cols[i]+width/2)/renderer.width),
                                y=float((y-rows[i]+height/2)/renderer.height),angle=angle)
                    ranked.append((loss[i]+visible.max(),pose))
                    break
    return [p for _,p in sorted(ranked,key=lambda pair:pair[0])[:5]]


def gradient_candidates(renderer,limits,polygon,cut,axis,colour,*,avoid=(),allow_flat=False):
    """Search the whole source for a smooth dark-to-light strip without logo ink.

    A small template is used only to rank placements. The renderer still puts
    down a full background, and all physical covers are charged separately.
    """
    theme = _theme(colour)
    muted = np.ptp(colour)<.16
    key = f'intl:MasterBackground:{theme}:zh-Hans'
    if key not in renderer.assets:
        return []
    asset = renderer.assets[key]
    x,y,w,h = cv2.boundingRect(polygon)
    mask = np.zeros((h,w),np.uint8)
    cv2.fillConvexPoly(mask,np.int32(polygon-[x,y]),1)
    yy,xx = np.indices(mask.shape)
    depth = (yy+y-cut[1])*axis[0]-(xx+x-cut[0])*axis[1]
    region = np.float32((mask>0)&(depth>0))
    if region.sum()<25:
        return []
    t = np.clip(depth/max(1.,depth[region>0].max()),0.,1.)
    upper = np.float32((t<.32)*region)
    lower = np.float32((t>.68)*region)
    ranked = []
    # A logo can turn into thin bright scratches when sampled at game scale.
    # Mark texture on the original before downsampling, including dark ink.
    source = asset.rgba[:,:,:3]
    detail = np.max(abs(source-cv2.GaussianBlur(source,(0,0),4.)),axis=2)
    lettering = cv2.dilate(np.float32(detail>.037),np.ones((7,7),np.uint8))
    for factor in (2.1,2.7,3.4,4.2,5.1,6.2):
        width = max(round(factor*max(w,h)),int(np.ceil(limits.minimum(key)*renderer.width)))
        sh,sw = asset.rgba.shape[:2]
        height = round(width*sh/sw)
        if width>renderer.width or height<h or width<w:
            continue
        rgb = cv2.resize(source,(width,height),interpolation=cv2.INTER_AREA)
        logo = cv2.resize(lettering,(width,height),interpolation=cv2.INTER_AREA)
        for angle,img in ((0.,rgb),(180.,rgb[::-1,::-1])):
            luma = img.mean(2)
            texture = np.abs(luma-cv2.GaussianBlur(luma,(0,0),1.5))
            saturation = np.ptp(img,axis=2)
            def mean(patch,weight):
                return cv2.matchTemplate(patch,weight,cv2.TM_CCORR)/max(1.,weight.sum())
            lift = mean(luma,lower)-mean(luma,upper)
            chroma = mean(saturation,region)
            marks = mean(logo if angle==0 else logo[::-1,::-1],region)
            # The exposed lower iris is lighter than the pupil-inclusive
            # sample. Do not reward the steepest ramp into white in a dark
            # scene, or the most saturated orange for a muted brown eye.
            target = np.clip(np.mean(colour)+.18,.35,.78)
            chroma_goal = np.clip(np.ptp(colour)*1.18,.16,.52)
            # In the amber strip a flat orange patch and the brown
            # edge can have almost the same mean. Preserve the dark edge.
            edge = mean(luma,upper)
            score = (np.minimum(lift,.19)+.09*lift-.31*np.abs(chroma-chroma_goal)
                     -6*mean(texture,region)-5.*marks
                     -1.06*np.abs(mean(luma,region)-target)-.019*factor)
            if theme==8 and muted:
                score += .68*lift-.9*np.maximum(0.,edge-target+.13)
            min_lift = -.26 if allow_flat else (.055 if muted else .08)
            score[(lift<min_lift)|(chroma<(.065 if muted else .14))|(marks>.005)] = -10.
            # The best ramp may be on the side whose unused half would
            # repaint the first eye. Search on the safe side of the sheet.
            rows,cols = np.ogrid[:score.shape[0],:score.shape[1]]
            if allow_flat:
                score[(y-rows+height/2>renderer.height)|(y-rows+height/2<0)|
                      (x-cols+width/2>renderer.width)|(x-cols+width/2<0)] = -10.
            for other in avoid:
                ox,oy,ow,oh = cv2.boundingRect(other)
                collision = ((x-cols<ox+ow+3)&(x-cols+width>ox-3)&
                             (y-rows<oy+oh+3)&(y-rows+height>oy-3))
                score[collision] = -10.
            _,best,_,(i,j) = cv2.minMaxLoc(score)
            cx = (x-i+width/2)/renderer.width
            cy = (y-j+height/2)/renderer.height
            if best>-.85 and 0<=cx<=1 and 0<=cy<=1:
                ranked.append((best,dict(asset_key=key,width=width/renderer.width,
                                         x=cx,y=cy,angle=angle)))
    return [p for _,p in sorted(ranked,key=lambda item:-item[0])]


def lower_accent(rgb,eye,side):
    """A short outer lower lid only where the source has a darker edge."""
    outer,mid = eye[3 if side==0 else 5,:2],eye[4,:2]
    edge = mid-outer
    length = np.linalg.norm(edge)
    if length<11:
        return None
    direction = edge/length
    down = np.array([-direction[1],direction[0]])*(1 if side==0 else -1)
    sample = outer+np.linspace(0.,.72,12)[:,None]*edge
    offsets = np.arange(-4,8)
    xy = np.rint(sample[:,None]+down*offsets[None,:,None]).astype(int)
    if (xy<0).any() or (xy>=rgb.shape[1::-1]).any():
        return None
    light = rgb[xy[:,:,1],xy[:,:,0]].mean(2)
    ridge = np.median(light[:,-3:].mean(1)-light[:,:8].min(1))
    if ridge<.045:
        return None
    start = outer-1.5*down-.03*edge
    return start,start+direction*min(length*.53,16.)+2.4*down,float(np.clip(.95+ridge*2.,1.1,1.65))


def rim_word(renderer,limits,polygon,cut,axis):
    """Expose only the rounded white rim of the last ellipsis in stamp 57."""
    key = 'intl:MasterStamp:57:zh-Hans'
    if key not in renderer.assets:
        return None
    x,y,w,h = cv2.boundingRect(polygon)
    mask = np.zeros((h,w),np.uint8)
    cv2.fillConvexPoly(mask,np.int32(polygon-[x,y]),1)
    yy,xx = np.nonzero(mask)
    xx,yy = xx+x,yy+y
    depth = (yy-cut[1])*axis[0]-(xx-cut[0])*axis[1]
    target = .49*depth.max()
    desired = np.clip(.011*w*h,14,50)
    choices = []
    for width in (166,224,282,340):
        if width<limits.minimum(key)*renderer.width:
            continue
        sprite = renderer.sprite(key,width,180.)
        sh,sw = sprite.shape[:2]
        sy,sx = np.nonzero(sprite[:,:,3]>.9)
        if not len(sx):
            continue
        tip_y = int(np.median(sy[sx<=sx.min()+2]))
        for row in np.arange(-6,7,3):
            top = round(cut[1]+target+row)-tip_y
            for inset in range(3,14):
                left = x+w-inset
                use = (xx>=left)&(yy>=top)&(yy<top+sh)
                pixels = sprite[yy[use]-top,xx[use]-left]
                if len(pixels)<8:
                    continue
                # Premultiplied RGB. Do not mistake a transparent edge for
                # white, or allow the purple core to leak into the iris.
                pale = pixels[:,:3].min(1)
                if np.any(pixels[:,3]-pale>.14):
                    continue
                visible = pale>.78
                if visible.sum()<8:
                    continue
                levels = depth[use][visible]
                if levels.min()<1.:
                    continue
                loss = abs(visible.sum()-desired)+abs(levels.mean()-target)+.02*width
                pos = ((left+sw/2)/renderer.width,(top+sh/2)/renderer.height)
                if 0<=pos[0]<=1 and 0<=pos[1]<=1:
                    choices.append((loss,dict(asset_key=key,width=width/renderer.width,
                                              angle=180.,x=pos[0],y=pos[1])))
    return min(choices,key=lambda v:v[0])[1] if choices else None


def hair_pupil(renderer,limits,polygon,cut,axis,radius):
    """R00/R42. Fit the brown outline of the outer hair curl of stamp 8.

    The coordinates describe the *material* at width 500, never an input face.
    Rank projected pixels below the upper shadow without rasterising hundreds
    of full-size rotations. Only a whole stamp may be emitted.
    """
    key = 'intl:MasterStamp:8:zh-Hans'
    asset = renderer.assets.get(key)
    if asset is None or asset.text or asset.capacity is not None or radius<9:
        return None
    down = np.array([-axis[1],axis[0]])
    x,y,w,h = cv2.boundingRect(polygon)
    mask = np.zeros((h,w),np.uint8)
    cv2.fillConvexPoly(mask,np.int32(polygon-[x,y]),1)
    iy,ix = np.nonzero(mask)
    xy = np.column_stack((ix+x,iy+y))
    depth = (xy-cut)@down
    xy = xy[depth>=0]
    lateral = (xy-cut)@axis
    depth = (xy-cut)@down
    if len(xy)<20:
        return None
    ideal = (lateral/(radius*.62))**2+((depth-.14*radius)/(.91*radius))**2<=1
    src = asset.rgba
    sh,sw = src.shape[:2]
    # Reject lighter neighbouring hair and the uniform.
    dark = src[:,:,3]*np.clip((.56-src[:,:,:3].mean(2))/.23,0.,1.)
    atlas = np.dstack((dark,src[:,:,3]-dark))
    best = None
    for factor in (29,36,44,52):
        width = min(renderer.width,round(factor*radius))
        if width<limits.minimum(key)*renderer.width:
            continue
        for turn in (-12,-6,0,6,12,18,24,30,36):
            theta = np.radians(turn)-np.arctan2(axis[1],axis[0])
            rot = np.array([[np.cos(theta),np.sin(theta)],[-np.sin(theta),np.cos(theta)]])
            # Tip of the leftmost lock and its shadow.
            anchor = np.array([34.,391.])*sw/500
            local = (xy-cut)@rot*(sw/width)
            taps = np.array([a*axis+b*down for a in (-.48,-.28,-.08,.12,.32,.52,.72)
                             for b in (.62,.8,1.,1.18)])*radius
            samples = np.float32(local[None]+(anchor-taps@rot*(sw/width))[:,None])
            ink,pale = cv2.remap(atlas,samples,None,cv2.INTER_LINEAR).transpose(2,0,1)
            loss = (np.abs(ink-ideal)+ink*(~ideal)+pale*8.)[:,lateral<.96*radius].sum(1)/max(1,ideal.sum())
            for i in np.argsort(loss):
                pos = cut+taps[i]-rot@(anchor-[sw/2,sh/2])*(width/sw)
                cx,cy = pos/[renderer.width,renderer.height]
                if 0<=cx<=1 and 0<=cy<=1:
                    if best is None or loss[i]<best[0]:
                        best = loss[i],dict(asset_key=key,x=cx,y=cy,width=width/renderer.width,
                                             angle=float(np.degrees(theta)))
                    break
    return best[1] if best is not None and best[0]<.82 else None


def restore_gradient(renderer,limits,ink,polygon,cut,axis,left):
    """Rebuild a coloured strip with the physical left edge of the same theme."""
    key = ink['asset_key']
    (x,y,r,b),base = renderer.raster(ink)
    mask = np.zeros((b-y,r-x),np.uint8)
    cv2.fillConvexPoly(mask,np.int32(polygon-[x,y]),1)
    j,i = np.nonzero(mask)
    use = (i+x>=left)&((j+y-cut[1])*axis[0]-(i+x-cut[0])*axis[1]>=-1)
    if use.sum()<12:
        return None
    j,i = j[use],i[use]
    target = base[j,i,:3]
    dx = i+x-left
    yy = j+y
    sh,sw = renderer.assets[key].rgba.shape[:2]
    best = None
    for scale in (.85,1.,1.24,1.55):
        width = max(round(ink['width']*renderer.width*scale),
                    int(np.ceil(limits.minimum(key)*renderer.width)))
        height = round(width*sh/sw)
        cx = (left+width/2)/renderer.width
        if cx>1 or width>renderer.width or height<=np.ptp(yy)+3:
            continue
        for angle in (0.,180.):
            # Use the same centre sampling as the native background renderer.
            top = np.arange(yy.max()-height+3,yy.min()-1)
            sy = ((yy[None,:]-top[:,None]+.5-height/2)*sw/width+(sh-1)/2)
            sx = np.broadcast_to((dx+.5)*sw/width-.5,sy.shape)
            if angle:
                sx,sy=sw-1-sx,sh-1-sy
            rgb = cv2.remap(renderer.assets[key].rgba,np.float32(sx),np.float32(sy),
                            cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)[:,:,:3]
            err = np.abs(rgb-target)
            loss = err.mean((1,2))+.32*err.max((1,2))
            k = np.argmin(loss)
            cy = (top[k]+height/2)/renderer.height
            if 0<=cy<=1 and (best is None or loss[k]<best[0]):
                best = loss[k],dict(asset_key=key,x=cx,y=cy,width=width/renderer.width,angle=angle)
    return best[1] if best is not None and best[0]<.065 else None


def lower_bead(renderer,limits,polygon,cut,axis,radius,side):
    """Project the isolated top dot of the native vertical ellipsis (stamp 13).

    Only the first dot may enter the aperture. All remaining artwork must
    disappear under the same counted perimeter covers as the iris pigment.
    """
    key = 'intl:MasterStamp:13:zh-Hans'
    if key not in renderer.assets or renderer.assets[key].capacity is not None or radius<5:
        return None
    down = np.array([-axis[1],axis[0]])
    span = np.ptp(polygon@axis)
    depth = np.max((polygon-cut)@down)
    if depth<radius+4:
        return None
    x,y,w,h = cv2.boundingRect(polygon)
    mask = np.zeros((h,w),np.uint8)
    cv2.fillConvexPoly(mask,np.int32(polygon-[x,y]),1)
    iy,ix = np.nonzero(mask)
    points = np.column_stack([ix+x,iy+y])
    below = (points-cut)@down
    target = cut+axis*side*.21*span+down*.73*depth
    want = np.clip(.11*span,3.6,6.)
    width = max(round(want*370/18),int(np.ceil(renderer.width*limits.minimum(key))))
    if width>renderer.width:
        return None
    # Material-space centre of the first dot, at the original 370x408 size.
    anchor = np.array([41.,35.])-[185,204]
    best = None
    for turn in (5,12,20,28,36,49,64):
        theta = np.arctan2(axis[1],axis[0])+np.radians(turn)
        rot = np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
        angle = round(float(-np.degrees(theta)),2)
        sprite = renderer.sprite(key,width,angle)
        sh,sw = sprite.shape[:2]
        dot = rot@anchor*width/370+[sw/2,sh/2]
        for offset in (0.,-.09,.09,-.17,.17,-.29,.29,-.42,.42):
            for retreat in range(-2,round(.39*depth)+1):
                pos = target+offset*span*axis+retreat*down
                left,top = np.rint(pos-dot).astype(int)
                cx,cy = (left+sw/2)/renderer.width,(top+sh/2)/renderer.height
                if not (0<=cx<=1 and 0<=cy<=1):
                    continue
                local = points-[left,top]
                ok = ((local>=0)&(local<[sw,sh])).all(1)
                hit = np.zeros(len(points))
                hit[ok] = sprite[local[ok,1],local[ok,0],3]
                visible = hit>.30
                area = hit.sum()
                if area<5 or area>1.12*want**2 or np.any(below[visible]<.66*radius):
                    continue
                if np.max(np.linalg.norm(points[visible]-pos,axis=1))>want*.80+1:
                    continue
                distance = cv2.pointPolygonTest(polygon,tuple(dot+[left,top]),True)
                if distance<.48*want:
                    continue
                loss = abs(area-.75*want**2)+.16*retreat+abs(offset)*10
                if best is None or loss<best[0]:
                    best = loss,dict(asset_key=key,x=float(cx),y=float(cy),
                                     width=width/renderer.width,angle=angle)
    return best[1] if best else None


def inner_reflection(renderer,limits,ink,polygon,cut,axis,radius,*,stamp_width=224):
    """Trap a white ellipsis rim between two real strips of iris colour."""
    key = 'intl:MasterStamp:57:zh-Hans'
    if key not in renderer.assets or radius<9:
        return None
    down = np.array([-axis[1],axis[0]])
    depth = (polygon-cut)@down
    target = cut+.44*depth.max()*down+1.21*radius*axis
    width = max(stamp_width,int(np.ceil(limits.minimum(key)*renderer.width)))
    sprite = renderer.sprite(key,width,180.)
    sh,sw = sprite.shape[:2]
    sy,sx = np.nonzero(sprite[:,:,3]>.8)
    if not len(sx):
        return None
    edge = sx.min()
    mid = int(np.median(sy[sx<=edge+1]))
    # Smaller ellipses have a narrower white outline. Never expose the
    # purple centre to meet a target highlight area.
    exposed = 2 if width<178 else 3
    band = sprite[:,:edge+exposed]
    if (band[:,:,3]-band[:,:,:3].min(2)>.14).any():
        return None
    for offset in (0,-2,-4):
        left = round(target[0])+offset-edge
        top = round(target[1])-mid
        yy,xx = np.nonzero(band[:,:,3]>.4)
        if len(xx)<6 or any(cv2.pointPolygonTest(polygon,(float(left+i),float(top+j)),True)<2.5
                           for j,i in zip(yy,xx)):
            continue
        pose = dict(asset_key=key,width=width/renderer.width,angle=180.,
                    x=(left+sw/2)/renderer.width,y=(top+sh/2)/renderer.height)
        if not (0<=pose['x']<=1 and 0<=pose['y']<=1):
            continue
        strip = restore_gradient(renderer,limits,ink,polygon,cut,axis,left+edge+exposed)
        if strip is not None:
            return pose,strip
    return None


def eye_signal(rgb,polygon,axis,cut,spot):
    """R00/R42. Estimate pupil and glint in units of visible iris width."""
    down = np.array([-axis[1],axis[0]])
    width = float(np.ptp(polygon@axis))
    yy,xx = np.mgrid[-48:65,-50:51]
    xy = cut+(yy[:,:,None]*down+xx[:,:,None]*axis)*(width/100.)
    luma = cv2.remap(rgb,np.float32(xy),None,cv2.INTER_LINEAR).mean(2)
    smooth = cv2.GaussianBlur(luma,(0,0),2.)
    bounded = np.zeros(luma.shape,np.uint8)
    local = (polygon-cut)@np.array([axis,down]).T*(100/width)+[50,48]
    cv2.fillConvexPoly(bounded,np.int32(local),1)
    # Seek a central trough flanked by brighter iris on both sides.
    left = np.roll(smooth,21,axis=1)
    right = np.roll(smooth,-21,axis=1)
    response = .6*np.minimum(left,right)+.2*(left+right)-smooth
    in_core = (abs(xx)<=16)&(yy>=6)&(yy<=46)&(bounded>0)
    if not in_core.any():
        return None
    score = np.where(in_core,response-.001*abs(xx),-1.)
    y,x = np.unravel_index(score.argmax(),score.shape)
    strength = response[y,x]
    scan = smooth[y-4:y+5].mean(0)
    halves = []
    for ray in (scan[x::-1],scan[x:]):
        threshold = ray[0]+.58*(ray[21]-ray[0])
        halves.append(int(np.argmax(ray[:22]>=threshold)))
    # Match a local bright blob near the observed highlight, not the sclera.
    delta = smooth-cv2.GaussianBlur(luma,(0,0),10.)
    near = (np.linalg.norm(xy-spot,axis=2)<.21*width)&(bounded>0)&(abs(xx)<40)
    if not near.any():
        return None
    jy,jx = np.unravel_index(np.where(near,delta,-1).argmax(),delta.shape)
    peak = float(delta[jy,jx])
    blob = (delta>max(.018,peak*.45))&((xx-xx[jy,jx])**2+(yy-yy[jy,jx])**2<17**2)&(bounded>0)
    # A reflection in the opposite lower quadrant is usually weaker.
    lower = (xx>=16)&(xx<=34)&(yy>16)&(yy<49)&(bounded>0)
    secondary = float(np.max(delta[lower],initial=0.))
    return dict(secondary=round(secondary,3),pupil_depth=int(yy[y,x]),pupil_shift=int(xx[y,x]),prominence=round(float(strength),3),
                span=sum(halves),glint_peak=round(peak,3),glint_area=int(blob.sum()),
                glint_x=int(xx[jy,jx]),glint_y=int(yy[jy,jx]))


def paired_eye_details(irises):
    """Share scale evidence across two eyes, never copy one gaze to the other."""
    profiles = [eye[-1] for eye in irises]
    signals = [p.get('observed') for p in profiles]
    if any(not s or s['prominence']<.055 or s['glint_peak']<.022 or
           not 8<=s['span']<=41 or s['glint_area']<14 for s in signals):
        # A washed-out pupil can fail the gaze test even when two
        # reflections are measurable. Share lighting, never pupil position.
        if len(signals)==2 and all(s and s['glint_peak']>=.022 and s['glint_area']>=60 for s in signals):
            strong = max(signals,key=lambda s:s['glint_peak'])
            for profile,s,other in zip(profiles,signals,reversed(signals)):
                area = .55*s['glint_area']+.45*other['glint_area']
                profile['catchlight_fraction'] = float(np.clip(np.sqrt(4*area/np.pi)*.011,.16,.215))
                if (s['glint_peak']<.5*strong['glint_peak'] and strong['glint_peak']>.12
                        and abs(strong['glint_x'])>=15):
                    profile['light_side'] = int(np.sign(strong['glint_x']))
        return
    for profile,s,other in zip(profiles,signals,reversed(signals)):
        def paired(key):
            return .67*s[key]+.33*other[key]
        # Distribute a limited number of native pixels between dark core,
        # shadow and lower colour. Do not map mood labels to fixed eye shapes.
        factor = (.93+.022*(paired('span')-26)+.42*(paired('prominence')-.22)
                  +.12*(profile['contrast']-.5))
        # Saturated source glints survive the tiny card better with some
        # exaggeration. Faint or diffuse ones should leave more iris visible.
        diameter = np.sqrt(4*paired('glint_area')/np.pi)
        gain = .78+.54*min(1.,paired('glint_peak')/.33)
        profile['response'] = dict(
            scale=float(np.clip(factor,.80,1.13)),
            sink=float(np.clip(.52*(paired('pupil_depth')-17),-3.,13.))*.01,
            shift=float(np.clip(.76*s['pupil_shift'],-9.,9.))*.01,
            glint_fraction=float(np.clip(diameter*gain,13.,26.))*.01,
            reflection_width=int(np.clip(145+480*paired('secondary'),160,255)))


def brow_ridge(rgb,brow,axis,gap):
    """Fit the upturned inner end only on a continuous, steep, dark brow.

    Points are ordered from temple to nose. Look just beyond the inner
    landmark, stopping at the first gap rather than following stray hair.
    """
    down = np.array([-axis[1],axis[0]])
    a,b = brow[[0,2],:2]
    if (b-a)@down<.11*gap:
        return None
    t = np.linspace(.12,1.42,27)
    q = np.arange(-.095,.096,.005)
    ray = a+t[:,None]*(b-a)
    ray -= np.maximum(t-1.,0.)[:,None]*((b-a)@down)*down
    xy = ray[:,None]+down*q[None,:,None]*gap
    light = cv2.remap(rgb,np.float32(xy),None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).mean(2)
    ridge = .5*(light[:,:-18]+light[:,18:])-light[:,9:-9]
    best = (ridge-.9*abs(q[9:-9])).argmax(1)
    dark = ridge[np.arange(len(t)),best]
    shift = q[best+9]
    middle = (t>=.24)&(t<1.)
    if np.median(dark[middle])<.18 or np.mean(dark[middle]>.10)<.80:
        return None
    inner = np.flatnonzero(t>=1.)
    stop = next((i for i in inner if dark[i]<.11),len(t))
    if stop-inner[0]<4:
        return None
    peak = inner[0]+int(np.argmax(shift[inner[0]:stop]))
    if shift[peak]-shift[stop-1]<.01 or stop-1-peak<2:
        return None
    start = np.flatnonzero(dark>.12)[0]
    path = ray+shift[:,None]*gap*down
    thickness = gap*float(np.clip(.012+.038*np.median(dark[middle]),.018,.033))
    return path[start],path[peak],path[stop-1],thickness
