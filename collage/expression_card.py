"""R00/R09/R10/R35/R42. Single-face expression study with intact game layers."""
from collections import Counter
import math

import cv2
import numpy as np

from .convex_parts import compile_convex_part, ConvexPartInfeasible
from .portrait_geometry import eye_apertures
from .expression_details import chin_band, lip_curve, lip_opening, nose_stroke
from .portrait_geometry import _head_axes
from .iris_light import (aperture_light, brow_ridge, eye_signal, gradient_candidates, hair_pupil, inner_reflection, iris_palette,
                         lower_accent, lower_bead, paired_eye_details, restore_gradient, shadow_candidates)
from .limits import SizeLimits
from .part_cleanup import remove_fully_hidden, reuse_eye_paper
from .portrait_hair_tone import fit_hair_tone
from .portrait_semantics import structure_from_faces
from .portrait_strokes import _tapered_mark, _band
from .primitives import choose_background_pair, composite_bundle, rectangle_layers
from .render import Renderer


def frame_expression(source, mask, hints):
    """One similarity transform, based on the eye gap and visible chin."""
    eyes = sorted((f['center'] for f in hints.get('features',()) if f['role']=='eye'),key=lambda p:p[0])
    axes = _head_axes(hints)
    if axes is None:
        return source,mask,hints,dict(applied=False,reason='No supported eye axis')
    h,w = mask.shape
    points = hints['keypoints'].copy()
    center,_,gap = axes
    single = len(eyes)==1
    if single:
        x,y,fw,fh = hints['face_box']
        # A foreshortened mouth can confuse the landmark network. A
        # weak chin is usable only if it agrees with the actual outline.
        if fh<20 or points[2,2]<.15 or not (y+.62*fh<points[2,1]<y+1.15*fh):
            return source,mask,hints,dict(applied=False,reason='Ambiguous profile geometry')
        above = .46*fh
        below = max(points[2,1]-center[1],y+fh-center[1])
    else:
        above = center[1]-points[5:11,1].min()
        below = points[:5,1].max()-center[1]
    if gap<12 or below<.45*gap or (not single and
            (points[2,2]<.32 or min(points[[0,4],2])<.24 or max(points[[0,4],2])<.45)):
        return source,mask,hints,dict(applied=False,reason='Insufficient landmark support')
    zoom = min(.247*w/gap,.565*h/below,.30*h/max(1.,above))
    offset = np.array([.50*w,.382*h])-zoom*center
    mat = np.float32([[zoom,0,offset[0]],[0,zoom,offset[1]]])
    image = cv2.warpAffine(source,mat,(w,h),borderValue=(1.,1.,1.))
    keep = cv2.warpAffine(np.uint8(mask),mat,(w,h),flags=cv2.INTER_NEAREST)>0
    points[:,:2] = points[:,:2]*zoom+offset
    x,y,fw,fh = hints['face_box']
    box = [*(np.array([x,y])*zoom+offset),*(np.array([x+fw,y+fh])*zoom+offset),hints['face_score']]
    result = structure_from_faces(image,keep,[dict(keypoints=points,bbox=box)])
    if result['status']!='source_supported' or sum(f['role']=='eye' for f in result['features'])!=len(eyes):
        return source,mask,hints,dict(applied=False,reason='Crop lost facial support')
    result['cache_key'] = hints.get('cache_key')
    return image,keep,result,dict(applied=True,mode='expression',visible_eyes=len(eyes),input_affine=mat.tolist(),
                                full_body_preserved=False,framed_eye_gap=float(gap*zoom))


def _oval(center, rx, ry, tilt, n=10):
    angles = np.arange(n)*2*np.pi/n
    basis = np.array([tilt,[-tilt[1],tilt[0]]])
    return np.float32(center+np.c_[rx*np.cos(angles),ry*np.sin(angles)]@basis)


def _pupil_corner(asset, key, width, tip, axis, size):
    """Set the lowest corner of a whole dark sheet at the pupil tip."""
    down = np.array([-axis[1],axis[0]])
    local_x = (axis+down)/math.sqrt(2)
    local_y = (down-axis)/math.sqrt(2)
    height_ratio = asset.rgba.shape[0]/asset.rgba.shape[1]
    center = tip-.5*width*size[0]*(local_x+height_ratio*local_y)
    return dict(asset_key=key,x=center[0]/size[0],y=center[1]/size[1],width=width,
                angle=-math.degrees(math.atan2(local_x[1],local_x[0])))


def _iris(rgb, poly, eye):
    """Find the dark/chromatic centre within the aperture, ignoring the lid."""
    a,m,b = eye[:3,:2]
    axis = (b-a)/np.linalg.norm(b-a)
    down = np.array([-axis[1],axis[0]])
    height = np.ptp(poly@down)
    width = np.ptp(poly@axis)
    if min(height,width)<8 or height<.19*width:
        return None
    reg = np.zeros(rgb.shape[:2],np.uint8)
    cv2.fillConvexPoly(reg,np.int32(poly),1)
    y,x = np.nonzero(reg)
    if len(x)<8:
        return None
    xy = np.c_[x,y]
    values = rgb[y,x]
    along = xy@axis
    z = (xy@down-(poly@down).min())/height
    light = values.mean(1)
    # Measure each eye in its own frame. Subtract the local colour cast so a
    # warm sclera doesn't pull the pupil back towards the aperture centre.
    low,high = np.quantile(light,[.08,.92])
    chroma = np.ptp(values,axis=1)
    excess = np.maximum(0.,chroma-np.quantile(chroma,.20))
    weight = np.maximum(0.,high-light-.09*(high-low)) + .7*excess
    weight *= (z>.21)&(z<.89)
    if weight.sum()<2:
        return None
    shift = np.average(along,weights=weight)
    spread = np.sqrt(np.average((along-shift)**2,weights=weight))
    contrast = float(np.clip((high-low-.16)/.61,0,1))
    radius = min(max(1.87*spread,.22*width),(.29+.07*contrast)*width,.65*height)
    # A faint iris can bleed into a warm sclera. Bound its lower edge by
    # observed dark pixels instead of filling the entire landmark opening.
    fade = np.clip((.28-contrast)/.20,0.,1.)
    radius *= 1-.20*fade
    level = np.clip(np.average(z,weights=weight),.36,.58)
    center = shift*axis+((poly@down).min()+level*height)*down
    depth = .45+.1*min(1.,contrast*2.)-.10*fade
    if contrast<.24 and width>1.6*height:
        # Keep the upper edge under the lid when fitting a shallow, pale
        # eye to the narrowest calibrated strokes.
        radius *= .86
        center -= .04*height*down
        depth *= .9
    _,pts = cv2.intersectConvexConvex(_oval(center,radius,depth*height,axis,16),poly.astype(np.float32))
    if pts is None:
        return None
    polygon = cv2.convexHull(pts)[:,0]
    inside = (abs(along-shift)<radius*.85)&(z>.31)&(z<.88)
    if inside.sum()<8:
        return None
    colour = np.median(values[inside],axis=0)
    bright = (abs(along-shift)<radius*.78)&(z>.15)&(z<.62)&(light>np.median(light[inside])+.10)
    glint = None
    if bright.sum()>=3:
        peak = xy[np.argmax(np.where(bright,light,-1.))]
        spot = .75*xy[bright & (np.linalg.norm(xy-peak,axis=1)<.35*radius)].mean(0)+.25*center
        extent = cv2.pointPolygonTest(polygon,tuple(spot),True)
        if extent>2:
            glint = _oval(spot,min(.25*radius,extent*.8),min(.18*radius,extent*.7),axis,6)
    if glint is None and high-low>.12:
        # A clipped catchlight often lands in the sclera. Look for the
        # brightest supported *interior* patch, away from the canthi.
        interior = (abs(along-shift)<.63*radius)&(z>.19)&(z<.52)
        if interior.any():
            peak = xy[np.argmax(np.where(interior,light,-1.))]
            spot = center+.68*(peak-center)
            if cv2.pointPolygonTest(polygon,tuple(spot),True)>2:
                glint = _oval(spot,.17*radius,.13*radius,axis,6)
    # Keep the shadow shallow when its lower rim is already dark. A deep
    # band merges with the pupil and leaves no distinct direction of gaze.
    shade = float(np.clip(.15+.135*contrast+.06*(1-low),.20,.34))
    profile = dict(contrast=contrast,shade=shade,openness=float(height/width),
                   horizontal=float((shift-(poly@axis).min())/width),vertical=float(level))
    return polygon,center,axis,height,colour,glint,profile


def _inset_glint(poly,spot,cut,axis,side,span):
    """Fit the whole white glint inside the iris and below the upper lash."""
    down = np.array([-axis[1],axis[0]])
    # Search in the eye frame. Moving a clipped spot towards the iris
    # centre alone can push its dark masks into the lower reflection.
    depth = (spot-cut)@down
    lateral = (spot-cut)@axis
    for diameter in (side,.88*side,.75*side):
        best = None
        for dx in np.linspace(0.,.70,8):
            x = lateral*(1-dx)
            for y in np.linspace(-.28*diameter,min(-.30*span,depth),10):
                pt = cut+x*axis+y*down
                margin = cv2.pointPolygonTest(poly,tuple(pt),True)
                if margin<.53*diameter+1.5:
                    continue
                loss = (x-lateral)**2+(y-depth)**2
                if best is None or loss<best[0]:
                    best = loss,pt
        if best is not None:
            return best[1],diameter
    # If a shallow aperture cannot hold the full spot, keep its tip
    # inside the iris instead of cutting it away with the convex covers.
    anchor = spot-down*max(0.,depth+.31*side)
    for f in (.25,.5,.75,1.):
        pt = anchor+f*(poly.mean(0)-anchor)
        margin = cv2.pointPolygonTest(poly,tuple(pt),True)
        if margin>.42*side+1.:
            return pt,.75*side
    return anchor,side


def _jaw_path(points):
    """Round each turn while keeping the source's left/right asymmetry."""
    path = [points[0]]
    for index,(prev,p,nxt) in enumerate(zip(points,points[1:],points[2:])):
        a = p+.28*(prev-p)
        b = p+.28*(nxt-p)
        for t in ((0.,1/3,2/3,1.) if index==1 else (0.,.5,1.)):
            path.append((1-t)**2*a+2*t*(1-t)*p+t*t*b)
    path.append(points[-1])
    return np.asarray(path)


def _edge_pair(assets,black,paper,minimum,a,b,thickness,size):
    """Use a real full edge for the stroke, so no end cover is needed."""
    vec = b-a
    length = np.linalg.norm(vec)
    unit = vec/length
    normal = np.array([-unit[1],unit[0]])
    h,w = assets[black].rgba.shape[:2]
    center = (a+b)*.5
    # At exact horizontal/vertical half-pixels, roundoff at the two
    # independent quad edges can drop a whole pixel row or column.
    if 0. in unit:
        center = center+normal*.01
    # Prefer the long edge. A rotated short edge also works, but its
    # unused depth is larger and can run into the opposite eye.
    for ratio,turn in ((1.,0.),(h/w,90.)):
        width = (length+1.)/ratio
        if width < minimum*size[0] or width*1.07>size[0]:
            continue
        depth = width*(h/w if turn==0 else 1.)
        if thickness>=depth:
            continue
        angle = turn-math.degrees(math.atan2(unit[1],unit[0]))
        for sign in (-1,1):
            group = []
            for key,scale,offset in ((black,1.,0.),(paper,1.07,thickness)):
                pos = (center+sign*normal*(offset+(scale*depth-thickness)*.5))/size
                group.append(dict(asset_key=key,x=float(pos[0]),y=float(pos[1]),
                                  width=float(scale*width/size[0]),angle=angle))
            if all(0<=p['x']<=1 and 0<=p['y']<=1 for p in group):
                yield group
        return


class Face:
    def __init__(self, renderer, sizes, budget):
        self.r = renderer
        self.sizes = sizes
        self.limits = SizeLimits(renderer.assets,sizes)
        self.black,self.paper = choose_background_pair(renderer.assets)
        self.layers = []
        self.protected = []
        self.allow_hair = True
        self.shadow_source = None
        self.budget = budget
        self.canvas = renderer.blank()
        self.size = (renderer.width,renderer.height)

    def add(self, group, role):
        for p in group:
            i=len(self.layers)
            self.layers.append(dict(p,z=i,uid=f'EXPR_{role}_{i}',component_role=role))
            self.r.paint(self.canvas,p)

    def pigment(self,polygon,keys,axis,cut,*,reflection=False,pupil=0.):
        """Align an enlarged original glyph's ink to a lower iris or tongue."""
        x,y,w,h = cv2.boundingRect(polygon)
        target = np.zeros((h,w),np.uint8)
        cv2.fillConvexPoly(target,np.int32(polygon-[x,y]),1)
        yy,xx = np.indices(target.shape)
        target = np.float32(target & ((xx+x-cut[0])*(-axis[1])+(yy+y-cut[1])*axis[0]>=0))
        if not target.any():
            return []
        if reflection:
            # The stamp's existing white outline can make a small reflected
            # arc opposite the catchlight. Prefer colour everywhere else.
            distance = cv2.distanceTransform(np.pad(target.astype(np.uint8),1),2,5)[1:-1,1:-1]
            lateral = (xx+x-cut[0])*axis[0]+(yy+y-cut[1])*axis[1]
            depth = -(xx+x-cut[0])*axis[1]+(yy+y-cut[1])*axis[0]
            core = (lateral>.27*w)&(depth>.20*depth[target>0].max())
            highlight = np.float32((target>0)&core&(distance<.045*w))
        candidates = []
        for key in keys:
            asset = self.r.assets[key]
            narrow = pupil>0 and not reflection and asset.rgba.shape[0]/asset.rgba.shape[1]<.15
            weights = target
            if narrow:
                # A thin word's counters can cut a bright stripe across a
                # pale iris. Rate the middle band *below* the dark pupil,
                # ignoring the area that black corners will cover.
                dx = (xx+x-cut[0])*axis[0]+(yy+y-cut[1])*axis[1]
                dy = (yy+y-cut[1])*axis[0]-(xx+x-cut[0])*axis[1]
                edge = np.maximum(0.,abs(dx)-.58*pupil)
                visible = (dy>pupil*.87-edge)
                weights = np.float32(target*visible*(1+2*np.exp(-((dy-pupil*1.3)/(.2*h))**2)))
            for width in ((450,540,630,710,784,812) if narrow else (265,382,514,648,784)):
                if width < self.limits.minimum(key)*self.r.width:
                    continue
                for angle in (0.,90.,180.,270.):
                    sprite = self.r.sprite(key,width,angle)
                    ink = np.float32(np.linalg.norm(sprite[:,:,:3]-asset.color,axis=2)<.14)
                    ink *= sprite[:,:,3]
                    white = np.float32(sprite[:,:,:3].min(2)>.80)
                    ink -= white*.8
                    padded = np.pad(ink,((h,h),(w,w)))
                    score = cv2.matchTemplate(padded,weights,cv2.TM_CCORR)/max(1.,weights.sum())
                    if reflection and highlight.sum()>4:
                        gleam = cv2.matchTemplate(np.pad(white,((h,h),(w,w))),highlight,cv2.TM_CCORR)
                        score += .14*gleam/highlight.sum()
                    v,u = np.ogrid[:score.shape[0],:score.shape[1]]
                    cx = x+w+sprite.shape[1]*.5-u
                    cy = y+h+sprite.shape[0]*.5-v
                    score -= .00024*np.hypot(cx-cut[0],cy-cut[1])+.00017*width
                    score[(cx<0)|(cx>self.r.width)|(cy<0)|(cy>self.r.height)]=-1.
                    for other in self.protected:
                        ox,oy,ow,oh = cv2.boundingRect(other)
                        hits = ((cx+sprite.shape[1]/2>ox-3)&(cx-sprite.shape[1]/2<ox+ow+3)&
                                (cy+sprite.shape[0]/2>oy-3)&(cy-sprite.shape[0]/2<oy+oh+3))
                        score[hits]=-1.
                    _,value,_,(i,j) = cv2.minMaxLoc(score)
                    if value>.05:
                        pose = dict(asset_key=key,x=cx[0,i]/self.r.width,y=cy[j,0]/self.r.height,
                                    width=width/self.r.width,angle=angle)
                        candidates.append((value,pose))
        return [p for _,p in sorted(candidates,key=lambda row:-row[0])[:10]]

    def _mask_tail(self, ink, polygon, *extra):
        """Close the four sides of an oversized word with counted paper.

        Cover the long tails first. Only the central strip then needs covering
        on the other axis. The convex compiler cuts the remaining small box.
        """
        boxes = []
        for p in (ink,*extra):
            (l,t,_,_),sprite = self.r.raster(p)
            x,y,w,h = cv2.boundingRect(np.uint8(sprite[:,:,3]>0))
            boxes.append((l+x,t+y,l+x+w,t+y+h))
        boxes = np.array(boxes)
        lo,hi = boxes[:,:2].min(0),boxes[:,2:].max(0)
        left,top,w,h = cv2.boundingRect(polygon)
        start = np.array([left,top])
        stop = start+[w,h]
        covers = []
        sh,sw = self.r.assets[self.paper].rgba.shape[:2]
        for dim in ((1,0) if extra and self.protected and (len(extra)>4 or hi[1]-lo[1]>250) else np.argsort(hi-lo)[::-1]):
            j = 1-dim
            span = hi[j]-lo[j]+3
            for edge,sign,reach in ((start[dim],-1,start[dim]-lo[dim]),
                                    (stop[dim],1,hi[dim]-stop[dim])):
                if reach<=0:
                    continue
                choices = []
                for turn,ratio in [(0,np.array([1.,sh/sw])),(90,np.array([sh/sw,1.]))]:
                    width = max(span/ratio[j],(reach+2)/ratio[dim],self.limits.minimum(self.paper)*self.size[0])
                    pos = .5*(lo+hi)
                    pos[dim] = edge+sign*width*ratio[dim]*.5
                    if width<=self.size[0] and 0<=pos[dim]<=self.size[dim]:
                        half = width*ratio*.5+1.
                        hit = any(np.all(pos+half>old.min(0)) and np.all(pos-half<old.max(0))
                                  for old in self.protected)
                        choices.append((hit,width,turn,pos))
                if not choices:
                    return None
                _,width,turn,pos = min(choices,key=lambda item:item[:2])
                covers.append(dict(asset_key=self.paper,x=pos[0]/self.size[0],y=pos[1]/self.size[1],
                                   width=width/self.size[0],angle=turn))
            lo[dim],hi[dim] = start[dim],stop[dim]
        return [ink,*extra,*covers]

    def _round_glint(self,spot,axis,side,light_key=None):
        """Three paper tips round the bottom without cutting into the iris."""
        from .portrait_geometry import _clip_rect_edge
        down = np.array([-axis[1],axis[0]])
        angle = -math.degrees(math.atan2(axis[1],axis[0]))
        width = self.limits.minimum(self.black)
        light_key = light_key or self.paper
        layers = [_pupil_corner(self.r.assets[light_key],light_key,
                  self.limits.minimum(light_key),spot+side*(dx*axis+dy*down),axis,self.size)
                  for dx,dy in ((-.21,.437),(0.,.50),(.21,.437))]
        ratio = self.r.assets[self.black].rgba.shape[0]/self.r.assets[self.black].rgba.shape[1]
        for sign in (-1,1):
            corner = spot+side*(sign*.50*axis+.15*down)
            pos = (corner+.5*width*self.size[0]*(sign*axis-ratio*down))/self.size
            layers.append(dict(asset_key=self.black,x=pos[0],y=pos[1],width=width,angle=angle))
            layers.append(_pupil_corner(self.r.assets[self.black],self.black,width,
                          spot+side*(sign*.56*axis-.14*down),axis,self.size))
        layers.append(_clip_rect_edge(self.r.assets,self.black,spot-.49*side*down,
                                      width,angle,down,self.size))
        return layers

    def solid(self, polygon, role, colour, center, axis, height, glint=None, profile=None, *,
              lip_shade=.59, smooth_only=False):
        """Use a solid dark foundation, a real word at the lower rim and a paper glint."""
        from .portrait_palette import _select_layered_iris_palette
        node = dict(asset_key=self.black,polygon=polygon)
        if glint is not None:
            node['children']=[dict(asset_key=self.paper,polygon=glint)]
        if role in ('iris','open_lip') or np.ptp(colour)>.075:
            keys = _select_layered_iris_palette(self.r.assets,colour)
            if profile and np.ptp(colour)<.16 and colour[0]>max(colour[1:]):
                muted = [k for k,a in self.r.assets.items() if a.text and
                         a.color[0]>a.color[1]>a.color[2] and np.ptp(a.color)<.32]
                if muted:
                    keys = muted
            if role=='open_lip':
                # Warm illumination must not turn a tongue into a bright orange stripe.
                keys = [k for k,a in self.r.assets.items() if a.text and a.color[0]>.65 and
                        a.color[2]>=.25 and a.color[1]<.42]
            if keys:
                key = min(keys,key=lambda k: np.linalg.norm(self.r.assets[k].color-colour))
                down = np.array([-axis[1],axis[0]])
                pos = (center+down*.37*height)/self.size
                width = max(self.limits.minimum(key),np.ptp(polygon@axis)*1.15/self.r.width)
                node['native_overlays']=[dict(asset_key=key,x=pos[0],y=pos[1],width=width,
                                              angle=-math.degrees(math.atan2(axis[1],axis[0])))]
        variants = []
        if role=='iris' or node.get('native_overlays'):
            from .portrait_geometry import _clip_rect_edge
            down = np.array([-axis[1],axis[0]])
            cut = (center+down*height*(lip_shade-.5) if role=='open_lip' else
                   center+down*height*(profile['shade']-profile['vertical']))
            response = profile.get('response',{}) if profile else {}
            span = np.ptp(polygon@axis)
            shift = response.get('shift',0.)
            if role=='iris' and not response:
                # One clear pupil still carries gaze evidence when the
                # other eye has no glint. Keep its own measured direction.
                obs = profile.get('observed')
                if obs and obs['prominence']>.09 and 9<=obs['span']<=38:
                    shift = float(np.clip(obs['pupil_shift']*.006,-.075,.075))
            cut = cut+span*(response.get('sink',0.)*down+shift*axis)
            if glint is not None and not response:
                # Backlit eyes sometimes have only 3-4 pixels above the
                # colour boundary. Give the paper highlight a dark border
                # while preserving the majority of the lower gradient.
                room = cut@down-(polygon@down).min()
                need = min(.37*np.ptp(polygon@down),.23*span+1.5)
                cut += down*max(0.,need-room)
            pigments = []
            shaded = role=='iris' and profile.get('low_light')
            if shaded:
                pigments = shadow_candidates(self.r,self.limits,polygon,cut,axis,colour,self.protected)
                if self.shadow_source:
                    pigments = [p for p in pigments if p['asset_key']==self.shadow_source]
                if not pigments:
                    return False
            elif role=='iris':
                pigments = gradient_candidates(self.r,self.limits,polygon,cut,axis,colour,avoid=self.protected)
            elif role=='open_lip':
                # A smooth area of the native rose sheet avoids exposed
                # letters inside the mouth. Use exactly the same tail guards.
                pigments = gradient_candidates(self.r,self.limits,polygon,cut,axis,
                                               np.array([.92,.46,.58]),avoid=self.protected,allow_flat=True)
            radius = min(.29*height,.205*span)*response.get('scale',1.) if role=='iris' else 0.
            curl = hair_pupil(self.r,self.limits,polygon,cut,axis,radius) if pigments and self.allow_hair and not shaded else None
            if not smooth_only and not shaded:
                pigments.extend(self.pigment(polygon,keys,axis,cut,reflection=glint is not None,pupil=radius))
            highlight = None
            bead = None
            if role=='iris' and glint is not None and self.allow_hair and pigments:
                signal = profile.get('observed') or {}
                side = -1 if profile.get('light_offset',signal.get('glint_x',0))>0 else 1
                if shaded or signal.get('secondary',0)>.03:
                    bead = lower_bead(self.r,self.limits,polygon,cut,axis,radius,side)
            for ink in pigments:
                angle = -math.degrees(math.atan2(axis[1],axis[0]))
                plane = max(self.limits.minimum(self.black),1.2*np.ptp(polygon@axis)/self.r.width)
                cap = _clip_rect_edge(self.r.assets,self.black,cut,plane,angle,down,self.size)
                window = self._mask_tail(ink,polygon)
                if window is None:
                    continue
                overlays = [cap]
                if role=='iris':
                    # Preserve a coloured rim on each side of the detected pupil.
                    # Overlapping corners approximate a rounded pupil under
                    # the lid, leaving the bottom arc of the iris exposed.
                    for offset in (-.62,-.31,0.,.31,.62):
                        tip = cut+radius*(down*(1-.41*offset**2)+axis*offset)
                        overlays.append(_pupil_corner(self.r.assets[self.black],self.black,
                            self.limits.minimum(self.black),tip,axis,self.size))
                if role=='open_lip' and height>.5*np.ptp(polygon@axis) and lip_shade>.5:
                    # A sliver of ruled paper along the upper edge of an open smile.
                    overlays += rectangle_layers(self.r.assets,self.paper,self.black,
                        center-down*height*.39,np.ptp(polygon@axis)*.54,.075*height,angle+180,
                        max(self.limits.minimum(self.paper),self.limits.minimum(self.black)/1.07),self.size)
                if glint is not None and highlight is None:
                    spot = glint.mean(0)
                    # Track the highlight in the measured eye frame. The
                    # upper edge of its black masks must stay in the shadow.
                    side = max(4.,span*response['glint_fraction'] if response else .84*np.ptp(glint[:,0]))
                    signal = profile.get('observed') if profile else None
                    if signal and signal['glint_peak']>.09 and signal['glint_area']>35:
                        observed = center+down*height*(profile['shade']-profile['vertical'])
                        observed += span*.01*(axis*signal['glint_x']+down*signal['glint_y'])
                        spot = .2*spot+.8*observed
                        if not response:
                            side = max(4.,span*np.clip(.01*np.sqrt(4*signal['glint_area']/np.pi),.13,.23))
                    peak = signal['glint_peak'] if signal else 0.
                    if 'catchlight_fraction' in profile:
                        side = span*profile['catchlight_fraction']
                        if 'light_side' in profile:
                            spot = spot+axis*(profile['light_side']*.20*span-(spot-center)@axis)
                    side = min(.285*span,side*(1.+.20*min(1.,peak/.24)))
                    if shaded and 'light_offset' in profile:
                        spot = cut+span*profile['light_offset']*axis-.34*side*down
                        if profile['cool_reflection']:
                            side = min(.30*span,1.22*side)
                    spot,side = _inset_glint(polygon,spot,cut,axis,side,span)
                    blue = 'intl:MasterBackground:4:zh-Hans'
                    tint = blue if shaded and profile.get('cool_reflection') and blue in self.r.assets else None
                    highlight = self._round_glint(spot,axis,side,tint)
                if highlight:
                    overlays += highlight
                if all(0<=p['x']<=1 and 0<=p['y']<=1 for p in overlays):
                    if bead and self.r.assets[ink['asset_key']].kind=='background':
                        reflected = self._mask_tail(ink,polygon,bead)
                        if reflected:
                            variants.append(dict(asset_key=self.black,polygon=polygon,
                                native_overlays=overlays,window=reflected,bead=True,extra_count=1))
                        if self.protected:
                            tight = self._mask_tail(ink,polygon,bead,*overlays)
                            if tight:
                                variants.append(dict(asset_key=self.black,polygon=polygon,window=tight,
                                    bounded_stack=True,bead=True,extra_count=1))
                    if role=='iris' and not shaded and self.r.assets[ink['asset_key']].kind=='background':
                        rim = inner_reflection(self.r,self.limits,ink,polygon,cut,axis,radius,
                            stamp_width=response.get('reflection_width',224)) if glint is not None else None
                        strip = restore_gradient(self.r,self.limits,ink,polygon,cut,axis,
                                                 round(cut[0]+.96*radius)) if curl else None
                        for hair,light in ((True,True),(True,False),(False,True)):
                            if (hair and not strip) or (light and not rim):
                                continue
                            extra = [curl,strip] if hair else []
                            if light:
                                extra.extend(rim)
                            masked = self._mask_tail(ink,polygon,*extra)
                            if masked:
                                # Let the shadow hide the light centre of the lock.
                                shadow = _clip_rect_edge(self.r.assets,self.black,cut+1.2*down,
                                                         plane,angle,down,self.size)
                                variants.append(dict(asset_key=self.black,polygon=polygon,
                                    native_overlays=[shadow,*overlays[6:]] if hair else overlays,
                                    window=masked,hair=hair,rim=light,extra_count=len(extra)))
                    variants.append(dict(asset_key=self.black,polygon=polygon,native_overlays=overlays,window=window))
                    if role=='iris' and self.protected and self.r.assets[ink['asset_key']].kind=='background':
                        # Shorten the unused corners before the convex
                        # cuts so the restoring sheets fit between close eyes.
                        tight = self._mask_tail(ink,polygon,*overlays)
                        if tight:
                            variants.append(dict(asset_key=self.black,polygon=polygon,window=tight,
                                                 bounded_stack=True))
                if role=='open_lip' and len(overlays)>1 and 0<=cap['x']<=1 and 0<=cap['y']<=1:
                    variants.append(dict(asset_key=self.black,polygon=polygon,native_overlays=[cap],window=window))
        # Prefer matching the entire eye over taking the steepest colour
        # ramp if its outer strip would have a visible vertical seam.
        if role=='iris' and shaded:
            variants.sort(key=lambda v:not v.get('bead'))
        if role=='iris' and not shaded:
            variants.sort(key=lambda v:(not v.get('hair'),not v.get('bead'),not v.get('rim')))
            # If an oversized donor would cover another eye, keep the
            # pupil and upper shade on an intact paper base. Never accept
            # the former solid-black silhouette as a completed eye.
            angle = -math.degrees(math.atan2(axis[1],axis[0]))
            cap = _clip_rect_edge(self.r.assets,self.black,cut,
                max(self.limits.minimum(self.black),1.2*span/self.r.width),angle,down,self.size)
            core = [_pupil_corner(self.r.assets[self.black],self.black,self.limits.minimum(self.black),
                         cut+radius*(down*(1-.41*offset**2)+axis*offset),axis,self.size)
                    for offset in (-.62,-.31,0.,.31,.62)]
            backing = dict(asset_key=self.paper,x=center[0]/self.r.width,y=center[1]/self.r.height,
                           angle=angle,width=max(self.limits.minimum(self.paper),
                           1.1*max(span,np.ptp(polygon@down)*2)/self.r.width))
            if all(0<=p['x']<=1 and 0<=p['y']<=1 and p['width']<=1 for p in [backing,cap,*core]):
                variants.append(dict(asset_key=self.black,polygon=polygon,native_overlays=[backing,cap,*core]))
            # A small dark pupil leaves the rest of the aperture white.
            compact = _oval(center,.22*span,.27*np.ptp(polygon@down),axis,10)
            _,small = cv2.intersectConvexConvex(compact,np.float32(polygon))
            if small is not None and cv2.contourArea(small)>12:
                variants.append(dict(asset_key=self.black,polygon=small[:,0],pupil_only=True))
        elif role!='iris' and not smooth_only:
            variants.append(node.copy())
            for remove in ('native_overlays','children'):
                if node.pop(remove,None) is not None:
                    variants.append(node.copy())
        protected = np.zeros(self.canvas.shape[:2],np.uint8)
        for old in self.protected:
            cv2.fillConvexPoly(protected,np.rint(old).astype(np.int32),1)
        protected = cv2.dilate(protected,np.ones((3,3),np.uint8))>0
        for variant in variants:
            try:
                layers,_ = compile_convex_part(self.r.assets,variant,self.paper,self.sizes,self.size,
                                              avoid_regions=self.protected,tight_word_bounds=True,
                                              compact_papers=role=='iris' and bool(self.protected))
            except ConvexPartInfeasible:
                continue
            if 'window' in variant:
                layers[1:1] = variant['window']
            if len(layers)+len(self.layers)>self.budget:
                continue
            test = self.r.render(self.layers+layers)
            if not np.array_equal(self.canvas[protected],test[protected]):
                continue
            if 'window' in variant:
                roi = np.zeros(test.shape[:2],np.uint8)
                cv2.fillConvexPoly(roi,np.int32(polygon),1)
                outside = cv2.dilate(roi,np.ones((5,5),np.uint8))==0
                # White paper has real grey rules. Attribute spill only to
                # the word by replaying the exact same covers without it.
                no_word = self.r.render(self.layers+layers[:1]+layers[2:])
                if np.any(outside & (np.abs(test-no_word).max(2)>1.e-6)):
                    continue
                if variant.get('bounded_stack'):
                    plain = self.r.render(self.layers)
                    if np.any(outside & (test.min(2)<.72) & (np.abs(test-plain).max(2)>.08)):
                        continue
                if variant.get('extra_count'):
                    end = 2+variant['extra_count']
                    if not self._check_accents(layers,test,outside,end,variant,cut,axis,radius):
                        continue
            if role=='iris':
                inside = np.zeros(test.shape[:2],np.uint8)
                cv2.fillConvexPoly(inside,np.int32(polygon),1)
                if np.mean(test[inside>0].mean(1)<.14)>.76:
                    continue
            self.add(layers,role)
            if profile is not None:
                if 'window' in variant:
                    donor = variant['window'][0]['asset_key']
                    profile['iris_source'] = donor
                    profile['lower_bead'] = variant.get('bead',False)
                    profile['extra_rim_stamp'] = variant.get('rim',False)
                    profile['hair_pupil'] = variant['window'][1]['asset_key'] if variant.get('hair') else None
                    profile['colour_method'] = ('owned_gradient' if self.r.assets[donor].kind=='background'
                                                else 'whole_word')
                else:
                    profile['colour_method'] = 'pupil_only' if variant.get('pupil_only') else 'paper_pupil'
            self.protected.append(polygon)
            return True
        return False

    def _check_accents(self,layers,test,outside,end,variant,cut,axis,radius):
        """Audit the actual rendered contributions of every extra donor."""
        for at in range(2,end):
            before = self.r.render(self.layers+layers[:at]+layers[at+1:])
            diff = np.abs(test-before).max(2)
            if np.any(outside & (diff>1.e-6)):
                return False
            if variant.get('bead'):
                visible = diff>.09
                if (visible.sum()<5 or visible.sum()>48 or
                        (test[visible].mean(1)-before[visible].mean(1)).mean()<.105):
                    return False
            if variant.get('hair') and at==2:
                y,x = np.nonzero(diff>.08)
                (left,top,_,_),sprite = self.r.raster(layers[at])
                pixels = sprite[y-top,x-left]
                core = pixels[pixels[:,3]>.90]
                if len(core)<.52*radius**2 or np.mean(core[:,:3].mean(1)>.48)>.08:
                    return False
                if np.max(np.abs((x-cut[0])*axis[0]+(y-cut[1])*axis[1]))>1.25*radius:
                    return False
            if variant.get('rim') and at==end-2:
                dot = diff>.055
                if np.sum(dot & (test.min(2)>.78))<6 or np.any(dot & (test.min(2)<before.min(2)-.01)):
                    return False
        return True

    def eyelid(self, path, stroke, side):
        """Keep the most continuous arc after the real covers are rendered."""
        saved = self.canvas
        first = len(self.layers)
        band = np.zeros(saved.shape[:2],np.uint8)
        cv2.polylines(band,[np.rint(path).astype(np.int32)],False,1,2)
        old = saved.mean(2)<.55
        best = None
        direction = path[-1]-path[0]
        normal = np.array([-direction[1],direction[0]])/np.linalg.norm(direction)
        # Test the simpler arc against the original curve, including
        # uncovered gaps and lost iris ink, after actual compositing.
        turns = ((2,1,3,0,4),(2,3,1,4,0))
        short = cv2.approxPolyDP(np.float32(path),max(1.,stroke*.22),False)[:,0].astype(float)
        trials = []
        if 3<=len(short)<len(path):
            order = sorted(range(len(short)-1),key=lambda i:abs(i-(len(short)-2)/2))
            trials.append((short,order))
        for lift in (0.,.36):
            full = path-normal*lift*stroke*np.sin(np.linspace(0,np.pi,6))[:,None]
            trials.extend((full,order) for order in turns)
        samples = np.rint(np.concatenate([np.linspace(a,b,16,endpoint=False)
                                          for a,b in zip(path,path[1:])])).astype(int)
        sx,sy = samples.T
        sx,sy = sx.clip(0,old.shape[1]-1),sy.clip(0,old.shape[0]-1)
        for arc,order in trials:
            self.canvas = saved.copy()
            for i in order:
                along = (i+.5)/5 if len(arc)==6 else ((arc[i]+arc[i+1])*.5-path[0])@direction/(direction@direction)
                weight = np.interp(along if not side else 1.-along,
                                   [.1,.3,.5,.7,.9],[.69,.95,1.,.88,.48])
                self.line(arc[i],arc[i+1],max(1.5,stroke*weight),'lash')
            dark = self.canvas.mean(2)<.55
            missing = np.count_nonzero((band>0)&~dark)
            lost = np.count_nonzero(old&~dark)
            gain = np.count_nonzero(dark&~old)
            on_arc = cv2.dilate(np.uint8(dark),np.ones((3,3),np.uint8))[sy,sx]
            gap = np.diff(np.flatnonzero(np.r_[1,on_arc,1])).max()-1
            score = missing+lost*.6-gain*.015+1.35*(len(self.layers)-first)+2.*gap**2
            if best is None or score<best[0]:
                best = score,self.layers[first:],self.canvas
            del self.layers[first:]
            if missing<4 and lost<4 and not gap:
                break
        self.layers.extend(best[1])
        self.canvas = best[2]

    def hooked_brows(self,ridges):
        """Lay the short inner strokes first so the long covers can point out."""
        start = len(self.layers)
        saved = self.canvas
        for order in ((1,0),(0,1)):
            self.canvas = saved.copy()
            for i in order:
                outer,bend,tip,stroke = ridges[i]
                first = len(self.layers)
                self.line(bend,tip,stroke*.78,'brow')
                corner = len(self.layers)
                self.line(bend,outer,stroke,'brow')
                if not first<corner<len(self.layers):
                    break
            else:
                if not np.any((saved.mean(2)<.6)&(self.canvas.mean(2)>.8)):
                    return True
            del self.layers[start:]
        self.canvas = saved
        return False

    def line(self,a,b,width,role):
        """Aim each physical cover away from marks already drawn."""
        if len(self.layers)+2>self.budget:
            return
        length = np.linalg.norm(b-a)
        if length<3:
            return
        angle = -math.degrees(math.atan2(*(b-a)[::-1]))
        center = (a+b)*.5
        width0 = max(self.limits.minimum(self.black),self.limits.minimum(self.paper)/1.07,
                     (length+4)/self.r.width)
        if role in ('jaw','brow','lip','lash'):
            minimum = max(self.limits.minimum(self.black),self.limits.minimum(self.paper)/1.07)
            for group in _edge_pair(self.r.assets,self.black,self.paper,minimum,a,b,width,self.size):
                (x,y,r,bottom),rgba = composite_bundle(self.r,group)
                old = self.canvas[y:bottom,x:r]
                new = rgba[:,:,:3]+old*(1-rgba[:,:,3:4])
                if np.any((old.min(2)<.72)&(new.min(2)>.8)):
                    continue
                ink = (new.mean(2)<.55)&(old.mean(2)>.8)
                trace = _band(ink.shape,[a-[x,y],b-[x,y]],round(width+2))
                if (ink & ~trace).any() or ink.sum()<.68*length*width:
                    continue
                self.add(group,role)
                return
        best,selected = 0,None
        for turn in (0.,180.):
            for taper in (False,True):
                if taper:
                    poses = _tapered_mark(self.r,self.black,self.paper,center,length,width*1.55,
                                         angle+turn,self.limits)
                else:
                    poses = rectangle_layers(self.r.assets,self.black,self.paper,center,length+1.,
                                             width,angle+turn,width0,self.size)
                if len(self.layers)+len(poses)>self.budget:
                    continue
                for mirror in (False,True):
                    group = [dict(p) for p in poses]
                    if mirror:
                        normal = np.array([a[1]-b[1],b[0]-a[0]])/length
                        for p in group:
                            xy = np.array([p['x'],p['y']])*self.size
                            xy -= 2*((xy-center)@normal)*normal
                            p['x'],p['y'] = xy/self.size
                            p['angle'] = 2*(angle+turn)-p['angle']
                    if any(not (0<=p['x']<=1 and 0<=p['y']<=1 and p['width']<=1) for p in group):
                        continue
                    (x,y,r,bottom),rgba = composite_bundle(self.r,group)
                    old = self.canvas[y:bottom,x:r]
                    new = rgba[:,:,:3]+old*(1-rgba[:,:,3:4])
                    erased = (old.mean(2)<.60)&(new.mean(2)>.8)
                    if role in ('jaw','neck_band','foreground_arc') and np.any(
                            (np.ptp(old,axis=2)>.12)&(old.min(2)<.75)&(new.min(2)>.8)):
                        continue
                    loss = int(erased.sum())
                    if loss>2 and role not in ('lash','brow','jaw','foreground_arc','neck_band','lip'):
                        continue
                    gain = ((old.mean(2)>.80)&(new.mean(2)<.55)).sum()
                    if loss>2:
                        if loss>.18*gain:
                            continue
                        near = _band(erased.shape,[a-[x,y],b-[x,y]],round(width+6))
                        if (erased & ~near).any():
                            continue
                        gain -= 2*loss
                    if taper and role in ('lower_lid','brow'):
                        gain *= 1.65
                    if gain > best:
                        selected,best = group,gain
        if not selected and role in ('lash','jaw','lip','foreground_arc','neck_band') and length>9:
            # Allow a paper to start just inside the adjacent stroke's endpoint.
            for trim in (.12,.23):
                for end in (a,b):
                    other = b if end is a else a
                    if self._short_line(end+trim*(other-end),other,width,role):
                        return
        if selected:
            self.add(selected,role)

    def _short_line(self,a,b,width,role):
        if len(self.layers)+3>self.budget:
            return False
        length = np.linalg.norm(b-a)
        angle = -math.degrees(math.atan2(*(b-a)[::-1]))
        plane = max(self.limits.minimum(self.black),self.limits.minimum(self.paper)/1.07,
                    (length+4)/self.r.width)
        for turn in (0.,180.,90.,270.):
            if turn in (90.,270.) and length+1 >= plane*self.r.width*.55:
                continue
            rect = (width,length+1) if turn in (90.,270.) else (length+1,width)
            poses = rectangle_layers(self.r.assets,self.black,self.paper,(a+b)/2,*rect,
                                     angle+turn,plane,self.size)
            if any(not (0<=p['x']<=1 and 0<=p['y']<=1 and p['width']<=1) for p in poses):
                continue
            (x,y,r,t),rgba = composite_bundle(self.r,poses)
            old = self.canvas[y:t,x:r]
            new = rgba[:,:,:3]+old*(1-rgba[:,:,3:4])
            if role!='lash' and np.any((np.ptp(old,axis=2)>.12)&(old.min(2)<.75)&(new.min(2)>.8)):
                continue
            if (((old.mean(2)<.60)&(new.mean(2)>.8)).sum()<=2 and
                    ((old.mean(2)>.80)&(new.mean(2)<.55)).sum()>=3):
                self.add(poses,role)
                return True
        return False


def _mouth_open(mouth, axis):
    """A frown's corners can be far below the centre even with closed lips."""
    normal = np.array([-axis[1],axis[0]])
    return abs((mouth[3]-mouth[1])@normal) > .16*np.ptp(mouth@axis)


def profile_contour(mask,eye,chin,front,gap):
    """Follow the source silhouette from the bridge to the chin, not the hidden landmarks."""
    h,w = mask.shape
    x,y = eye
    a,b = max(0,round(y-.13*gap)),min(h,round(chin[1]+.15*gap))
    if b-a<.45*gap:
        return None
    edge = []
    for row in range(a,b):
        xs = np.flatnonzero(mask[row])
        offset = (xs-x)*front
        valid = (offset<1.25*gap)&(offset>-.92*gap)
        if valid.any():
            edge.append([xs[valid][np.argmax(offset[valid])],row])
    if len(edge)<.7*(b-a):
        return None
    edge = np.float32(edge)
    end = np.linalg.norm(edge-chin,axis=1).argmin()
    if end<.45*gap or np.linalg.norm(edge[end]-chin)>.42*gap:
        return None
    edge = edge[:end+1]
    jumps = np.flatnonzero(abs(np.diff(edge[:,0]))>.37*gap)
    if len(jumps):
        # The silhouette may begin on a fringe hanging in front of
        # the nose. Start at the bridge after that discontinuity.
        edge = edge[jumps[-1]+1:]
    if len(edge)<.42*gap or edge[0,1]>y+.34*gap or front*(edge[0,0]-x)<.10*gap:
        return None
    edge[:,0] = cv2.GaussianBlur(edge[:,0],(1,9),1.6).ravel()
    # Continue around the chin only while the lower edge belongs to
    # the same silhouette. Stop at the collar, a hand or a strand.
    x0,y0 = edge[-1].astype(int)
    tail = []
    for j in range(1,round(.82*gap)):
        col = x0-j*front
        if not 0<=col<w:
            break
        ys = np.flatnonzero(mask[:,col])
        if not len(ys) or abs(ys[-1]-y0)>.12*gap or ys[-1]>chin[1]+.12*gap:
            break
        y0 = ys[-1]
        tail.append([col,y0])
    if tail:
        edge = np.vstack((edge,np.float32(tail)))
    return cv2.approxPolyDP(edge,max(1.5,.018*gap),False)[:,0]


def profile_opening(rgb,outline,eye,chin,front,gap):
    """Recover a tall open mouth when side-view lip landmarks collapse."""
    y,x = np.indices(rgb.shape[:2])
    level = (y-eye[1])/max(1.,chin[1]-eye[1])
    nose = outline[np.argmax(outline[:,0]*front)]
    depth = (nose[0]-x)*front/gap
    area = (level>.36)&(level<.95)&(depth>.05)&(depth<.83)
    r,g,b = rgb.transpose(2,0,1)
    dark = area & (r-g>.065)&(r-b>.045)&(g<.62)
    contours,_ = cv2.findContours(np.uint8(dark),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(contours,key=cv2.contourArea,reverse=True):
        _,_,w,h = cv2.boundingRect(c)
        if .20*gap<w<.68*gap and .29*gap<h<.92*gap and cv2.contourArea(c)>.061*gap**2:
            hull = cv2.approxPolyDP(cv2.convexHull(c),.016*gap,True)
            if len(hull)>=4:
                return np.float32(hull[:,0])
    return None


def plan_expression(assets,source,mask,hints,sizes,budget,*,fringe_anchors=True):
    renderer = Renderer(assets,816,459)
    scale = np.array([816,459])/mask.shape[::-1]
    rgb = cv2.resize(source,(816,459))
    points = hints['keypoints']*[*scale,1.]
    eyes = sorted((points[11:17],points[17:23]),key=lambda e:e[:,0].mean())
    detections = [f['center']*scale for f in hints['features'] if f['role']=='eye']
    single = len(detections)==1
    if single:
        indices = [int(np.argmin([np.linalg.norm(e[:,:2].mean(0)-detections[0]) for e in eyes]))]
        eyes = [eyes[indices[0]]]
        middle,axis,gap = _head_axes(hints)
        gap *= scale[0]
        front = 1 if indices[0]==0 else -1
        if abs(detections[0][0]-middle[0]*scale[0])>.16*gap:
            front = 1 if detections[0][0]>middle[0]*scale[0] else -1
        axis = axis.astype(float)
        axis[1] *= .52
        axis /= np.linalg.norm(axis)
        outline = profile_contour(mask,detections[0]/scale,points[2,:2]/scale,front,gap/scale[0])
        if outline is None:
            return [],dict(reason='Profile edge not supported by subject')
    else:
        indices = [0,1]
        axis = eyes[1][:,:2].mean(0)-eyes[0][:,:2].mean(0)
        gap = np.linalg.norm(axis)
        axis /= gap
    centers = [e[:,:2].mean(0) for e in eyes]
    down = np.array([-axis[1],axis[0]])
    try:
        _,inner = eye_apertures(points,eye_indices=indices)
    except ValueError as error:
        return [],dict(reason=str(error))
    irises = []
    for eye,poly in zip(eyes,inner):
        iris = _iris(rgb,poly,eye)
        if iris is None:
            return [],dict(reason='Insufficient open iris evidence')
        irises.append(iris)
    palette = iris_palette([i[4] for i in irises])
    light_axes = []
    for shape,c,u,height,col,glint,profile in irises:
        # Share head roll without using eyelid slopes as gaze directions.
        light_axis = .82*axis+.18*u
        light_axis /= np.linalg.norm(light_axis)
        light_axes.append(light_axis)
        if glint is not None:
            normal = np.array([-light_axis[1],light_axis[0]])
            cut = c+normal*height*(profile['shade']-profile['vertical'])
            profile['observed'] = eye_signal(rgb,shape,light_axis,cut,glint.mean(0))
    paired_eye_details(irises)
    # Scene exposure and iris colour are independent. A blue iris in
    # daylight should not inherit the darkness of a backlit scene.
    skin = source[hints['face']]
    dim = bool(len(skin) and np.median(skin.mean(1))<.66 and
               max(col.mean() for col in palette)<.42)
    if hints.get('prefer_lit_iris'):
        dim = False
    if dim:
        for iris,aperture,u in zip(irises,inner,light_axes):
            iris[-1].update(aperture_light(rgb,aperture,iris[1],u,np.ptp(iris[0]@u)))
    def fit_pair(order,allow_hair,shaded):
        face = Face(renderer,sizes,budget)
        face.allow_hair = allow_hair
        for idx in order:
            shape,c,u,height,_,glint,profile = irises[idx]
            light_axis,col = light_axes[idx],palette[idx]
            for field in ('hair_pupil','extra_rim_stamp','lower_bead','iris_source','colour_method'):
                profile.pop(field,None)
            profile['palette_rgb'] = np.rint(col*255).astype(int).tolist()
            profile['low_light'] = shaded
            if not face.solid(shape,'iris',col,c,light_axis,height,glint,profile):
                return None
            # A strongly lit wood surface in one eye and a dark wall in
            # the other can look like two unrelated iris colours. Fit the
            # less flexible side first on the reverse pass if necessary.
            if shaded:
                face.shadow_source = profile.get('iris_source')
        return face

    best = None
    order = sorted(range(len(irises)),key=lambda j:-cv2.contourArea(irises[j][0]))
    orders = [order,order[::-1]] if len(order)>1 else [order]
    for shaded,seq in [(s,o) for s in ([True,False] if dim else [False]) for o in orders]:
        face = fit_pair(seq,True,shaded)
        if face and len({bool(i[-1].get('hair_pupil')) for i in irises})>1:
            face = fit_pair(seq,False,shaded)
        if not face:
            continue
        methods = [i[-1]['colour_method'] for i in irises]
        score = sum({'owned_gradient':4,'whole_word':3,'paper_pupil':1,'pupil_only':0}[m]
                    for m in methods)-2*(len(set(methods))-1)
        if best is None or score>best[0]:
            best = score,face,[i[-1].copy() for i in irises]
        if len(set(methods))==1 and methods[0] in ('owned_gradient','whole_word'):
            break
    if not best:
        return [],dict(reason='Unable to separate visible irises')
    _,face,profiles = best
    for iris,profile in zip(irises,profiles):
        iris[-1].clear()
        iris[-1].update(profile)
    mouth = points[24:28,:2]
    span = np.ptp(mouth@axis)
    height = np.ptp(mouth@down)
    supported = any(f['role']=='mouth' for f in hints['features']) and (not single or span>.085*gap)
    opening = profile_opening(rgb,outline*scale,centers[0],points[2,:2],front,gap) if single and not supported else None
    observed = lip_opening(rgb,points,axis,gap) if not single else None
    mouth_fit = 'landmarks'
    if observed is not None:
        polygon,center,depth,colour,shade = observed
        # Leave the lower lip in place when a large restoring plane
        # would overlap an eye. Try the compact opening before lettering.
        for factor in (1.,.84):
            c = center+down*depth*(1.-factor)*.44
            shape = np.float32(c+(polygon-center)*factor)
            if factor<1:
                shape = cv2.approxPolyDP(shape,.046*depth,True)[:,0]
                if len(shape)<4:
                    continue
            if face.solid(shape,'open_lip',colour,c,axis,depth*factor,lip_shade=shade,smooth_only=True):
                mouth_fit = 'observed_opening' if factor==1 else 'compact_opening'
                supported = True
                break
    if opening is not None:
        center = opening.mean(0)
        height = np.ptp(opening@down)
        x,y = np.int32(center+down*.23*height)
        supported = face.solid(opening,'open_lip',rgb[y,x],center,axis,height)
    elif mouth_fit=='landmarks' and supported and _mouth_open(mouth,axis) and (not single or
            abs((mouth[3]-mouth[1])@down)>.09*gap):
        center = mouth.mean(0)
        tongue = center+down*.26*height
        x,y = np.int32(tongue)
        if not (3<=x<rgb.shape[1]-3 and 3<=y<rgb.shape[0]-3):
            return [],dict(reason='Mouth outside visible crop')
        colour = np.median(rgb[y-3:y+4,x-3:x+4],axis=(0,1))
        if not face.solid(_oval(center,span*.50,height*.5,axis,14),'open_lip',colour,center,axis,height):
            return [],dict(reason='No safe opening for the mouth')
    elif supported and mouth_fit=='landmarks':
        curve = lip_curve(mouth,axis)
        start = len(face.layers)
        saved = face.canvas.copy()
        for a,b in zip(curve,curve[1:]):
            face.line(a,b,max(1.5,.012*gap),'lip')
        if len(curve)>3:
            trace = _band(face.canvas.shape[:2],curve,3)
            dark = (face.canvas.mean(2)<.57)&trace
            if dark.sum()<.85*span:
                del face.layers[start:]
                face.canvas = saved
                for end in mouth[[0,2]]:
                    face.line(curve[2],end,max(1.5,.012*gap),'lip')
            else:
                mouth_fit = 'curved'
    for side,eye in enumerate(eyes):
        start = len(face.layers)
        a,m,b = eye[:3,:2]
        control = 2*m-.5*(a+b)
        profile = irises[side][-1]
        t = np.linspace(0,1,6)[:,None]
        path = (1-t)**2*a+2*t*(1-t)*control+t*t*b
        # The iris was inset from the landmark edge. Close that seam at
        # the crest, retaining both corners and the source eyelid angle.
        path += np.sin(np.pi*t)*down*min(4.,irises[side][3]*.062)
        stroke = min(.046*gap,np.linalg.norm(b-a)*(.043+.057*profile['contrast']))
        face.eyelid(path,stroke,indices[side])
        if len(face.layers)==start:
            return [],dict(reason='Unable to fit visible eyelid')
    for side,eye in enumerate(eyes):
        accent = lower_accent(rgb,eye,indices[side])
        if accent is not None and irises[side][-1]['contrast']>.20 and budget-len(face.layers)>=55:
            a,b,thickness = accent
            face.line(a,b,thickness,'lower_lid')
    brows = (points[5:8],points[8:11])
    if single:
        brows = [max(brows,key=lambda b:np.median(b[:,2]))]
    ridges = []
    for brow in brows:
        if np.median(brow[:,2])>.52:
            toward_nose = (np.mean(centers,axis=0)-brow[0,:2])@axis
            inward = brow if ((brow[2,:2]-brow[0,:2])@axis)*toward_nose>=0 else brow[::-1]
            ridge = brow_ridge(rgb,inward,axis,gap)
            if ridge is not None:
                ridges.append(ridge)
    hooked = len(ridges)==2 and budget-len(face.layers)>=45 and face.hooked_brows(ridges)
    for brow in brows:
        if not hooked and np.median(brow[:,2])>.52:
            a,m,b = brow[:,:2]
            if np.linalg.norm(m-(a+b)*.5)>.014*gap:
                t = np.linspace(0,1,3 if np.linalg.norm(m-(a+b)*.5)<.057*gap else 4)[:,None]
                curve = (1-t)**2*a+2*t*(1-t)*(2*m-.5*(a+b))+t*t*b
                for p,q in zip(curve,curve[1:]):
                    face.line(p,q,.014*gap,'brow')
            else:
                face.line(a,b,.016*gap,'brow')
    nose = nose_stroke(rgb,points,gap) if not single else None
    if nose is not None:
        start = len(face.layers)
        face.line(*nose,'nose')
        if len(face.layers)==start:
            face._short_line(*nose,'nose')
    jaw = outline*scale if single else (_jaw_path(points[:5,:2]) if budget-len(face.layers)>=33 else points[:5,:2])
    band = None if single else chin_band(rgb,points[2,:2],axis,gap)
    if not single:
        jaw = cv2.approxPolyDP(np.float32(jaw),.019*gap,False)[:,0]
    if band and budget-len(face.layers)>=51:
        role,path,width = band
        start = len(face.layers)
        saved = face.canvas.copy()
        front_prop = role=='foreground_arc'
        if front_prop:
            # Only the cheeks remain visible beside a foreground prop.
            for a,b in zip(path,path[1:]):
                face.line(a,b,width,role)
            pieces = []
            for side in (1,-1):
                visible = jaw[::side][((jaw[::side]-path[::side][0])@axis)*side<0]
                if len(visible):
                    pieces.append(np.vstack((visible,path[::side][0])))
        else:
            pieces = [jaw]
        for piece in pieces:
            for a,b in zip(piece,piece[1:]):
                face.line(a,b,.011*gap,'jaw')
        if front_prop:
            # The top by itself reads like a second mouth. Continue
            # down both flanks only if the underlying object is visible.
            for end,sign in ((path[0],-1),(path[-1],1)):
                a = end+down*.027*gap
                b = end+gap*(down*.16+axis*(sign*.03))
                trace = _band(rgb.shape[:2],[a,b],2)
                if trace.any() and (rgb[trace].mean(1)<.61).mean()>.5:
                    face.line(a,b,.02*gap,role)
                    pieces.append(np.array([a,b]))
        else:
            for j in sorted(range(len(path)-1),key=lambda j:abs(j-(len(path)-2)/2)):
                face.line(path[j],path[j+1],width,role)
        # Inspect both parts after placement. A convincing accessory is
        # still unusable if a restoring plane cuts through the face.
        dark = cv2.dilate(np.uint8(face.canvas.mean(2)<.58),np.ones((3,3),np.uint8))
        protected = (saved.mean(2)<.58)|(np.ptp(saved,axis=2)>.12)
        lost = protected & (saved.min(2)<.72) & (face.canvas.min(2)>.80)
        # Reserve real placements for the hair before counting any
        # savings from hidden or shared paper. A detached foreground
        # outline costs more than a stripe and can read as a second chin.
        reserve = 20 if front_prop else 16
        if (budget-len(face.layers)>=reserve and len(pieces)==(4 if front_prop else 1)
                and lost.sum()<=2 and all(
                dark[_band(dark.shape,piece,1)].mean()>.89 for piece in [path,*pieces])):
            jaw = []
        else:
            del face.layers[start:]
            face.canvas = saved
    for a,b in zip(jaw,jaw[1:]):
        face.line(a,b,.011*gap,'jaw')
    roles = {p['component_role'] for p in face.layers}
    if 'jaw' not in roles or (supported and not roles.intersection({'lip','open_lip'})):
        return [],dict(reason='Insufficient safe layers for jaw or mouth')
    guard = np.zeros_like(mask)
    for brow in brows:
        if not single or np.median(brow[:,2])>.52:
            guard |= _band(mask.shape,brow[:,:2]/scale,8)
    # Separate exact elimination from reusing the white page outside eyes.
    visible,_,before_hair = remove_fully_hidden(renderer,face.layers)
    visible,shared = reuse_eye_paper(renderer,visible,face.paper,[i[0] for i in irises])
    layers,_,hair = fit_hair_tone(renderer,visible,source,mask,
                                   dict(hints,solo_expression=True,expression_focus=True,fringe_anchors=fringe_anchors,
                                        profile_back=-front if single else 0),
                                   sizes,budget,excluded=guard)
    # A foreground lock can hide a previously visible white restoring plane.
    layers,_,cleanup = remove_fully_hidden(renderer,layers)
    cleanup['removed_uids'] = before_hair['removed_uids']+cleanup['removed_uids']
    cleanup['removed_layers'] = len(cleanup['removed_uids'])
    cleanup['recovered_before_hair'] = before_hair['removed_layers']
    return layers,dict(recipe='expression',mouth_fit=mouth_fit,component_layers=dict(Counter(p['component_role'] for p in layers)),
                       eyes=[i[-1] for i in irises],hooked_brows=hooked,hair=hair,cleanup=cleanup,
                       paper_reuse=dict(released_uids=shared,released_layers=len(shared)),
                       whole_materials=True)
