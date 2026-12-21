"""R00/R09/R10/R35/R42. Shot-level native fringe, side locks and uniform.

Everything is measured in the two-eye coordinate system used by the dialogue
basis. Never change a face stroke to accommodate a hair or costume candidate.
"""
from collections import Counter
from dataclasses import dataclass, replace
import hashlib

import cv2
import numpy as np

from collage.assets import validate_stock
from collage.limits import SizeLimits
from collage.portrait_fringe import (
    bind_translation, clean_fringe, cropped_forehead, fit_fringe, fold_root, forehead,
    recover_fringe_space, shade_bends, soften_part, steady_tones, sweep_fringe, tuck_glints,
)
from collage.portrait_ribbons import (
    Paper, SIZE, avoids, background, normal, pose, shade_crown, shade_locks, sheet_quad, unit,
    hidden_by, warm_locks,
)


@dataclass
class Style:
    part: float
    fringe: float
    light: bool
    collar: float
    word: str
    line: np.ndarray
    shade: float = 0.
    light_side: float = 0.
    palette_ok: bool = True
    field: np.ndarray | None = None
    fragment: tuple[np.ndarray, np.ndarray] | None = None


def read_style(image, geometry, word):
    """Recover a part, fringe depth and lapel contrast from the wider cut."""
    _, _, center, gap, basis = geometry
    axis = basis*(202/gap)
    matrix = np.column_stack([axis, [340, 230]-axis@center])
    head = cv2.warpAffine(image, matrix, (680, 570))
    lab = cv2.cvtColor(head, cv2.COLOR_BGR2LAB).astype(float)
    skin = np.median(lab[285:335, 283:392].reshape(-1, 3), axis=0)
    delta = np.linalg.norm(lab-skin, axis=2)
    # The exposed wedge of forehead gives the part even on asymmetric bangs.
    exposed = np.exp(-.5*(delta[101:154, 205:475]/21)**2).mean(0)
    gap_x = np.convolve(exposed, np.ones(33)/33, mode='same')
    peak = gap_x.max()
    part = (np.average(np.arange(-135, 135), weights=gap_x**5) if peak > .08 else 0.)
    fringe = np.clip((np.median(delta[140:184, 320:360])-14)/58, 0, 1)
    sample = lab[64:135, 160:520]
    crown = sample[:,:,0]
    valid = crown > 0
    # Our large native panels can suggest rose or very dark red-brown only.
    # Reject a confidently incompatible colour rather than tinting every
    # fair-haired portrait pink. Ignore padding on a tight crop.
    if valid.mean() > .6:
        l,a,b = np.median(sample[valid],axis=0)
        light = l > .68*skin[0]
        palette_ok = (a>=137 and b<=a) if light else (l<65 or (a>=127 and b>=108))
    else:
        light = word.endswith(':58:zh-Hans')
        palette_ok = light or word.endswith(':61:zh-Hans')
    shoulder = lab[485:557, 192:488, 0]
    collar = np.median(shoulder[shoulder > 0]) if shoulder.any() else np.median(crown)
    # Estimate exposure independently of the hair class. The darker temple
    # stays on the same side through a pan, including closed-eye frames.
    temples = [lab[140:262, x:x+46, 0] for x in (124,510)]
    light_side = 0.
    if all(np.count_nonzero(patch) > .75*patch.size for patch in temples):
        light_side = float(np.clip((np.median(temples[1])-np.median(temples[0]))/75., -1., 1.))
    shade = np.clip((187.-skin[0])/78.,0.,1.) if skin[0]>0 else 0.
    return Style(float(part), float(fringe), bool(light),
                 float(np.clip((collar-40)/42, 0, 1)), word, hairline(delta, light, part),
                 float(shade), light_side, bool(palette_ok), forehead(lab, skin, light))


def bare(layers):
    return [p for p in layers if p['component_role'] != 'hair_tone']


@dataclass
class Head:
    center: np.ndarray
    axes: np.ndarray
    jaw: np.ndarray
    nose: float
    lag: np.ndarray
    rest_tilt: float | None = None

    def at(self, x, y):
        return self.center + x*self.axes[0] + y*self.axes[1]


def head_at(frame, geometry, scale, pivot):
    _, points, center, _, basis = geometry
    landmarks = (points[:, :2]-center)@basis.T*scale
    mat = np.array(frame['matrix'])[:2]
    return Head(mat@np.r_[pivot, 1], basis@mat[:, :2].T, landmarks[:5],
                landmarks[23, 0], mat[:, :2]@frame['hair'])


def hair_heads(cut, geometry, scale, pivot):
    """Damp inertial spikes at the ends, without filtering the face or roots."""
    heads = [head_at(f, geometry, scale, pivot) for f in cut]
    if len(heads) < 3:
        return heads
    # Added blink poses may be just one video frame apart. Work in source
    # frames rather than treating every intermediate lid pose as a full step.
    times = np.array([(f['start']+f['stop'])*.5 for f in cut])
    width = max(1., np.median(np.diff(times)))
    lag = np.stack([h.lag for h in heads])
    rest_tilt = float(np.median([h.axes[0,1] for h in heads]))
    for i, (h, t) in enumerate(zip(heads, times)):
        a, b = np.searchsorted(times, (t-2.5*width, t+2.5*width))
        weight = np.exp(-.5*((times[a:b]-t)/width)**2)
        delta = np.average(lag[a:b], axis=0, weights=weight)
        heads[i] = replace(h, lag=delta / np.hypot(1., np.linalg.norm(delta)/13.),
                           rest_tilt=rest_tilt)
    return heads


def split_sleeve(paper, head, style, a, s, extent):
    """Leave a tapered channel between the two real pieces of one shoulder.

    Both boundaries share the base of the moving lock. Its tip falls slightly
    inwards and narrows over the shirt. All spill stays on the clothing side.
    """
    width = 26.+4.*s*style.light_side if style.light else 22.
    reach = 55.+np.clip((395.-a[1])*.18,0,8)+.60*s*head.lag[0]
    if head.rest_tilt is not None:
        # The chin already rotated. Compensate for the remaining lever arm
        # between it and the channel, retaining the sway of the free end.
        lift = a[1] - head.at(*head.jaw[2])[1] - 8.
        reach += np.clip(-.85*s*(head.axes[0,1]-head.rest_tilt)*lift, -8., 8.)
    tangent = unit(np.array([s, .12+.045*s*head.axes[0,1]]))
    joint = a+tangent*reach
    available = 459.-joint[1]
    if available < 32:
        return None
    outer = unit(np.array([s, .12+.52*width/(available-.2*width)]))
    far = joint+width*unit(tangent+outer)
    down, trail = s*normal(tangent), s*normal(outer)
    # The inner piece must not protrude through the small white collar.
    length = max(paper.minimum(1),reach/.5625,available/down[1]+4.)
    inner = paper.corner(1,joint,down,-tangent,length,'sleeve_inner')
    height = 459.-far[1]
    if height>=56:
        long = min(max((extent-reach-width)/.5625, height/trail[1]+4),
                   2*(height-.55)/(trail[1]+.5625*outer[1]))
        edge = paper.corner(1,far,trail,outer,long,'sleeve_outer')
    else:
        edge = paper.corner(1,far,outer,trail,max(87.,height/(.5625*trail[1])+1),'sleeve_outer')
    if not inner or not edge:
        return None
    return [inner,edge], (joint,far)


def shoulder(paper, head, jaw_ink, style, piping=False, *, channels=None):
    """Join two real neck edges to the visible jaw, then build the lapels."""
    y, x = np.nonzero(jaw_ink)
    if not len(y):
        return []
    chin = head.at(*head.jaw[2])
    tilt = np.clip(head.axes[0, 1]*.46, -.13, .13)
    bottom = y.max()+.5
    join = np.array([chin[0] + (25-37*style.collar-.40*head.nose)*np.clip((435.-bottom)/36, .18, 1),
                     min(bottom+54, 433.5)])
    if join[1] < bottom+8:
        return []
    neck, body, collar, edges = [], [], [], []

    def place(stack, p, t, n, length, k, role):
        q = paper.corner(k, p, t, n, length, role, flip=k == 16)
        if q:
            stack.append(q)
        return q is not None

    for s in (-1, 1):
        ax = join[0]+s*max(77, 84+s*(chin[0]-tilt*32-join[0]))
        start_x = ax+tilt*13
        hits = y[(abs(x+.5-start_x)<2.3) & (y > head.center[1]+45)]
        if not len(hits):
            return []
        start = np.array([start_x, hits.max()+.5])
        # Leave enough room for the two sleeve papers. Clamping too early
        # makes a rising chin pull the hair through a stationary shoulder.
        ceiling = 401. if style.light and head.rest_tilt is not None else 396.
        a = np.array([ax, min(ceiling, max(bottom-5+s*tilt*60, start[1]+20))])
        if a[1]-start[1] < 3:
            return []
        d = unit(a-start)
        n = -s*normal(d)
        length = max(87., (a-start)[1]+4)
        for k, dist in ((1, 0), (3, 3)):
            if not place(neck, start+n*dist, d, n, length+dist, k, 'neck'):
                return []

        # The sleeve ends below the card, with a second plane reaching the
        # bottom seam when the speaker tilts their head up.
        t = unit(np.array([s, .355+s*tilt]))
        n = s*normal(t)
        h = 459-a[1]
        extent = min(175, max(127, h/.5625+4), 2*(h-.5)/(t[1]+.5625*n[1]))
        split = channels is not None and s in channels
        if split:
            panels = split_sleeve(paper,head,style,a,s,extent)
            if panels is None:
                return []
            body.extend(panels[0])
            channels[s] = panels[1]
        else:
            if not place(body, a, t, n, extent, 1, 'shoulder'):
                return []
            if h > 82:
                place(body, a+[s*(-21), .495*h], np.array([s, 0.]), np.array([0., 1.]),
                      min(150, h*1.32), 1, 'hem')
        if piping and not split:
            # Expose just the slate hem of the street background. Fit the
            # backing and trim to the same projected endpoint.
            depth = 8.+9*style.collar
            length = min(extent-8, (458.7-a[1]-n[1]*depth)*2/(t[1]+.5625*n[1]))
            if length < paper.minimum(1):
                return []
            if not (place(body, a+2.6*n, t, n, length, 16, 'trim') and
                    place(body, a+depth*n, t, n, length, 1, 'trim')):
                return []

        d = unit(join-a)
        n = -s*normal(d)
        length = np.linalg.norm(join-a)
        span = max(paper.minimum(1), length-2)
        p = a+d*(length-2-span)
        available = (458.6-p[1]-.5*span*(d[1]+.5625*n[1]))/n[1]
        edges.append((p,d,n,span,available))

    depth = min(18+8*style.collar, *(edge[-1] for edge in edges))
    if depth <= 4:
        return []
    for p,d,n,span,_ in edges:
        for k, dist in ((1, 0), (3 if style.collar > .45 else 16, 3), (1, depth)):
            if not place(collar, p+dist*n, d, n, span, k, 'collar'):
                return []

    width = (458.6-join[1])*3.45
    place(body, join-[width/2, .5], np.array([1., 0.]), np.array([0., 1.]), width, 1, 'tie')
    if piping and style.collar < .45:
        # A dark blue placket runs down from the meeting of the lapels.
        slant = max(.4+tilt, (join[1]-399)*.020)
        t = unit(np.array([slant,1.]))
        n = -normal(t)
        start = join-8*n+t*2
        span = min(115., 2*(458.8-start[1])/(t[1]+.5625*n[1]))
        if span < paper.minimum(1):
            return []
        place(body,start,t,n,span,16,'placket')
        place(body,start+16*n,t,n,span,1,'placket')
    return neck+body+collar


def hairline(delta, light, part):
    # Follow the first sustained run of skin above the eyebrows.
    xs = np.arange(-205,206)
    sample = cv2.GaussianBlur(delta,(11,11),3.)[48:182,135:546]
    threshold = 19 if light else 39
    exposed = cv2.blur(np.float32(sample<threshold),(5,15))
    start = np.where(exposed>.68,np.arange(-182,-48)[:,None],-47).min(0)
    smooth = cv2.GaussianBlur(start.astype(float)[None],(25,1),6)[0]
    # Separate the mass of the hair from its tapering ends.
    arch = -86 + .0024*np.maximum(abs(xs)-80,0)**2
    core = arch-52*np.exp(-((xs-part)/34)**2)
    # The two ends and the centre of the fringe hang below the hair mass.
    # Preserve a gap at the part instead of flattening it into a helmet.
    bend = np.minimum(0, -24*np.cos((xs-part)*.061))
    core += bend
    return np.clip(.34*smooth+.66*core,-163, -81+np.clip((abs(xs)-135)*.8,0,48))


def temple(head, s):
    return max(174., abs(head.jaw[0 if s < 0 else 4, 0])) + 19


def rim_planes(edge, s, shade, *, count=2):
    """Use the unprinted short edge of the pink card as a backlit stripe."""
    a,d,n,_ = edge
    foot = a+d*((461.-a[1])/d[1])
    start = foot-d*(268./d[1])+2*n
    # The nearest printed letters start about 14% from this edge. Smaller
    # sheets at a margin must expose a proportionally narrower highlight.
    stop = foot-n*min(30., 12.+15.*shade,58./count)
    # Equal short edges meet on the same tangent. Extending both ends by
    # one pixel keeps the two papers in contact at subpixel positions.
    step = (stop-start)/count
    outward = -s*normal(unit(step))
    width = (np.linalg.norm(step)+2.)/.5625
    result = []
    for i in range(count):
        center = start+(i+.5)*step+.5*width*outward
        if (center<0).any() or (center>SIZE).any():
            return []
        result.append(pose(background(6),center,outward,width,'rim_light'))
    return result


def sides(paper, head, style, s, narrow=False, *, channel=None, shade_edge=0, clearance=0):
    """Join a temple to the fringe, then carry the near lock through the shirt."""
    gap = temple(head, s)
    lean = s*head.axes[0,1]
    # The entire strand already rolls with the face. Only the free end
    # needs a small secondary bend relative to the resting orientation.
    swing, shake = lean, s*head.lag[0]
    if head.rest_tilt is not None:
        swing = .18*lean + .82*s*head.rest_tilt
        shake *= .70
    fall = gap-56+swing*98+shake*.82
    main = 6 if style.light else 5
    wrap = gap+24-shake*.46
    base = fall+(82 if style.light else 70)
    end = gap+(69 if style.light else 64)
    limit = (head.center[0] if s < 0 else 816-head.center[0])-45
    if narrow:
        wrap = 230-shake*.40
        fall = 126+shake*.71+swing*126
        base = fall+63
        end = 278.
    end = min(end, limit-201*lean)
    base = min(base, limit+310*lean)

    # Choose the upper tangent by where it must *meet* the bangs and pass
    # the eye, rather than projecting the width of the jaw to the crown.
    top = 84.+max(0.,gap-198)*.30
    at_eye = 187.+max(0.,gap-198)*.16
    planes = [(top, top+(at_eye-top)*511/201, main), (wrap, fall, main)]
    if style.light and not narrow and channel is None:
        planes.append(((wrap+end)*.5, (fall+base)*.5, main))
    planes.extend([(gap+6, base+119, 3), (end, base, 3)])
    lower = 39+22*lean
    x,y = head.jaw[1 if s < 0 else 3]
    if y >= 310:
        return None
    inner_top = lower+511*max((s*x+16-lower)/(310-y), (gap-1-lower)/310)
    shadow = style.shade*(1.-.58*s*style.light_side)
    backing = (5 if shadow>.64 else 6) if style.light else 1
    planes.insert(0, (inner_top, lower, backing))
    edges = []
    for x,y,k in planes:
        a = head.at(s*(x+clearance), -201)
        b = head.at(s*y, 310)
        t = unit(b-a)
        edges.append((a,t,-s*normal(t),k))

    front = []
    if channel is not None:
        # The two planes cross near the jaw. A parallel pair here would
        # leave a ruler-straight line through the whole length of the head.
        inner,outer = channel
        root = head.at(s*(gap+54),-186)
        foot = inner-.36*(outer-inner)
        d = unit(foot-root)
        n = -s*normal(d)
        front.append((root,d,n,5 if style.light else 1))
        start = root-n*(16 if style.light else 21)
        width = 6.+min(9.,shadow*7.) if style.light else 6.
        bend = unit(foot+width*n-start)
        # Only show the narrow, dark floor strip of the lounge. A second
        # edge hides the rest, leaving no furniture over the shoulder.
        walnut = not style.light and background(17) in getattr(paper.limits, 'assets', {})
        front.append((start,bend,-s*normal(bend),17 if walnut else main))
        if walnut:
            finish = unit(outer+n*2-start)
            front.append((start,finish,-s*normal(finish),main))
    i = len(edges)-2
    edges[i:i] = front
    layers = paper.sweep(edges, locks=range(i,i+len(front)))
    if layers and shade_edge and s*style.light_side<0:
        rim = rim_planes(edges[-1],s,shadow,count=shade_edge)
        stop = next((j for j,p in enumerate(layers) if p['asset_key']==background(3)),None)
        if not rim or stop is None:
            return None
        layers[stop:stop] = rim
    return layers


def face_guard(head, image):
    """Keep both eye sockets clear, including glints, and protect facial ink."""
    b = head.axes
    y,x = np.ogrid[:459,:816]
    dx = x+.5-head.center[0]
    dy = y+.5-head.center[1]
    u = dx*b[0,0]+dy*b[0,1]
    v = dx*b[1,0]+dy*b[1,1]
    sockets = ((abs(u)-101)/60)**2+(v/43)**2 < 1.
    ink = (image.min(axis=2)<.68) & (v<67) & (abs(u)<167)
    # Preserve the whole eye and dilate the brow/eyelash strokes. At the
    # cheek only lock the jaw ink, not the adjacent blank paper ruling.
    eye = cv2.dilate(np.uint8(sockets | (ink & (v<44))), np.ones((5,5), np.uint8))
    return eye | np.uint8(ink)


def fringe_plans(style):
    """Follow the part, fringe depth and asymmetry in normalised eye space."""
    depth = style.fringe
    side = np.sign(-style.part if depth>.5 else style.part) or 1.
    offset = np.clip(.19*(side*style.part+85.*depth-25.*(1.-depth)), -18.,18.)
    central = 33.-7.*depth+offset
    # Favour two turning locks above the nose. At low budgets the side
    # curtains already form the silhouette around the temples.
    for u,v,sign,m,taper,bend in (
        (central,-58.+46.*depth,1.,.29+.055*depth,.29+.105*depth,.25),
        (99.-19.*depth+offset,-63.+13.*depth,1.,.465+.025*depth,.46,.319),
        (145.,-34.,1.,.48,.40,.29),
        (-152.,-32.,-1.,.39,.31,.28),
    ):
        x = side*u
        measured = style.line[int(round(x))+205]
        y = v+np.clip(.21*(measured+100.),-6.,7.)
        yield x, y, side*sign, m, taper, bend


def fit_bangs(paper, renderer, style, heads, masks, budget):
    """Choose the same curvature and material sequence for the whole cut."""
    ink = 6 if style.light else 1
    result = []
    for j,(x,y,sign,outer,taper,bend) in enumerate(fringe_plans(style)):
        # Do not spend the entire allowance on two symmetric spikes. Even
        # a deeply tilted face gets one main arc and two secondary tips.
        reserve = 4 if j==0 and budget>=8 else (2 if j<=1 and budget>=4 else 0)
        available = budget-reserve
        if available < 2:
            break

        def search(turns):
            for lift in range(0,56,5):
                v = y-lift
                for shift in (0.,.14,-.13,.31,.48):
                    slope = outer+shift
                    start = slope+taper
                    inside = [(29.,start),(105.,start+2.25*bend)]
                    outside = ([(32.,slope-.164),(210.,slope-.164+1.45*bend)]
                               if turns>=4 else [(210.,slope)])
                    if turns>=5:
                        inside = [(18.,start-.045),(24.,start+.95*bend),(103.,start+2.60*bend)]
                    if turns>=6:
                        outside = [(19.,slope-.21),(22.,slope+.41*bend),(170.,slope+1.42*bend)]
                    parts = []
                    for h,guard in zip(heads,masks):
                        tip = h.at(x,v)
                        if turns==2:
                            root = h.at(x-sign*start*(215+v),-215.)
                            ls = paper.taper(root,tip,ink,41.)
                        else:
                            ls = paper.curl(tip,h.axes,sign,ink,inside,outside)
                        if (not ls or len(ls)>available or not avoids(ls,guard,renderer)
                                or (parts and len(ls)!=len(parts[0]))):
                            break
                        parts.append(ls)
                    else:
                        return parts

        maximum = min(4 if j<2 else 3,available)
        # Add a third tangent only from the surplus after four full locks
        # and (on light hair) a separate four-paper cheek curl.
        if j<2:
            surplus = budget - (14-4*j) - (4 if style.light else 0)
            maximum += max(0,min(2-j,surplus))
        for turns in range(maximum,1,-1):
            parts = search(turns)
            if parts:
                result.append(parts)
                budget -= len(parts[0])
                break
    return result


def flow_word(key, head, controls, count, limits, role, ripple=0.):
    # Cubic in head space followed by resampling in card arc length.
    t = np.linspace(0,1,65)
    coeff = np.stack([(1-t)**3,3*t*(1-t)**2,3*t*t*(1-t),t**3],1)
    local = coeff @ np.array(controls)
    pts = head.center + local@head.axes
    pts += ripple*np.clip((local[:,1:]-8)/274.,0,1)**1.8*head.lag
    active = np.nonzero((pts[:,1] > -7) & (pts[:,1] < 467))[0]
    if len(active)<2:
        return None
    pts = pts[active[0]:active[-1]+1]
    cum = np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]
    minimum = limits.minimum(key)*816+.06
    if cum[-1] < minimum*.53*count:
        return None
    # Overlap printed runs while preserving the tapered exclamation tip.
    cuts = np.linspace(0,cum[-1],count+1)
    nodes = np.stack([np.interp(cuts,cum,q) for q in pts.T],1)
    out=[]
    for i,(a,b) in enumerate(zip(nodes,nodes[1:])):
        width = max(minimum, np.linalg.norm(b-a)*(1.16 if count>1 else 1.))
        d = unit(b-a)
        c = (a+b)/2 if i<count-1 else b-d*width/2
        c = np.clip(c, .1, SIZE-.1)
        out.append(pose(key,c,d,width,role))
    return out


def accents(style, head):
    """Use a single printed stroke if there is room and the lock needs one."""
    if style.light:
        s = -1 if -head.jaw[0,0] > head.jaw[4,0] else 1
        x = temple(head,s)
        pts = [(s*(x-31),-101), (s*(x-46),36), (s*(x-14),84), (s*(x-82),113)]
        yield style.word,pts,3,'cheek_lock',.22,[(s*i,0) for i in (0,12,24,33,40)]
    else:
        part = np.clip(style.part-(1-style.fringe)*79, -125,-25)
        high = 88-48*style.fringe
        pts = [(part-13,-254), (part+32,-166), (part+43,-86), (-9,-high)]
        yield 'intl:MasterStamp:1000000001:zh-Hans',pts,2,'fringe_text',0.,[(0,-i) for i in (0,12,23,38)]


def lock_footprint(layers, origin, shape):
    """Rasterise only the proposed opaque paper edges for local fit scoring."""
    mask = np.zeros(shape,np.uint8)
    for p in layers:
        quad = np.int32(np.rint(sheet_quad(p)-origin))
        cv2.fillConvexPoly(mask,quad,1 if p['asset_key']==background(3) else 2)
    return mask


def trace_tips(frames, max_step=9.):
    """Minimise total fit cost plus movement relative to the moving head.

    A pose consists of tip coordinates and the offset at the second tangent.
    The strict step bound applies to this residual, not to the camera motion.
    """
    if not frames or not all(frames):
        return None
    costs = np.array([row[1] for row in frames[0]],float)
    previous = np.array([row[0] for row in frames[0]])
    links = []
    for frame in frames[1:]:
        current = np.array([row[0] for row in frame])
        distance = np.sum((current[:,None,:]-previous[None,:,:])**2,axis=2)
        paths = costs[None,:] + 2.*distance + 18.*(distance>0)
        paths[distance>max_step**2] = np.inf
        links.append(paths.argmin(axis=1))
        costs = paths.min(axis=1)+np.array([row[1] for row in frame])
        previous = current
    if not np.isfinite(costs).any():
        return None
    indices = [costs.argmin()]
    for link in reversed(links):
        indices.append(link[indices[-1]])
    return [frame[i][2] for frame,i in zip(frames,reversed(indices))]


def cheek_curl(paper, renderer, heads, masks, jaws, rows, spare):
    """Sweep a lock toward the nearer cheek. Reject cuts that erase the jaw.

    Check the visible portion after the side curtains. In a turn the usable
    gap may change width. Fit a continuous path for the whole shot before
    committing to any one pose, including the blink transition frames.
    """
    if spare < 4:
        return None
    side = -1 if -heads[0].jaw[0,0] > heads[0].jaw[4,0] else 1
    frames = []
    for h,guard,jaw,(_,edge,shirt) in zip(heads,masks,jaws,rows):
        x,y = np.int32(h.center)
        left,right = (max(0,x-310),x) if side<0 else (x,min(816,x+310))
        top = max(0,y-100)
        view = jaw[top:min(y+253,459),left:right]
        origin = np.array([left,top])
        mask = lock_footprint(edge+shirt,origin,view.shape)
        touch = cv2.dilate(np.uint8(mask==2),np.ones((5,5),np.uint8)).astype(bool)
        visible_jaw = view & (mask==0)
        choices = []
        for u,slope in ((116.,.94),(125.,.82),(134.,.82),(139.,.72),
                        (143.,.61),(145.,.61),(148.,.61),(152.,.61),(159.,.51)):
            for depth in (105.,108.,110.,112.,115.,118.,120.,123.,125.,131.,137.,144.,150.):
                tip = h.at(side*u,depth)+.15*h.lag
                layers = paper.curl(tip,h.axes,side,6,
                    [(28.,-slope),(117.,.55-slope)],
                    [(32.,-slope-.45),(160.,.08-slope)],'cheek_lock')
                if not layers or len(layers)!=4 or not avoids(layers,guard,renderer):
                    continue
                new = lock_footprint(layers,origin,view.shape)
                pigment = (new==2)&(mask==0)
                x,y = np.int32(np.rint(tip-origin))
                area = pigment.sum()
                if (np.any((new==1)&visible_jaw) or not 340<=area<=3300
                        or (pigment & touch).sum()<24 or x<4 or y<4
                        or not pigment[y-4:y+4,x-4:x+4].any()):
                    continue
                cost = ((area-1400)/160.)**2+.09*(depth-115.)**2+.015*(u-130.)**2
                choices.append(((u,depth,slope*36.),cost,layers))
        if not choices:
            return None
        frames.append(choices)
    path = trace_tips(frames)
    # All panels here are opaque native backgrounds. Reuse the outer
    # curtain as a cutter only if it hides the last sheet in EVERY pose.
    if path and all(hidden_by(renderer, parts[-1], edge + shirt)
                    for parts, (_, edge, shirt) in zip(path, rows, strict=True)):
        return [parts[:-1] for parts in path]
    return path


def cheek_mark(image, geometry):
    """Only keep a compact dark fleck surrounded by skin on all sides."""
    _, _, center, gap, basis = geometry
    axis = basis*(202/gap)
    mat = np.column_stack([axis, [180, 0]-axis@center])
    sample = cv2.warpAffine(image, mat, (360, 88))
    gray = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY).astype(np.float32)
    y, x = np.indices(gray.shape)
    area = (abs(x-180)>82) & (abs(x-180)<150) & (y>=39) & (y<76)
    score = cv2.GaussianBlur(gray,(0,0),6) - cv2.GaussianBlur(gray,(0,0),1.)
    peaks = cv2.dilate(score, np.ones((9,9),np.uint8))
    good = np.nonzero((peaks==score) & area & (score>23))
    theta = np.arange(12)*np.pi/6
    for row,col in sorted(zip(*good), key=lambda k: score[k], reverse=True):
        ring = gray[np.rint(row+np.sin(theta)*7).astype(int), np.rint(col+np.cos(theta)*7).astype(int)]
        if np.min(ring) > gray[row,col]+27 and np.ptp(ring)<35:
            return (int(col)-180, int(row))
    return None


def add_mark(paper, layers, h, point):
    if point is None:
        return layers
    s = np.sign(point[0])
    peak = h.at(point[0],point[1]-2)
    d = unit(np.array([-s*.74,.67])@h.axes)
    ink = paper.corner(1,peak,d,-s*normal(d),87,'cheek')
    a = peak+np.array([-68*s,3.6])@h.axes
    cover = paper.corner(3,a,s*h.axes[0],h.axes[1],174,'cheek')
    if not ink or not cover:
        return layers
    index = next(i for i,p in enumerate(layers) if p['component_role']=='jaw')
    return layers[:index]+[ink,cover]+layers[index:]


def track_words(style, heads, masks, limits, renderer, spare):
    plans = [[] for _ in heads]
    for options in zip(*(accents(style,h) for h in heads)):
        w,_,n,role,ripple,offsets = options[0]
        if spare < n or w not in renderer.assets:
            continue
        for off in offsets:
            trial = []
            for h,guard,opt in zip(heads, masks, options):
                ls = flow_word(w,h,np.array(opt[1])+off,n,limits,role,ripple)
                if not ls or not avoids(ls,guard,renderer):
                    break
                trial.append(ls)
            else:
                for ls,addition in zip(plans,trial):
                    ls.extend(addition)
                spare -= n
                break
    return plans


class Unavailable(ValueError):
    """The whole cut retains its previous drawing if the new style cannot fit."""


def visible_cloth(renderer, layers):
    """Save a filler only if its bottom seam is visible after overlap."""
    fills = [i for i,p in enumerate(layers) if p['component_role']=='hem']
    if not fills:
        return layers
    # Hem, shoulder, neck and lapel surfaces are opaque backgrounds.
    # The visible set is exact at card resolution, including one-pixel gaps.
    covered = np.zeros((459,816),bool)
    keep = []
    for i in range(len(layers)-1,-1,-1):
        p=layers[i]
        (x,y,z,w),rgba = renderer.raster(p)
        area = covered[y:w,x:z]
        mask = rgba[:,:,3] == 1
        if i in fills and not ((~area)&(rgba[:,:,3] > 0)).any():
            continue
        area |= mask
        keep.append(p)
    return keep[::-1]


@dataclass
class _View:
    frames: list
    heads: list
    style: Style
    point: tuple | None
    masks: list
    jaws: list
    locked: tuple = ()
    anchor: int = 0


def _wardrobe(view, paper, renderer):
    frames, heads, style = view.frames, view.heads, view.style
    point, masks, jaws = view.point, view.masks, view.jaws
    bases = [bare(f['layers']) for f in frames]
    margins = {s: min((h.center[0] if s<0 else 816-h.center[0])-temple(h,s)
                      for h in heads) for s in (-1,1)}

    def wardrobe(front, piping, shade_edge=0, clearance=0):
        rows = []
        available = 200
        for h,guard,layers,jaw in zip(heads,masks,bases,jaws,strict=True):
            channels = dict.fromkeys(front)
            cloth = visible_cloth(renderer,shoulder(paper,h,jaw,style,piping,channels=channels))
            if not cloth:
                return None
            sides_here = [sides(paper,h,style,s,margins[s]<120,channel=channels.get(s),
                                shade_edge=shade_edge, clearance=clearance)
                          for s in (-1,1)]
            if not all(sides_here):
                return None
            edge = sides_here[0]+sides_here[1]
            if not avoids(edge,guard,renderer):
                # A moving temple must clear the eye in every pose. Widen
                # the roots for the whole cut, keeping the hem fixed.
                if clearance < 30:
                    return wardrobe(front, piping, shade_edge, clearance+6)
                return None
            base = add_mark(paper,layers,h,point)+cloth[:4]
            rows.append((base,edge,cloth[4:]))
            available = min(available,200-len(base)-len(edge)-len(cloth[4:]))
        if available >= 8:
            return rows, available

    # Any change of wardrobe is per cut. A close-up or a blink must not toggle
    # one shoulder in and out, or remove existing eyelids to make it fit.
    near = -1 if style.light_side < 0 else 1
    choices = [(-1,1), (near,), ()] if style.light else [(near,), ()]
    for front in choices:
        result = wardrobe(front,False)
        if result is not None:
            break
    else:
        raise Unavailable('Cannot fit shoulders, side locks and fringe')
    rows, available = result
    if style.light and abs(style.light_side)*style.shade>.26 and available>=17:
        for count in (2,3):
            shaded = wardrobe(front,False,count)
            if shaded is not None and shaded[1]>=15:
                rows,available = shaded
                break
        shadow = shade_locks(paper, renderer, rows, heads, -near, style.shade)
        if shadow and all(avoids(edge, g, renderer)
                          for (_, edge, _), g in zip(shadow, masks, strict=True)):
            remaining = min(200-len(base)-len(edge)-len(shirt) for base,edge,shirt in shadow)
            if remaining >= 10:
                rows, available = shadow, remaining
                if available >= 13:
                    crown = shade_crown(paper, renderer, rows, -near, style.shade)
                    if crown and all(avoids(edge, g, renderer)
                                     for (_, edge, _), g in zip(crown, masks, strict=True)):
                        rows, available = crown, available - 1
    elif len(front)<2 and available>=18:
        trimmed = wardrobe(front,True)
        if trimmed is not None and trimmed[1]>=15:
            rows,available = trimmed
    if style.field is not None:
        rows, available = recover_fringe_space(renderer, rows, available, 18)
    # Reserve the actual cost of the cheek lock in the busiest blink.
    curls = (cheek_curl(paper, renderer, heads, masks, jaws, rows, available)
             if style.light and available >= 10 else None)
    return rows, available, curls


def plan_cut(frames, heads, style, point, renderer, limits, masks, jaws):
    """Single-view entry for stills and callers with a prepared face guard."""
    return _arrange([_View(frames, heads, style, point, masks, jaws)], renderer, limits)


def _room_for_fold(renderer, rows, stacks):
    """Trade at most one identical black hem for the crown in a busy pose."""
    revised = []
    for (base, edge, shirt), bangs in zip(rows, stacks, strict=True):
        if len(base)+len(edge)+len(shirt)+len(bangs) >= 200:
            prefix = base+bangs+edge
            for index, item in enumerate(shirt):
                if item['component_role'] != 'hem':
                    continue
                shorter = shirt[:index]+shirt[index+1:]
                if np.array_equal(renderer.render(prefix+shirt), renderer.render(prefix+shorter)):
                    shirt = shorter
                    break
            else:
                return None
        revised.append((base, edge, shirt))
    return revised


def _arrange(views, renderer, limits):
    """Keep clothing local to a cut, but solve the fringe for the whole identity."""
    paper = Paper(limits)
    style = views[0].style
    heads = [h for view in views for h in view.heads]
    masks = [m for view in views for m in view.masks]
    wardrobe = [_wardrobe(v, paper, renderer) for v in views]
    rows = [row for batch, _, _ in wardrobe for row in batch]
    available = min(space for _, space, _ in wardrobe)
    curls = None
    if all(path for _, _, path in wardrobe):
        curls = [row for _, _, path in wardrobe for row in path]
    reserve = max(map(len, curls)) if curls else 0
    fragments = [(v.style.fragment, v.heads[v.anchor], v.masks[v.anchor])
                 for v in views if v.style.fragment is not None]
    fitted = fit_fringe(paper, renderer, style, heads, masks, available-reserve, rows,
                        fragments=fragments if len(views)>1 else ())
    groups = fitted or fit_bangs(paper,renderer,style,heads,masks,available)
    if len(groups)<2:
        raise Unavailable('Insufficient clearance for the fringe')
    spare = available-sum(len(g[0]) for g in groups)
    if fitted and not style.light and spare and not fragments:
        groups = warm_locks(groups, paper, renderer, masks, min(3, spare))
    if reserve > spare:
        curls = None
    extra = None if curls or fitted else track_words(style,heads,masks,limits,renderer,spare)
    stacks = [[p for group in groups for p in group[i]] for i in range(len(rows))]
    def bind_rigs(front=None):
        start = 0
        for view in views:
            stop = start + len(view.heads)
            # The light stack may now contain a moving cheek curl.
            if front is None or not style.light:
                stacks[start:stop] = bind_translation(stacks[start:stop], view.heads, view.masks, renderer)
            if front is not None:
                stacks[start:stop] = steady_tones(
                    renderer, stacks[start:stop], front[start:stop], view.heads, view.masks,
                    field=None if style.light else style.field)
            start = stop

    bind_rigs()
    if fitted and style.light:
        # The cheek tip can expose the same lettering during a turn. Ask
        # for the most visible repairs first over the shared hair budget.
        if curls:
            stacks = [parts + curl for parts, curl in zip(stacks, curls, strict=True)]
        # Try to leave one lining per exposed zone without replacing any
        # visible ink in the underlying expression or wardrobe.
        target = max(map(len, stacks)) + (2 if curls else 1)
        rows, available = recover_fringe_space(renderer, rows, available, target)
        front = [edge + shirt for _, edge, shirt in rows]
        stacks = clean_fringe(paper, renderer, stacks, front, masks, available)
        bind_rigs(front)
        curls = None
    elif fitted and fragments:
        front = [edge + shirt for _, edge, shirt in rows]
        stacks = soften_part(paper, renderer, stacks, front, masks, available)
        rows, available = recover_fringe_space(renderer, rows, available,
                                               len(stacks[0])+2, stacks=stacks)
        stacks = shade_bends(paper, renderer, stacks, front, heads, masks, available,
                             field=style.field)
        room = _room_for_fold(renderer, rows, stacks)
        if room:
            fronts = [edge + shirt for _, edge, shirt in room]
            folded = fold_root(paper, renderer, stacks, fronts, heads, masks, style.field)
            if folded is not stacks:
                stacks, rows, front = folded, room, fronts
        # The new black bevels can otherwise change length as the crown
        # leaves the screen even when the coloured sheets are already bound.
        bind_rigs(front)
        # A sliding corner is only meaningful in the settled rig. Bind the
        # extended root through a pure lift just like the original sheets.
        joined = tuck_glints(renderer, stacks, front, heads, masks, style.field)
        if joined is not stacks:
            stacks = joined
            bind_rigs()
        # Recount after any hem transfer. The sweep either uses the same
        # two spare slots for every cut or pays from the fringe itself.
        room = min(200-len(first)-len(edge)-len(shirt) for first, edge, shirt in rows)
        stacks = sweep_fringe(paper, renderer, stacks, front, heads, masks, style.field, room)
    for i,(first,edge,shirt) in enumerate(rows):
        details = curls[i]+edge if curls else edge+(extra[i] if extra else [])
        stack = first+stacks[i]+details+shirt
        yield [dict(q,z=z,uid=f'ID_{z}') for z,q in enumerate(stack)]


def render8(renderer, layers):
    return np.uint8(np.clip(renderer.render(layers)[:,:,::-1]*255, 0, 255))


def validate_layers(layers, renderer, limits):
    if len(layers)>200:
        raise ValueError('Over 200 layers')
    validate_stock(layers,renderer.assets)
    for i,p in enumerate(layers):
        if (p['z']!=i or not np.isfinite(p['angle']) or not 0<=p['x']<=1 or not 0<=p['y']<=1
                or not limits.minimum(p['asset_key'])-1.e-8<=p['width']<=1):
            raise ValueError(f"Invalid native placement at layer {i}")


def region_hash(image, mask):
    return hashlib.sha256(image[mask.astype(bool)].tobytes()).digest()


def _protect(frames, heads, style, point, renderer, key):
    masks, jaws, locked = [], [], []
    for f,h in zip(frames,heads):
        base = bare(f['layers'])
        image = renderer.render(base)
        guard = face_guard(h,image)
        masks.append(guard)
        locked.append(region_hash(np.uint8(np.clip(image[:,:,::-1]*255,0,255)),guard))
        jaw = [p for p in base if p['component_role']=='jaw']
        jaws.append(renderer.render(jaw).min(2)<.47)

    # A cheek mark is optional. Dropping it across this cut is preferable
    # to abandoning the linked hairstyle or painting over a glint.
    if point is not None:
        for head, mask in zip(heads, masks):
            x, y = np.rint(head.at(*point)).astype(int)
            if mask[max(y-6,0):y+6, max(x-6,0):x+6].any():
                point = None
                break
    anchor = min(range(len(frames)), key=lambda i: abs(frames[i]['source']-key))
    return _View(frames, heads, style, point, masks, jaws, tuple(locked), anchor)


def _finish(views, renderer, limits):
    layouts = _arrange(views, renderer, limits)
    frames = (f for v in views for f in v.frames)
    masks = (mask for v in views for mask in v.masks)
    locked = (digest for v in views for digest in v.locked)
    out = []
    for f,layers,guard,digest in zip(frames,layouts,masks,locked,strict=True):
        validate_layers(layers,renderer,limits)
        image = render8(renderer,layers)
        if region_hash(image,guard) != digest:
            raise Unavailable(f"Eye protection failed at source frame {f['source']}")
        out.append(dict(f,layers=layers,sha=hashlib.sha256(image.tobytes()).hexdigest()))
    return out


def dress_cut(frames, heads, style, point, renderer, limits):
    view = _protect(frames, heads, style, point, renderer, frames[0]['source'])
    return _finish([view], renderer, limits)


def supports_length(frames, heads):
    """Require existing locks below both cheeks. Do not invent long hair."""
    votes = 0
    for f,h in zip(frames,heads):
        sides = set()
        for p in f['layers']:
            if p['component_role'] != 'hair_tone':
                continue
            u,v = (np.array([p['x'],p['y']])*SIZE-h.center) @ h.axes.T
            if v > 120 and abs(u) > 114:
                sides.add(np.sign(u))
        votes += len(sides)==2
    return votes*2 >= len(frames)


def performance_cuts(baseline, ref):
    """Validate the frozen acting intervals shared by both hair renderers."""
    if (baseline.get('style','portrait_words')!='portrait_words'
            or not ref['uncalibrated_background_experiment'] or baseline['schema']!='ournotes.dialogue/2' or baseline['executable']
            or not baseline['uncalibrated_background_experiment']
            or any(baseline[k]!=ref[k] for k in ('first','stop','frame_rate'))):
        raise ValueError('Expected a matching offline dialogue performance')
    frames = baseline['frames']
    cursor = ref['first']
    cuts = [[] for _ in ref['shots']]
    starts = [ref['frames'][shot['start']]['start'] for shot in ref['shots']]+[ref['stop']]
    for f in frames:
        j = f['shot']
        if (not 0<=j<len(cuts) or cursor!=f['start']
                or not starts[j]<=f['start']<=f['source']<f['stop']<=starts[j+1]):
            raise ValueError('Performance has different cuts or missing frame intervals')
        cuts[j].append(f)
        cursor = f['stop']
    if cursor!=ref['stop'] or not all(cuts):
        raise ValueError('Incomplete performance')
    return cuts


def linked_shots(ref):
    """Only pool cuts already linked by the source planner's hair reference."""
    groups = {}
    for j, shot in enumerate(ref['shots']):
        donor = shot.get('hair_reference', j)
        if not 0 <= donor < len(ref['shots']):
            raise ValueError('Invalid hair reference')
        groups.setdefault(donor, []).append(j)
    return groups


def restyle(baseline,ref,images,axes,pivot,renderer,sizes,*,progress=None):
    """Add the same identity programme across each cut of a frozen performance."""
    cuts = performance_cuts(baseline, ref)
    limits = SizeLimits(renderer.assets,sizes)
    output = dict(baseline, executable=False, frames=[], style='portrait_color',fallback_shots=[])
    done = 0
    result = [None]*len(cuts)
    for donor, group in linked_shots(ref).items():
        key = ref['shots'][donor]['key']
        counts = Counter(p['asset_key'] for f in cuts[donor] for p in f['layers']
                         if p['component_role']=='hair_tone')
        try:
            if not counts:
                raise Unavailable('No usable hair reference')
            style = read_style(images[key], axes[key], counts.most_common(1)[0][0])
            if not style.palette_ok:
                raise Unavailable('Hair hue outside the native sheet palette')
            required = (1,3,5,6,16) if style.light else (1,3,5,16)
            if any(background(k) not in renderer.assets for k in required):
                raise Unavailable('Missing wardrobe or hair materials')
            views = []
            for index, j in enumerate(group):
                if progress:
                    progress(done+index, len(cuts))
                shot, cut = ref['shots'][j], cuts[j]
                current = shot['key']
                fragment = None
                if current != key and not style.light and style.field is not None:
                    fragment = cropped_forehead(images[current], axes[current])
                heads = hair_heads(cut, axes[current], shot['scale'], pivot)
                if not supports_length(cut, heads):
                    raise Unavailable('No evidence for long locks on both sides')
                mark = cheek_mark(images[current], axes[current])
                views.append(_protect(cut, heads, replace(style, fragment=fragment),
                                      mark, renderer, current))
            print('shared hair, cuts', [j+1 for j in group], flush=True)
            drawn = _finish(views, renderer, limits)
            offset = 0
            for j in group:
                result[j] = drawn[offset:offset+len(cuts[j])]
                offset += len(cuts[j])
        except Unavailable as exc:
            print(f'Keeping linked word performance: {exc}', flush=True)
            for j in group:
                output['fallback_shots'].append(j+1)
                result[j] = cuts[j]
        done += len(group)
    output['fallback_shots'].sort()
    output['frames'] = [f for cut in result for f in cut]
    return output
