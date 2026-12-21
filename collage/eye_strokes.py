"""R00/R42. Rebuild brow bends and the ends of native lash strokes in head space."""
import cv2
import numpy as np


def _snap_tip(start, tip, thickness, up):
    """Keep the rasterised tip attached by pivoting both sheets around the root.

    Check pixel centres near the thin end of the stroke. Leave the
    rendered source images untouched.
    """
    t = tip-start
    length = np.linalg.norm(t)
    t /= length
    n = np.array([-t[1], t[0]])
    if n@up < 0:
        n = -n
    root = tip-t*min(length, 2.5*length/thickness)
    lo = np.floor(np.minimum(root, tip)-5).astype(int)
    hi = np.ceil(np.maximum(root, tip)+5).astype(int)
    y,x = np.ogrid[lo[1]:hi[1],lo[0]:hi[0]]
    x,y = x+.5-start[0], y+.5-start[1]
    along, across = x*t[0]+y*t[1], x*n[0]+y*n[1]
    best = np.inf
    choice = tip
    offsets = (0., .22, -.22, .45, -.45, .75, -.75, 1., -1., 1.5, -1.5, 2., -2.)
    for shift in (0., -1.5, 1.5, -3., 3.):
        for delta in offsets:
            # Test only legal changes of length and angle of the whole pair.
            arm = length+shift
            scale = np.hypot(arm,delta)
            u = (along*arm+across*delta)/scale
            v = (across*arm-along*delta)/scale
            inside = (u>=0) & (v>=0) & (v+u*thickness/scale < thickness)
            count, _, stats, _ = cv2.connectedComponentsWithStats(inside.astype(np.uint8))
            if count < 2:
                continue
            detached = stats[1:,4].sum()-stats[1:,4].max()
            if not detached:
                return tip+delta*n+shift*t
            cost = 10*int(detached)+abs(delta)+abs(shift)*.5
            if cost < best:
                best, choice = cost, tip+delta*n+shift*t
    return choice


def _taper(face, start, tip, thickness, up, role):
    """Expose a triangle between two full sheets, with the cover above it.

    A short stroke uses the short side of the black sheet so its cover
    doesn't continue across the bridge of the nose into the opposite brow.
    """
    tip = _snap_tip(start, tip, thickness, up)
    t = tip-start
    length = np.linalg.norm(t)
    t /= length
    normal = np.array([-t[1], t[0]])
    if normal@up < 0:
        normal = -normal
    short = length < 40
    aspect = 9/16
    along, depth = (aspect, 1.) if short else (1., aspect)
    w, h = face.size
    width = max(w*face.limits.minimum(face.black), (length+1)/along)

    def sheet(key, center, axis, span):
        angle = -np.degrees(np.arctan2(axis[1], axis[0]))+90*short
        return dict(asset_key=key, x=center[0]/w, y=center[1]/h,
                    width=span/w, angle=angle, component_role=role)

    dark = sheet(face.black, start+width*.5*(along*t+depth*normal), t, width)
    # Project all four corners onto the tilted white sheet. Only the
    # intended triangle may protrude from its near edge.
    u = t-normal*thickness/length
    u /= np.linalg.norm(u)
    v = normal+t*thickness/length
    v /= np.linalg.norm(v)
    corners = np.array([a*t*along+b*normal*depth for a in (0,width) for b in (0,width)])
    lo, hi = (corners@u).min(), (corners@u).max()
    offset = thickness*(normal@v)
    span = max(face.limits.minimum(face.paper)*w, (hi-lo+3)/along,
               ((corners@v).max()-offset+2)/depth)
    paper = sheet(face.paper, start+u*(lo+hi)/2+v*(offset+span*depth/2), u, span)
    return [dark, paper]


def _span(face, start, end, width, up, role):
    """Short middle of an arc, ink against the lower edge and both covers above."""
    axis = end-start
    length = np.linalg.norm(axis)
    axis /= length
    normal = np.array([-axis[1],axis[0]])
    if normal@up < 0:
        normal *= -1
    w, h = face.size
    short = role == 'brow'
    along, depth = (9/16, 1.) if short else (1., 9/16)
    span = max(face.limits.minimum(face.black)*w, (length+2)/along)
    angle = -np.degrees(np.arctan2(axis[1],axis[0]))+90*short
    def sheet(key, point, size):
        return dict(asset_key=key,x=point[0]/w,y=point[1]/h,width=size/w,
                    angle=angle,component_role=role)
    center = start+.5*span*(along*axis+depth*normal)
    cover = max(span*1.07, face.limits.minimum(face.paper)*w)
    return [sheet(face.black, center, span),
            sheet(face.paper, center+(width+(cover-span)*depth*.5)*normal, cover),
            sheet(face.paper, end+axis*along*cover*.5+normal*(depth*cover*.5-.4), cover)]


def _edge(group, face):
    """Recover the start, direction and exposed size of a rectangle_layers stroke."""
    dark, side, end = group
    theta = np.radians(dark['angle'])
    tangent = np.array([np.cos(theta), -np.sin(theta)])
    normal = np.array([-tangent[1], tangent[0]])

    def pos(layer):
        return np.array([layer['x'], layer['y']])*face.size

    tangent *= np.sign((pos(end)-pos(dark))@tangent)
    normal *= np.sign((pos(side)-pos(dark))@normal)
    w = face.size[0]
    start = pos(dark)-dark['width']*w*.5*(tangent+9/16*normal)
    length = (pos(end)-start)@tangent-end['width']*w/2
    thickness = (pos(side)-start)@normal-side['width']*w*9/32
    return start, tangent, normal, length, thickness


def _lashes(layers, face, basis, origin, pressure, detailed, signal):
    groups = []
    for p in layers:
        if p['asset_key'] == face.black:
            groups.append([p])
        elif groups and p['asset_key'] == face.paper:
            groups[-1].append(p)
        else:
            return None
    edges = {-1: [], 1: []}
    for group in groups:
        # A pre-existing two-sheet tip is subsumed by the adjoining segment.
        if len(group) == 2 and abs(group[0]['angle']-group[1]['angle']) > .01:
            continue
        if len(group) != 3 or any(abs(p['angle']-group[0]['angle']) > .01 for p in group):
            return None
        s, t, n, length, thickness = _edge(group, face)
        if not (4 < length < 45 and 1 < thickness < 15 and n@basis[1] < -.45):
            return None
        x = (s+t*length-origin)@basis[0]
        side, direction = np.sign(x), np.sign(t@basis[0])
        if side == 0 or direction == 0:
            return None
        edges[side].append((s, s+t*length, thickness, direction))
    result = []
    ceiling = []
    for side in (-1,1):
        pieces = edges[side]
        if {p[3] for p in pieces} != {-1,1}:
            return None
        # Fit both halves in the same head coordinates, always nose to temple.
        # Endpoints come from the native stroke, not the bounding box of a sheet.
        points = np.array([point for start,end,_,_ in pieces for point in (start,end)])
        local = (points-origin) @ basis.T
        x = local[:,0]*side
        lo,hi = min(64.,x.min()),x.max()
        if not 45 <= hi-lo <= 130 or np.ptp(x) < 36 or len(np.unique(x.round(1))) < 3:
            return None
        a,b,c = np.polyfit((x-lo)/(hi-lo),local[:,1],2)
        squeeze = np.clip((56-signal[2 if side < 0 else 7])/22,-.65,1.)
        def at(u):
            # Narrowed eyes press down towards the nose. Keep the middle
            # attached to the iris while lifting the outer third of the arc.
            tilt = pressure*(.5-u)*(12+4*squeeze)
            return origin+np.array([side*(lo+u*(hi-lo)),(a*u+b)*u+c+tilt])@basis
        center = at(.5)
        left, right = at(.25),at(.76)
        outer = at(1.) + side*min(7.,168-hi)*basis[0] - (4+2*squeeze+pressure*2)*basis[1]
        inner = at(0.) - side*4*basis[0]+(2+3*pressure)*basis[1]
        weight = np.clip(max(p[2] for p in pieces)+1.6+pressure+.5*squeeze,6.4,9.7)
        dx = side*basis[0]
        if detailed and pressure > .45:
            p,q = at(.39),at(.61)
            left,right = at(.2),at(.8)
            result.extend(_span(face,p,q,weight,-basis[1],'lash'))
        else:
            p = q = center
        overlap = 1+pressure*1.8
        result.extend(_span(face,p+overlap*dx,left,weight*.84,-basis[1],'lash'))
        result.extend(_span(face,q-overlap*dx,right,weight*.98,-basis[1],'lash'))
        result.extend(_taper(face,left+side*2*basis[0],inner,weight*.65,-basis[1],'lash'))
        result.extend(_taper(face,right-side*2*basis[0],outer,weight*.8,-basis[1],'lash'))
        ceiling.append([(abs((p-origin)@basis[0]), (p-origin)@basis[1]-weight) for p in (left,center,right)])
    return result, ceiling


def _arches(face, signal, basis, origin, pressure, ceiling=None, bridge=0.):
    """An elevated arch peaks above the eye. A low brow turns near the nose."""
    raised = np.clip((-np.mean(signal[[3,8]])-61)/15, 0., 1.)
    result = []
    for i, sign in enumerate((1,-1)):
        _, _, aperture, y, slope = signal[5*i:5*i+5]
        slope = np.clip(slope, -.32, .54)
        level = min(np.clip(.74*y-.26*52,-93,-43), -.47*aperture-11-38*max(0,slope))
        slope *= 1-.80*raised
        level = min(level+.45*raised*(-64-level), -45)
        outer = origin+np.array([-143*sign, level-48*slope+6*pressure+10*raised])@basis
        bend = origin+np.array([(-43-35*raised)*sign+bridge, level+48*slope+7*pressure-2*raised])@basis
        dx = sign*basis[0]
        dy = basis[1]
        low = bend - dy*(1.2+pressure*1.8)
        spread = 10+11*raised
        root = low-spread*dx-(.65*slope*spread)*dy
        joint = low+(6+7*raised)*dx-.4*dy
        tip = low+(21+24*raised)*dx+(-5-9*pressure+raised*9)*dy
        if ceiling is not None:
            gap = 6.4-1.2*pressure
            xs,ys = np.array(ceiling[i]).T
            points = np.array([joint,root,outer])
            px,py = ((points-origin)@basis.T).T
            slope_end = (py[1]-py[0])/(abs(px[1])-abs(px[0]))
            # Allow for the end cover as well as the visible brow. Its short
            # edge extends past the join, above the eyelid on a tilted face.
            reach = abs(px[1])+max(face.limits.minimum(face.black)*1.07,
                                  face.limits.minimum(face.paper))*face.size[0]*9/16
            projected = py[1]+slope_end*(xs-abs(px[1]))
            margin = np.where(xs < reach+8, projected+2-ys, 0.)
            lift = np.clip(max(np.max(np.interp(xs,abs(px),py)+gap-ys),margin.max()),0,12)
            root, joint, tip, outer = [p-lift*dy for p in (root,joint,tip,outer)]
        width = 6.2+pressure*.25-1.7*raised
        result.extend(_taper(face,joint-dx*4+dy*.6,tip,width*1.16,-dy,'brow'))
        result.extend(_span(face,joint,root,width,-dy,'brow'))
        result.extend(_taper(face,root+dx*2,outer,width*.91,-dy,'brow'))
    return result


def blink_arc(face, corners, basis, origin, *, half=False, opening=False):
    """Trace a relaxed lid along each eye's original canthi in head space.

    The two lids share a phase, not a width. A half blink needs a white
    backing above the lash to hide the open eye without moving its pupil.
    """
    result = []
    up = -basis[1]
    for side, pair in zip((-1,1), corners):
        x = np.abs(pair[:,0])
        inner, outer = x.min(),x.max()
        width = outer-inner
        dx = side*basis[0]
        def at(t,level):
            return origin+dx*(inner+width*t)-up*level
        if half:
            # The descending lid relaxes into a shallow bowl. On the way
            # back up the centre lifts first. Carry only the differential
            # canthus height through the blink, never its open-eye height.
            w,h = face.size
            span = max(face.limits.minimum(face.paper)*w,width+23)
            slope = np.clip(pair[x.argmax(),1]-pair[x.argmin(),1],-14.,14.)*.38
            bend = np.clip(width*.045,3.,5.4)
            low = -7. if opening else -4.
            inside = at(-.03,(-1. if opening else -10.)-.5*slope)
            outside = at(1.06,(-4. if opening else -15.)+.5*slope)
            center = at(.5,low-5)+up*span*(9/32)
            result.append(dict(asset_key=face.paper,x=center[0]/w,y=center[1]/h,
                               angle=-np.degrees(np.arctan2(basis[0,1],basis[0,0])),
                               width=span/w,component_role='lash'))
            ease = -1. if opening else 1.
            y = low+ease*bend*.75
            p,q = at(.355,y-.13*slope),at(.60,y+.09*slope)
            left = at(.18,low-.32*slope+.09*ease*bend)
            right = at(.79,low+.29*slope+.06*ease*bend)
            weights = (8.,8.3,8.2,7.4,8.)
        else:
            p,q = at(.36,13),at(.61,12.9)
            left,right = at(.18,10.6),at(.79,9.8)
            inside,outside = at(-.035,4),at(1.07,-3)
            weights = (9.6,8.9,9.4,7.8,9.)
        # Overlap the three chords and two tapered tips to avoid a centre notch.
        result.extend(_span(face,p-2*dx,q+1.5*dx,weights[0],up,'lash'))
        result.extend(_span(face,p+dx,left,weights[1],up,'lash'))
        result.extend(_span(face,q-dx,right,weights[2],up,'lash'))
        result.extend(_taper(face,left+3*dx,inside,weights[3],up,'lash'))
        result.extend(_taper(face,right-3*dx,outside,weights[4],up,'lash'))
        if not half:
            # Keep the fold on the short edge of the sheet. Switching to
            # the long edge at 40 px lets its cover cut across the outer lash.
            fold = min(.34,35/width)
            result.extend(_taper(face,at(.13,-9),at(.13+fold,-5),3.6,up,'lash'))
    return result


def _ink(rgb):
    return (rgb.mean(axis=2)<.57) | (np.ptp(rgb,axis=2)>.16)


def refine_strokes(layers, image, face, signal, basis, origin, pressure, wing, closed, bridge=0.):
    """Replay the pair together. Reject ink spills and loss of unrelated marks."""
    old = [p for p in layers if p['component_role'] == 'lash']
    # The extra central span costs three layers per eye. Reserve both
    # brows and the compact arcs before spending it.
    retained = sum(p['component_role'] not in ('lash','brow') for p in layers)
    detailed = wing and retained+40 <= face.budget
    lashes = (old,None) if closed else _lashes(old, face, basis, origin, pressure, detailed, signal)
    if lashes is None:
        return layers, image, False
    lashes, ceiling = lashes
    # Nose covers used to erase the nearer brow. Hair still goes on top.
    base = [p for p in layers if p['component_role'] not in ('brow','hair_tone')]
    if not closed:
        index = base.index(old[0])
        base = [p for p in base if p['component_role'] != 'lash']
        base[index:index] = lashes
    hair = [p for p in layers if p['component_role'] == 'hair_tone']
    candidate = base+_arches(face, signal, basis, origin, pressure, ceiling, bridge)+hair
    if len(candidate) > face.budget or any(not (0 <= p['x'] <= 1 and 0 <= p['y'] <= 1
                                                and p['width'] <= 1) for p in candidate):
        return layers, image, False
    candidate = [dict(p, uid=f'ACT_{z}', z=z) for z,p in enumerate(candidate)]
    rendered = face.r.render(candidate)
    y,x = np.nonzero((_ink(rendered) ^ _ink(image)) & (np.max(abs(rendered-image), axis=2) > .22))
    u,v = ((np.column_stack((x,y))-origin)@basis.T).T
    if np.any((abs(u)>180) | (abs(u)<10) | (v < -125) | (v > 6)):
        return layers, image, False
    return candidate, rendered, True
