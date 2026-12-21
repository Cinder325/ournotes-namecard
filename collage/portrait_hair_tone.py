"""R00/R09: fit coherent tone in the hair attached to a visible crown."""
import cv2
import numpy as np

from .portrait_geometry import _head_axes
from .limits import SizeLimits
from .portrait_geometry import _expression_guard
from .region_words import _lock_ends, _lock_links, pack_region_words


def hair_tone_region(source, subject, hints):
    """Allow pale locks, using the crown's observed colour rather than saturation."""
    axes = _head_axes(hints)
    if axes is None:
        return np.zeros_like(subject)
    center, across, gap = axes
    down = np.array([-across[1], across[0]])
    yy, xx = np.indices(subject.shape, dtype=np.float32)
    offset = (np.stack((xx, yy), axis=2)-center)/gap
    x, y = offset @ across, offset @ down
    chin = float(((hints['keypoints'][:5, :2]-center) @ down).max()/gap)
    feature = np.zeros(subject.shape, np.uint8)
    for row in hints['features']:
        feature[row['support']] = 1
    if 'reserved_accessory' in hints:
        feature[hints['reserved_accessory']] = 1
    clear = cv2.dilate(feature, np.ones((5, 5), np.uint8)) == 0
    inside = cv2.erode(subject.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    face = hints['face']
    roof = inside & clear & ~face & (np.abs(x) < 1.3) & (y < -.55) & (y > -2.8)
    cheek = inside & clear & face & (np.abs(x) < .65) & (y > .18) & (y < chin-.12)
    if roof.sum() < max(22, .11*gap*gap) or cheek.sum() < 8:
        return np.zeros_like(subject)

    lab = cv2.cvtColor(cv2.GaussianBlur(source, (3, 3), .65), cv2.COLOR_RGB2LAB)
    skin = np.median(lab[cheek], axis=0)
    skin_distance = np.linalg.norm((lab-skin)*[.62, 1., 1.], axis=2)
    roof &= skin_distance > 6.
    if roof.sum() < max(18, .08*gap*gap):
        return np.zeros_like(subject)
    bins = np.array([9., 6., 6.])
    shades, counts = np.unique(np.floor(lab[roof]/bins), axis=0, return_counts=True)
    similar = np.zeros_like(subject)
    for index in np.argsort(-counts, kind='stable')[:4]:
        tone = (shades[index]+.5)*bins
        similar |= np.linalg.norm((lab-tone)*[.52, 1., 1.], axis=2) < 13.
    # A forehead tone may border the fringe, but never let it fill a cheek.
    # Below the eyes, only the flanks that remain connected to the crown qualify.
    upper = (y < -.16) & (np.abs(x) < 2.10) & (y > -3.40)
    flank = (~face & (np.abs(x) > .60) & (np.abs(x) < 2.55)
             & (y >= -.16) & (y < chin+.90))
    candidate = inside & clear & similar & (upper | flank) & (skin_distance > 6.)
    if hints.get('profile_back'):
        # The extrapolated far cheek is unreliable in profile. Follow a
        # dark lock past the visible eye only on the ear side and only
        # while its colour still belongs to the crown.
        eye = next(f['center'] for f in hints['features'] if f['role']=='eye')
        rear = hints['profile_back']*(xx-eye[0])/gap
        depth = (yy-eye[1])/gap
        side = (rear>.22)&(rear<2.75)&(depth>-.95)&(depth<1.52)
        dark = (lab[:,:,0]<skin[0]-13)&(skin_distance>10.)
        candidate |= inside & clear & similar & dark & side
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate.astype(np.uint8))
    anchors = np.bincount(labels[roof & candidate], minlength=count)
    keep = [i for i in range(1, count)
            if anchors[i] >= max(6, int(.025*gap*gap)) and stats[i, cv2.CC_STAT_AREA] >= .07*gap*gap]
    return np.isin(labels, keep)


def _side_shadows(lab,region,hints,skin,seed,x,y,gap):
    """Trace dark streaks below a temple even outside the saliency mask."""
    center,u,_ = _head_axes(hints)
    jaw = (hints['keypoints'][:5,:2]-center)@np.array([u,[-u[1],u[0]]]).T/gap
    if jaw[2,1]<.42 or np.ptp(jaw[:,0])<.8:
        return region
    tone = np.median(lab[seed],axis=0)
    if (skin[0]-tone[0]<14 or np.linalg.norm(tone[1:])<10
            or np.linalg.norm(skin[1:])>30):
        return region
    # Sample the darker half of the crown. The lower hair can be
    # significantly darker than the root but must share its hue.
    shade = np.median(lab[seed & (lab[:,:,0]<=tone[0])],axis=0)
    chroma = np.linalg.norm(lab[:,:,1:]-shade[1:],axis=2)
    luma = lab[:,:,0]
    shadow = ((chroma<10.5)&(luma<min(skin[0]-18,shade[0]+10))&
              (luma>max(3,shade[0]-24)))
    out = region.copy()
    for sign in (-1,1):
        flank = jaw[::(-sign)][:3]
        if (np.diff(flank[:,1])<=0).any():
            continue
        edge = np.interp(y,flank[:,1],sign*flank[:,0])
        outside = (sign*x>np.maximum(.37,edge-.035))&(sign*x<2.)
        side = outside & (y>-.65)&(y<1.6)
        candidate = side & shadow
        # Close thin painted highlights within a lock. Never bridge the
        # gap between the jaw and an unrelated patch of background.
        k = max(3,2*round(.027*gap)+1)
        core = cv2.morphologyEx(np.uint8(candidate),cv2.MORPH_CLOSE,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
        n,labels,stats,_ = cv2.connectedComponentsWithStats(core)
        for i in range(1,n):
            if stats[i,cv2.CC_STAT_HEIGHT]<.56*gap:
                continue
            lock = labels==i
            if ((lock & region & (y<.31)).sum()<.018*gap**2
                    or (lock & (y>.46)).sum()<.025*gap**2):
                continue
            # Uniform surroundings without a matching strand at the
            # temple are not evidence for widening the silhouette.
            if (lock & region).sum()<.08*lock.sum():
                continue
            halo = cv2.dilate(np.uint8(lock),np.ones((k,k),np.uint8))>0
            out |= halo & side & (chroma<13) & (luma<skin[0]-12)
    return out


def extend_locks(frame, region, hints):
    """Grow from observed crown colours on the unmasked, aligned frame.

    The face core, abrupt colour boundaries and isolated lookalikes are
    barriers. No reflection or extrusion of a missing half of the head.
    """
    center,u,gap = _head_axes(hints)
    yy,xx = np.indices(region.shape,dtype=np.float32)
    offset = (np.stack((xx,yy),axis=2)-center)/gap
    x,y = offset@u,offset@[-u[1],u[0]]
    lab = cv2.cvtColor(cv2.GaussianBlur(frame,(3,3),.72),cv2.COLOR_RGB2LAB)
    cheek = hints['face'] & (abs(x)<.55) & (y>.18) & (y<.66)
    if cheek.sum()<20:
        return region
    skin = np.median(lab[cheek],axis=0)
    dist = np.linalg.norm((lab-skin)*[.78,1,1],axis=2)
    seed = region & (abs(x)<1.15) & (y<-.27) & (dist>11)
    if seed.sum()<.075*gap**2:
        return region
    # Sample both temples independently. In backlight the two sides can
    # differ by more than the separation between a cheek and its fringe.
    fit = np.full(region.shape,np.inf)
    for side in (-1,1):
        seeds = seed & (side*x>-.16)
        bins = np.array([8,6,6])
        colours,counts = np.unique(np.floor(lab[seeds]/bins),axis=0,return_counts=True)
        for k in np.argsort(-counts,kind='stable')[:5]:
            if counts[k]<max(10,.025*seeds.sum()):
                continue
            d = np.linalg.norm((lab-(colours[k]+.5)*bins)*[.55,1,1],axis=2)
            fit = np.minimum(fit,d+np.maximum(-side*x-.28,0)*14)
    temple = (abs(x)>.67) & (dist>22) & (fit<10)
    flank = ((abs(x)>.72) & ~hints['face'] | temple) & (y<1.48)
    scope = ((y<-.24) | flank) & (y>-2.3) & (abs(x)<1.97)
    match = scope & (dist>np.maximum(8,fit*.95)) & (fit<13) & (lab[:,:,0]<96)
    # A similarly lit backdrop beyond the original silhouette must
    # match the actual chroma of the crown, not just its coarse bin.
    warm_light = skin[2]>0 and np.linalg.norm(skin[1:])>30
    if warm_light:
        pigment = np.median(lab[seed,1:],axis=0)
        match &= region | (np.linalg.norm(lab[:,:,1:]-pigment,axis=2)<8)
    tone = np.median(lab[seed],axis=0)
    low_light = tone[0]<22 and np.linalg.norm(tone[1:])<16
    if low_light:
        # Unlit walls and locks often share the same coarse colour bin.
        # Require agreement with the actual pigment and an inner anchor.
        exact = np.linalg.norm((lab-tone)*[.42,1,1],axis=2)
        seed = scope & (abs(x)<1.14) & (y<-.18) & (exact<4.8) & (dist>10)
        match = scope & (dist>10) & (exact<5.4) & (abs(x)<1.58)
    # Flood through smooth bands, not across a high-contrast seam to a
    # same-colour wall. Restore only a thin edge after finding components.
    delta = np.linalg.norm(cv2.dilate(lab,None)-cv2.erode(lab,None),axis=2)
    smooth = match & (delta<(6 if low_light else 14))
    n,labels,stats,_ = cv2.connectedComponentsWithStats(np.uint8(smooth))
    attached = np.bincount(labels[seed],minlength=n)
    keep = (attached>.006*gap**2) & (stats[:,cv2.CC_STAT_AREA]>.028*gap**2)
    keep[0] = False
    linked = cv2.dilate(np.uint8(keep[labels]),np.ones((5,5),np.uint8))>0
    # A flat strip running out of frame at the top is a common remnant
    # of the background mask. Require support down the same columns.
    top = np.arange(len(region))[:,None] < .28*gap
    strand = region | (linked & match)
    strip = top & (strand.sum(0)<.31*gap) & (abs(xx-center[0])>1.03*gap)
    extra = linked & match & ~region
    if warm_light:
        # A matching wall can connect to a lit lock above the ear. Do
        # not grow a second curtain across a gap in the source silhouette.
        separation = cv2.distanceTransform(np.uint8(~region),cv2.DIST_L2,5)
        extra &= separation<.19*gap
    if low_light:
        # A side wall already included by saliency can be larger than
        # the face. Only replace that mask if both temples have support.
        supported = linked & match
        if all((supported & (sign*x>.60)).sum()>.13*gap**2 for sign in (-1,1)):
            return supported | (region & (exact<7) & (abs(x)<1.48))
        return region
    initial = region
    if max(.08*gap**2,.07*region.sum())<=extra.sum()<=3.8*gap**2:
        initial = (region | extra) & ~strip
    return _side_shadows(lab,initial,hints,skin,seed,x,y,gap)


def fringe_paths(region,center,across,gap):
    """Find tapered, downward-pointing ends and follow each back into the crown.

    The head axes and inter-eye distance define the search. Work on the
    uncut crown so exclusions around the brows cannot form artificial tips.
    """
    down = np.array([-across[1],across[0]])
    distance = cv2.distanceTransform(np.uint8(region),cv2.DIST_L2,5)
    contours,_ = cv2.findContours(np.uint8(region),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    h,w = region.shape
    reach = max(4,round(.13*gap))
    angles = np.radians(np.arange(-66,67,3))[:,None]
    rays = -np.cos(angles)*down+np.sin(angles)*across
    fan = rays[:,None]*np.linspace(.04,.36,9)[None,:,None]*gap
    candidates = []
    for contour in contours:
        if len(contour)<4*reach:
            continue
        points = contour[:,0].astype(float)
        a = np.roll(points,reach,axis=0)-points
        b = np.roll(points,-reach,axis=0)-points
        mid = (a+b)/2
        depth = (points-center)@down/gap
        lateral = abs((points-center)@across)
        valid = ((lateral<.76*gap)&(depth>-.73)&(depth<np.where(lateral<.26*gap,-.145,-.205))
                 &(mid@down<-.040*gap)&(np.linalg.norm(a-b,axis=1)<1.29*reach))
        for i in np.flatnonzero(valid):
            tip = points[i]
            if np.min(np.minimum(tip,[w-1,h-1]-tip))<.045*gap:
                continue
            # Search directions inside the lock; reject isolated edges and
            # notches which open into skin instead of continuing into hair.
            clearance = cv2.remap(distance,np.float32(tip+fan),None,cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE)/gap
            score = np.minimum(.065,clearance).mean(1)+.02*(rays@mid[i])/reach
            score[clearance[:,:5].min(1)<.005] = -1.
            k = int(np.argmax(score))
            if score[k]<.038 or abs(angles[k,0])>np.radians(54):
                continue
            axis = rays[k]
            # Require a taper with open space on BOTH sides near the tip.
            normal = np.array([-axis[1],axis[0]])
            probes = tip+.043*gap*axis+np.array([-1.,1.])[:,None]*.067*gap*normal
            if np.any(cv2.remap(distance,np.float32(probes[None]),None,cv2.INTER_NEAREST)>0):
                continue
            candidates.append((score[k]-.02*depth[i],tip,axis))
    paths = []
    for _,tip,axis in sorted(candidates,key=lambda item:-item[0]):
        if any(np.linalg.norm(tip-p[0])<.095*gap for p in paths):
            continue
        paths.append(np.array([tip,tip+.33*gap*axis]))
        if len(paths)>=6:
            break
    return paths


def _trace_lock(clearance, tip, axis, center, up, gap):
    """Advance in eye-gap units to a wide, supported part of the crown."""
    turns = np.radians(np.arange(-30, 31, 5))[:, None]
    track = [tip]
    for step in range(1, 23):
        rays = np.cos(turns)*axis + np.sin(turns)*np.array([-axis[1], axis[0]])
        probes = track[-1] + rays[:, None]*np.linspace(.01, .18, 18)[None, :, None]*gap
        space = cv2.remap(clearance, np.float32(probes), None, cv2.INTER_LINEAR)/gap
        score = (np.minimum(space, .14).mean(1) + .018*(rays @ up)
                 - .025*np.abs(turns[:, 0]))
        score[(space[:, :5].min(1) <= 0) | (rays @ up < .38)] = -1
        k = int(score.argmax())
        if score[k] < 0:
            break
        axis = rays[k]
        track.append(probes[k, 4])
        depth = (track[-1]-center) @ up/gap
        # A close crop can end mid-lock. Allow a narrower root only
        # where the same strand keeps going all the way off the canvas.
        edge = track[-1]+np.arange(0.,.25,.01)[:,None]*axis*gap
        inside = ((edge>=0)&(edge<[clearance.shape[1],clearance.shape[0]])).all(1)
        clipped = (not inside.all() and space[k,4]>=.055 and
                   cv2.remap(clearance,np.float32(edge[inside][None]),None,cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE).min()>.018*gap)
        if step >= 9 and depth >= .69 and (space[k, 4] >= .09 or clipped):
            return np.array(track)
    return None


def _word_poses(key, width, start, target, insets, gap, region, blocked):
    """Aim along a chord of the traced lock and try both ends of the word."""
    h, w = region.shape
    span = width*w
    dx, dy = target-start
    theta = np.arctan2(dy, dx)
    for turn in (0., -7., 7., -14., 14.):
        angle = theta + np.radians(turn)
        ray = np.array([np.cos(angle), np.sin(angle)])
        for inset in insets:
            origin = start + ray*inset*gap
            end = origin + ray*span
            pos = (origin+end)/2
            # Reject shortcuts across skin, guards or a gap between locks.
            line = np.rint(np.linspace(start, end, int(span+inset*gap)+2)).astype(int)
            x,y = line.T
            if (x.min()<0 or x.max()>=w or y.min()<0 or y.max()>=h
                    or not region[y,x].all() or blocked[y,x].any()):
                continue
            for flip in (0., 180.):
                pose = dict(asset_key=key, x=float(pos[0]/w), y=float(pos[1]/h),
                            width=width, angle=float(-np.degrees(angle)+flip))
                yield pose, origin, end, ray, turn


def _lock_words(renderer, track, gap, region, blocked, keys, limits, base, room):
    """Search short chains. Only commit one whose visible ink reaches the root."""
    h, w = region.shape
    length = (len(track)-1)*.05*gap
    # Each partial fit carries its real ink end and the nominal sprite end.
    beam = [(0., [], track[0], track[0], 0.)]
    for _ in range(min(room, 3)):
        partial, complete = [], []
        for cost, chain, start, ink_end, progress in beam:
            occupied = blocked.copy()
            for pose in chain:
                (l,t,r,b), rgba = renderer.raster(pose)
                occupied[t:b,l:r] |= rgba[:, :, 3] > .01
            insets = (0., .012, .024) if chain else (0., .025, .05, .075, .10, .12)
            widths = []
            for key in keys:
                cap = renderer.assets[key].capacity
                if cap is not None and sum(p['asset_key']==key for p in (*base,*chain)) >= cap:
                    continue
                minimum = limits.minimum(key)
                widths.extend((key, minimum*s) for s in (1., 1.25, 1.55, 1.9))
                remaining = float(np.linalg.norm(track[-1]-start)/w)
                if minimum < remaining < 1.9*minimum:
                    widths.append((key, remaining))
            for key, width in widths:
                span = width*w
                if width > 1. or progress+span > length+.18*gap:
                    continue
                target = track[min(len(track)-1, round((progress+span)/(.05*gap)))]
                poses = _word_poses(key, width, start, target, insets, gap, region, blocked)
                for pose, origin, end, ray, turn in poses:
                    (l,t,r,b), rgba = renderer.raster(pose)
                    if l == 0 or t == 0 or r == w or b == h:
                        full = renderer.sprite(key, max(1, round(width*w)), round(pose['angle'],2))
                        if rgba.shape != full.shape:
                            continue
                    if np.any(occupied[t:b,l:r] & (rgba[:,:,3]>0)):
                        continue
                    ink = np.ptp(rgba[:,:,:3],axis=2)>.10
                    if ink.sum()<8 or (ink & ~region[t:b,l:r]).sum()>max(2,.025*ink.sum()):
                        continue
                    iy,ix = np.nonzero(ink)
                    pixels = np.column_stack((ix+l, iy+t))
                    distance = np.linalg.norm(pixels-ink_end,axis=1).min()/gap
                    if distance > (.045 if chain else .14):
                        continue
                    along = (pixels-origin) @ ray
                    if np.ptp(along) < .6*span:
                        continue
                    tail = pixels[along >= along.max()-max(1., .012*gap)].mean(0)
                    delta = np.linalg.norm(track-tail,axis=1)
                    advance = int(delta.argmin())*.05*gap
                    error = delta.min()/gap
                    if error > .075 or advance <= progress:
                        continue
                    merit = cost + distance + error + .001*abs(turn)
                    words = [*chain, pose]
                    if delta[-1] <= .035*gap:
                        complete.append((merit, words))
                    else:
                        partial.append((merit, words, end, tail, advance))
        if complete:
            return min(complete, key=lambda row: row[0])[1]
        # Keep distinct lengths so a longer straight word cannot crowd out a bend.
        beam = []
        for row in sorted(partial, key=lambda p: p[0]-.18*p[4]/gap):
            if all(np.linalg.norm(row[2]-p[2]) > .035*gap for p in beam):
                beam.append(row)
                if len(beam) == 4:
                    break
        if not beam:
            break
    return []


def profile_lock(region, eye, back, gap):
    """Track a separate, tapering side lock. Return the same arc steps as _trace_lock."""
    h,w = region.shape
    x,y = eye
    samples = []
    for row in range(max(0,round(y-.20*gap)),min(h,round(y+1.52*gap))):
        spans = np.flatnonzero(np.diff(np.r_[False,region[row],False])).reshape(-1,2)
        options = []
        for left,right in spans:
            middle = (left+right-1)/2
            rear = (middle-x)*back
            if not .19*gap<rear<1.35*gap or not .04*gap<=right-left<.43*gap:
                continue
            if samples and abs(middle-samples[-1][0])>.09*gap:
                continue
            options.append([middle,row])
        if not options:
            if len(samples)>.70*gap:
                break
            samples.clear()
            continue
        samples.append(min(options,key=lambda p:abs(p[0]-(samples[-1][0] if samples else x))))
    if len(samples)<.70*gap or samples[0][1]>y+.25*gap:
        return None
    curve = np.array(samples[::-1])
    curve[:,0] = cv2.GaussianBlur(curve[:,0],(1,7),1.5).ravel()
    arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(curve,axis=0),axis=1))]
    steps = np.arange(0.,arc[-1],.05*gap)
    return np.column_stack([np.interp(steps,arc,c) for c in curve.T])


def _side_track(free,center,across,gap,sign):
    """Trace a connected temple-to-tip path in head coordinates."""
    down = np.array([-across[1],across[0]])
    depths = np.arange(-.42,1.55,.04)
    offsets = np.arange(.40,1.91,.02)
    points = center+gap*(depths[:,None,None]*down+sign*offsets[None,:,None]*across)
    dist = cv2.distanceTransform(np.pad(np.uint8(free),1),cv2.DIST_L2,5)[1:-1,1:-1]
    clearance = cv2.remap(dist,np.float32(points),None,cv2.INTER_LINEAR)/gap
    # A path must start above the eyes. Keep separate branches alive
    # through an ear or ribbon and follow the longest supported one.
    moves = abs(offsets[:,None]-offsets[None,:])
    cost = np.where(moves<=.041,1.8*moves,np.inf)
    gains = np.minimum(clearance,.105)-.026*abs(offsets-.88)
    score = np.where(clearance[0]>.025,gains[0],-np.inf)
    back = []
    for t in range(1,len(depths)):
        options = score[:,None]-cost
        best = options.max(0)
        if depths[t]<-.07:
            best = np.maximum(best,0.)
        new = np.where(clearance[t]>.022,best+gains[t],-np.inf)
        if depths[t]>=-.07 and not np.isfinite(new).any():
            break
        back.append(np.where(best>0,options.argmax(0),-1))
        score = new
    if depths[len(back)]<.52 or not np.isfinite(score).any():
        return None
    j = score.argmax()
    path = []
    for t in range(len(back),-1,-1):
        path.append(points[t,j])
        if t==0 or back[t-1][j]<0:
            break
        j = back[t-1][j]
    if len(path)<24:
        return None
    return np.array(path)


def _strand_nodes(track,count,trim,taper):
    """Place the narrow end first, then spend progressively longer chords at the root."""
    arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(track,axis=0),axis=1))]
    t = np.linspace(0.,1.,count+1)
    steps = (trim+(1.-2*trim)*(t-taper*t*(1.-t)))*arc[-1]
    # Smooth in arc length, not image rows, so tilted heads work identically.
    radius = .11*arc[-1]/count
    smooth = np.exp(-.5*((steps[:,None]-arc)/radius)**2)
    nodes = (smooth@track)/smooth.sum(1,keepdims=True)
    exact = np.column_stack([np.interp(steps,arc,c) for c in track.T])
    nodes[[0,-1]] = exact[[0,-1]]
    return nodes


def _strand_fit(renderer,key,nodes,region,blocked,minimum):
    h,w = region.shape
    chain = []
    last = None
    quality = 0.
    for i,(a,b) in enumerate(zip(nodes,nodes[1:])):
        length = np.linalg.norm(b-a)
        width = max(minimum,(length+3)/w)
        if width>min(1.,1.75*minimum) or width*w-length>7:
            return None
        ray = (b-a)/length
        options = []
        for flip in (0.,180.):
            angle = float(-np.degrees(np.arctan2(ray[1],ray[0]))+flip)
            middle = .5*(a+b)
            pose = dict(asset_key=key,x=float(middle[0]/w),y=float(middle[1]/h),width=float(width),angle=angle)
            (l,t,r,d),sprite = renderer.raster(pose)
            ink = np.ptp(sprite[:,:,:3],2)>.10
            if (np.any(blocked[t:d,l:r] & (sprite[:,:,3]>0))
                    or (ink & ~region[t:d,l:r]).sum()>.02*ink.sum() or ink.sum()<8):
                continue
            pts = np.argwhere(ink)[:,::-1]+[l,t]
            along = (pts-a)@ray
            start = pts[along<=along.min()+2]
            tail = pts[along>=along.max()-2]
            gap = 0. if last is None else np.linalg.norm(start[:,None]-last,axis=2).min()
            if gap>.010*w:
                continue
            # Thin punctuation and ellipsis ends make better tips than the
            # blunt edge of a full glyph. Measure the ink after rotation.
            tip = along<.26*length
            narrow = np.clip(1.-tip.mean()/.26,-.5,.8)
            score = 1.-.085*gap+(.55*narrow if i==0 else 0.)
            options.append((score,pose,tail))
        if not options:
            return None
        score,pose,last = max(options,key=lambda p:p[0])
        chain.append(pose)
        quality += score
    return quality/len(chain),chain


def _side_chain(renderer,track,region,blocked,keys,limits,base,room):
    """Follow the observed arc with complete words. Prefer a smaller terminal word."""
    best = None
    for key in keys:
        cap = renderer.assets[key].capacity
        available = room if cap is None else min(room,cap-sum(p['asset_key']==key for p in base))
        minimum = limits.minimum(key)
        for count in range(2,min(5,available)+1):
            for trim in (0.,.035,.075):
                for taper in (.36,.19,0.):
                    nodes = _strand_nodes(track,count,trim,taper)
                    fit = _strand_fit(renderer,key,nodes,region,blocked,minimum)
                    if not fit:
                        continue
                    quality,chain = fit
                    error = 0.
                    for a,b in zip(nodes,nodes[1:]):
                        points = np.linspace(a,b,11)
                        error += np.mean(np.linalg.norm(points[:,None]-track,axis=2).min(1))
                    ratio = chain[0]['width']/chain[-1]['width']
                    merit = quality+.8*(1.-ratio)-2.*trim-.075*error/count-.03*count
                    if best is None or merit>best[0]:
                        best = merit,chain
    return best[1] if best else []


def place_fringe(renderer,region,guard,hints,keys,sizes,room,base):
    """Fit whole words from each taper back into the crown, or skip that taper."""
    axes = _head_axes(hints)
    if axes is None:
        return [],[]
    center,across,gap = axes
    factor = renderer.width/hints['face'].shape[1]
    gap *= factor
    center = center*factor
    up = np.array([across[1], -across[0]])
    paths = fringe_paths(region,center,across,gap)
    side_track = None
    if hints.get('profile_back'):
        eye = next(f['center'] for f in hints['features'] if f['role']=='eye')
        side_track = profile_lock(region & ~guard, eye*factor, hints['profile_back'], gap)
        if side_track is not None:
            paths.insert(0,side_track[[0,-1]])
    limits = SizeLimits(renderer.assets,sizes)
    anchors = []
    blocked = guard.copy()
    side_room = min(room, 200-len(base))
    room = min(side_room,6)
    for index,(tip,root) in enumerate(paths):
        if len(anchors)>=room:
            break
        clearance = cv2.distanceTransform(np.uint8(region & ~blocked),cv2.DIST_L2,5)
        track = (side_track if index==0 and side_track is not None else
                 _trace_lock(clearance, tip, (root-tip)/np.linalg.norm(root-tip), center, up, gap))
        if track is None:
            continue
        words = _lock_words(renderer, track, gap, region, blocked, keys, limits,
                            [*base,*anchors], room-len(anchors))
        for i,pose in enumerate(words):
            (l,t,r,b),rgba = renderer.raster(pose)
            blocked[t:b,l:r] |= rgba[:,:,3]>.01
            purpose = 'whole_native_word_along_fringe' if i else 'whole_native_word_at_fringe_tip'
            anchors.append(dict(pose,uid=f'FRINGE_{len(anchors)}',component_role='hair_tone',
                                purpose=purpose,z=len(base)+len(anchors)))
    if not hints.get('profile_back'):
        for sign in (-1,1):
            track = _side_track(region & ~blocked,center,across,gap,sign)
            if track is None:
                continue
            chain = _side_chain(renderer,track,region,blocked,keys,limits,
                                [*base,*anchors],side_room-len(anchors))
            for pose in chain:
                (l,t,r,b),rgba = renderer.raster(pose)
                blocked[t:b,l:r] |= rgba[:,:,3]>.01
                anchors.append(dict(pose,uid=f'FRINGE_{len(anchors)}',component_role='hair_tone',
                                    purpose='whole_native_word_along_temple',z=len(base)+len(anchors)))
    return anchors,paths


def _tone_palette(assets, sizes, source, region, *, match_dark=False, preserve_hue=False):
    """Compare the visible pigment family at a range of white-space densities."""
    observed = cv2.cvtColor(source[region][None], cv2.COLOR_RGB2LAB)[0]
    lab = np.median(observed, axis=0)
    sample_chroma = np.linalg.norm(observed[:, 1:], axis=1)
    pigmented = ((sample_chroma >= max(9., np.percentile(sample_chroma, 63)))
                 & (observed[:, 0] <= np.percentile(observed[:, 0], 72)))
    # A pale highlight can borrow the colour of the room. Use enough
    # chromatic shadow pixels to establish the hair's pigment direction.
    direction = np.median(observed[pigmented, 1:], axis=0) if pigmented.mean() >= .16 else lab[1:]
    chroma = float(np.linalg.norm(direction))
    measured = sizes.get('asset_limits', {})
    ranked = []
    for key, asset in assets.items():
        if not asset.text or not measured.get(key, {}).get('measured'):
            continue
        pigment = np.float32(asset.color)
        diluted = 1.-np.float32([[.28], [.43], [.58], [.78]])*(1.-pigment)
        tones = cv2.cvtColor(diluted[None], cv2.COLOR_RGB2LAB)[0]
        pigment_lab = cv2.cvtColor(pigment.reshape(1, 1, 3), cv2.COLOR_RGB2LAB)[0, 0]
        pigment_chroma = float(np.linalg.norm(pigment_lab[1:]))
        if match_dark and lab[0]<42 and pigment_lab[0]>lab[0]+25:
            continue
        agreement = float(direction @ pigment_lab[1:])/max(1., chroma*pigment_chroma)
        if (chroma > 3.5 and agreement < .45) or (chroma <= 3.5 and pigment_chroma > 43.):
            continue
        if lab[0] > 80. and pigment_lab[0] < 48.:
            continue
        errors = np.linalg.norm((tones-lab)*[.63, 1., 1.], axis=1)
        # Slightly prefer smaller motifs, which can follow separated locks.
        rank = float(errors.min()) + (1.-agreement)*min(28., chroma*4.) + 28.*measured[key]['minimum_visible_width']
        ranked.append((rank, key, pigment, agreement))
    if not ranked:
        return [], None
    if match_dark:
        # R42: hue alone turns muted warm highlights into bright orange letters.
        # Prefer a related low-chroma ink when the sampled hair is muted.
        muted = [row for row in ranked if np.ptp(row[2]) <= .38]
        hue_loss = max(row[3] for row in ranked)-max((row[3] for row in muted),default=-1.)
        if muted and chroma < 38. and (not preserve_hue or chroma<22. or hue_loss<.16):
            ranked = muted
    if chroma > 3.5:
        nearest_hue = max(item[3] for item in ranked)
        ranked = [item for item in ranked if item[3] >= nearest_hue-.06]
    ranked.sort(key=lambda item: (item[0], item[1]))
    limit = ranked[0][0]+12.
    return [key for rank, key, _, _ in ranked[:4] if rank <= limit], ranked[0][2]


def _ink_tips(renderer,pose,axis):
    (x,y,r,b),sprite = renderer.raster(pose)
    pixels = np.argwhere(np.ptp(sprite[:,:,:3],axis=2)>.10)[:,::-1]+[x,y]
    if not len(pixels):
        return _lock_ends([pose],renderer.width,renderer.height)[0][0]
    distance = pixels@axis
    return np.array([pixels[distance<=distance.min()+2].mean(0),
                     pixels[distance>=distance.max()-2].mean(0)])


def _join_loose_ends(renderer,words,region,blocked):
    """Close breaks between coloured strokes without disconnecting the chain."""
    if len(words)<2:
        return words,0
    h,w = region.shape
    ends,unit = _lock_ends(words,w,h)
    painted = np.array([_ink_tips(renderer,p,u) for p,u in zip(words,unit)])
    free = region & ~blocked
    radius = .016*w
    ink_radius = .0098*w
    count = np.zeros((h,w),np.int16)
    def mark(pose,sign):
        (x,y,r,b),sprite = renderer.raster(pose)
        count[y:b,x:r] += sign*(sprite[:,:,3]>.35)
    for pose in words:
        mark(pose,1)
    result = list(words)
    moved = 0
    for i,pose in enumerate(words):
        if (not pose['purpose'].startswith('whole_native_word_fills_')
                or _lock_links(painted,unit,painted[i],unit[i],free,ink_radius).any()):
            continue
        neighbours = _lock_links(ends,unit,ends[i],unit[i],free,radius)>0
        mark(pose,-1)
        def quality(p):
            (x,y,r,b),rgba = renderer.raster(p)
            ink = np.ptp(rgba[:,:,:3],axis=2)>.10
            if np.any((rgba[:,:,3]>1.e-7)&blocked[y:b,x:r]):
                return -1.
            if (ink&~region[y:b,x:r]).sum()>.025*ink.sum():
                return -1.
            conflict = ((count[y:b,x:r]>0)&(rgba[:,:,3]>.35)).sum()
            return ink.sum()-.85*conflict
        initial = quality(pose)
        best = None
        for k in (0,1):
            delta = painted-painted[i,k]
            alignment = unit@unit[i]
            for j,l in np.argwhere((np.linalg.norm(delta,axis=2)<2.45*radius)&(abs(alignment[:,None])>.84)):
                if i==j or (k==l)==(alignment[j]>0):
                    continue
                # Hold the remote end near the original track. Bring the
                # near end to within a few pixels of the neighbouring tip.
                old = ends[i,1-k]
                ray = (ends[i,k]-old)/(pose['width']*w)
                target = painted[j,l]-ray*2.
                for factor in (1.,.8,.6,.4):
                    diff = (target-painted[i,k])*factor
                    tangent = ray*(pose['width']*w)+diff*.7
                    tangent /= np.linalg.norm(tangent)
                    pos = ends[i,k]+diff-.5*pose['width']*w*tangent
                    if not (0<=pos[0]<w and 0<=pos[1]<h):
                        continue
                    theta = -np.degrees(np.arctan2(tangent[1],tangent[0]))
                    proposal = dict(pose,x=float(pos[0]/w),y=float(pos[1]/h),angle=float(theta+(180 if k==0 else 0)))
                    tip,direction = _lock_ends([proposal],w,h)
                    gain = _lock_links(tip,direction,ends[j],unit[j],free,radius)[0]
                    if gain<.28:
                        continue
                    if neighbours.any() and not _lock_links(ends[neighbours],unit[neighbours],
                            tip[0],direction[0],free,radius).all():
                        continue
                    value = quality(proposal)
                    if value<max(8.,.92*initial):
                        continue
                    tips = _ink_tips(renderer,proposal,direction[0])
                    separation = np.linalg.norm(tips[k]-painted[j,l])
                    if separation>=ink_radius or not _lock_links(tips[None],direction,
                            painted[j],unit[j],free,ink_radius)[0]:
                        continue
                    score = gain+.5*value/max(8.,initial)-.018*np.linalg.norm(diff)-.045*separation
                    if best is None or score>best[0]:
                        best = score,proposal,tip[0],direction[0],tips
        if best:
            _,result[i],ends[i],unit[i],painted[i] = best
            moved += 1
        mark(result[i],1)
    return result,moved


def _connected_words(renderer, candidate, start, original, gap):
    """Discard a lone glyph in a recovered patch with no visible link to the head."""
    count = np.zeros(original.shape,np.uint16)
    glyphs = []
    for pose in candidate[start:]:
        (l,t,r,b),sprite = renderer.raster(pose)
        ink = np.ptp(sprite[:,:,:3],axis=2)>.10
        count[t:b,l:r] += ink
        glyphs.append((l,t,r,b,ink))
    keep = candidate[:start]
    pad = round(.14*gap)
    for pose,(l,t,r,b,ink) in zip(candidate[start:],glyphs):
        if (pose['purpose']=='whole_native_word_fills_observed_hair_tone_region'
                and not (original[t:b,l:r] & ink).any()):
            count[t:b,l:r] -= ink
            x0,y0 = max(l-pad,0),max(t-pad,0)
            distance = cv2.distanceTransform(np.uint8(count[y0:b+pad,x0:r+pad]==0),cv2.DIST_L2,5)
            near = np.any(ink & (distance[t-y0:b-y0,l-x0:r-x0]<=pad))
            count[t:b,l:r] += ink
            if not near:
                continue
        keep.append(dict(pose,z=len(keep)))
    return keep


def fit_hair_tone(renderer, layers, source, subject, hints, sizes, budget, *, excluded=None):
    """Place calibrated whole stamps in hair and verify the composed coverage gain."""
    before = renderer.render(layers)
    room = budget-len(layers)
    if room <= 0:
        return layers, before, {'status': 'no_budget', 'layers': 0}
    shape = renderer.width, renderer.height
    region = hair_tone_region(source, subject, hints)
    recovered = 0
    if hints.get('expression_focus') and 'hair_frame' in hints and region.any():
        expanded = extend_locks(hints['hair_frame'],region,hints)
        recovered = int((expanded & ~region).sum())
        if not np.array_equal(expanded,region):
            original = cv2.resize(np.uint8(region),shape,interpolation=cv2.INTER_NEAREST)>0
            source = np.where(expanded[:,:,None],hints['hair_frame'],source)
            subject = subject | expanded
            region = expanded
    native_region = cv2.resize(region.astype(np.uint8), shape, interpolation=cv2.INTER_NEAREST) > 0
    guard = _expression_guard(renderer, layers, before, hints)
    guard |= cv2.resize(subject.astype(np.uint8), shape, interpolation=cv2.INTER_NEAREST) == 0
    if excluded is not None:
        guard |= cv2.resize(excluded.astype(np.uint8), shape, interpolation=cv2.INTER_NEAREST) > 0
    native_region &= ~guard
    if not native_region.any():
        return layers, before, {'status': 'no_hair_evidence', 'layers': 0}
    native_source = cv2.resize(source, shape, interpolation=cv2.INTER_LINEAR)
    # A recovered sleeve changes which lower hair pixels survive erosion.
    # For long hair use the head for colour, but keep the entire length for fitting.
    palette_source, sample = native_source, native_region
    if hints.get('sample_head_colour'):
        _, top, _, height = hints['face_box']
        head = region.copy()
        head[int(top+height):] = False
        if 24 <= head.sum() < .88*region.sum():
            palette_source, sample = source, head
    keys, pigment = _tone_palette(renderer.assets, sizes, palette_source, sample,
                                  match_dark=hints.get('solo_expression',False),
                                  preserve_hue=hints.get('expression_focus',False))
    if not keys and hints.get('expression_focus'):
        # Almost black locks can have no sufficiently dark measured word.
        # Sample the brighter, chromatic streaks, excluding small glints.
        lab = cv2.cvtColor(palette_source,cv2.COLOR_RGB2LAB)
        light = lab[:,:,0]
        chroma = np.linalg.norm(lab[:,:,1:],axis=2)
        if np.median(light[sample])<22:
            lit = sample & (light>np.percentile(light[sample],75)) & (chroma>np.percentile(chroma[sample],75))
            if lit.sum()>=max(25,.06*sample.sum()) and np.linalg.norm(np.median(lab[lit,1:],axis=0))>4:
                keys,pigment = _tone_palette(renderer.assets,sizes,palette_source,lit)
    if hints.get('expression_focus') and keys:
        thin = [k for k in keys if renderer.assets[k].rgba.shape[0]/renderer.assets[k].rgba.shape[1]<.22]
        if not thin and hints.get('profile_back'):
            # A thick low-chroma glyph can cover the entire side lock.
            # Compare slender pigments against the observed crown again,
            # before the muted-palette preference, using measured stock only.
            narrow = {k:a for k,a in renderer.assets.items()
                      if a.text and a.rgba.shape[0]/a.rgba.shape[1]<.20 and a.capacity!=0}
            thin,_ = _tone_palette(narrow,sizes,palette_source,sample)
        if thin:
            keys = thin
            pigment = np.float32(renderer.assets[keys[0]].color)
    if not keys:
        return layers, before, {'status': 'no_calibrated_palette', 'layers': 0}

    # Target colours are for ranking only. Exported layers keep the full art.
    # The strongest isolated bits of lettering are penalized relative to the
    # neighbouring lighter bands.
    luma = cv2.cvtColor(native_source, cv2.COLOR_RGB2GRAY)
    low, high = np.percentile(luma[native_region], (20, 80))
    amount = np.clip((high-luma)/max(.08, high-low), 0., 1.)[..., None]
    reference = (pigment[None, None, :]*(.76+.24*amount)+native_source*(.24-.24*amount)).astype(np.float32)
    solo = hints.get('solo_expression', False)
    if solo and not hints.get('expression_focus'):
        # Longer runs follow the observed locks. Reserve space for the collar and hands.
        room = min(room, max(8, round(native_region.sum()/1050)))
    dark = before.mean(2) < .58
    cross = np.zeros_like(dark)
    if recovered:
        # A fringe in front of the cheek may occlude its contour. Only
        # release dark marks contributed by the jaw itself, never lashes,
        # eyebrows, or ink outside the measured source lock.
        no_jaw = renderer.render([p for p in layers if p.get('component_role')!='jaw'])
        cross = dark & native_region & (no_jaw.min(2)>.78)
    base_guard = guard | (dark & ~cross)
    anchors,paths = [],[]
    if hints.get('expression_focus') and hints.get('fringe_anchors',True):
        raw_region = cv2.resize(np.uint8(region),shape,interpolation=cv2.INTER_NEAREST)>0
        anchors,paths = place_fringe(renderer,raw_region,base_guard,hints,keys,sizes,room,layers)
        for anchor in anchors:
            (l,t,r,b),sprite = renderer.raster(anchor)
            base_guard[t:b,l:r] |= np.ptp(sprite[:,:,:3],axis=2)>.10
    def fill(importance=None):
        return pack_region_words(
            renderer.assets, native_source, native_region, pigment, sizes, base=[*layers,*anchors],
            protected=base_guard, budget=room-len(anchors), component_role='hair_tone', palette_keys=keys,
            tone_target=reference, flow_guide='locks' if solo else 'boundary', flow_blur=1.5,
            link_locks=hints.get('expression_focus',False),
            strict_guard=hints.get('expression_focus',False),region_importance=importance,
            sample_step=5 if solo and native_region.sum()<18000 else (7 if cross.any() else 8),
            size_factors=(1., 1.25, 1.55), distance_slack=10., merit_floor=.10,
            max_outside_ratio=.025, halo_penalty=.12, min_gain=2.)
    importance = None
    if hints.get('expression_focus') and not hints.get('profile_back') and not recovered:
        center,u,gap = _head_axes(hints)
        yy,xx = np.indices(region.shape,dtype=np.float32)
        rel = (np.stack((xx,yy),axis=2)-center)/gap
        side,depth = np.abs(rel@u),rel@[-u[1],u[0]]
        band = (side<.68)&(depth<-.29)&(depth>-.68)
        # A straight fringe has no pointed tips to anchor, yet its edge
        # is as important for identification as a pair of lateral locks.
        if band.sum()>=30 and region[band].mean()>.76:
            weight = 1.+.86*((side<.78)&(depth<-.18)&(depth>-.97))
            importance = cv2.resize(np.float32(weight),shape)
    if recovered:
        # Reserve some of the available ink for the narrow sides and
        # ends. Otherwise the largest words all fit on one broad temple.
        center,u,gap = _head_axes(hints)
        yy,xx = np.indices(region.shape,dtype=np.float32)
        rel = (np.stack((xx,yy),axis=2)-center)/gap
        side = np.abs(rel@u)
        depth = rel@[-u[1],u[0]]
        weight = 1.+.56*(side<.72)+.23*(depth>.10)
        weight += .92*((side<.68)&(depth<-.25)&(depth>-.92))
        # Follow the lock next to the cheek before filling the far edge
        # of a ponytail. Avoid isolated accents below a bare temple.
        weight += .83*((side>.66)&(side<1.22)&(depth>-.26)&(depth<.86))
        weight -= .24*((depth>.67)&(side>1.22))
        # At a hair tie two independent locks can run on either side of a
        # narrow gap. Reward their roots without painting over the ribbon.
        for sign in (-1,1):
            outer = region & (sign*(rel@u)>1.29)
            if (outer & (depth>.55)).sum()<.10*gap**2:
                continue
            roots = outer & (depth>-.42)&(depth<.36)
            if roots.sum()>.045*gap**2:
                weight[roots] += .95
        importance = cv2.resize(np.float32(weight),shape)
        if cross.any():
            near = cv2.dilate(np.uint8(cross),np.ones((21,21),np.uint8))>0
            importance[near & native_region] *= 2.1
    candidate, after, packed = fill(importance)
    hsv = cv2.cvtColor(np.float32(pigment).reshape(1, 1, 3), cv2.COLOR_RGB2HSV)[0, 0]

    def coverage(image):
        value = cv2.cvtColor(image[native_region][None], cv2.COLOR_RGB2HSV)[0]
        distance = np.abs(value[:, 0]-hsv[0])
        return round(float(((value[:, 1] >= .12) & (np.minimum(distance, 360.-distance) < 36.)).mean()), 5)

    # A dense side lock can monopolise the candidate pool even when
    # several strands above the eyes have room for whole words.
    balance = None
    if (hints.get('expression_focus') and hints.get('fringe_anchors',True)
            and paths and not hints.get('profile_back')):
        center,u,gap = _head_axes(hints)
        y,x = np.indices(region.shape,dtype=np.float32)
        offset = (np.stack((x,y),axis=2)-center)/gap
        front = (np.abs(offset@u)<.82)&(offset@[-u[1],u[0]]<-.20)
        front = cv2.resize(np.uint8(front),shape,interpolation=cv2.INTER_NEAREST)>0
        forehead, rest = native_region&front,native_region&~front
        if min(forehead.sum(),rest.sum())>.10*(gap*renderer.width/region.shape[1])**2:
            def densities(frame):
                colour = np.ptp(frame,axis=2)>.10
                return [float(colour[z].mean()) for z in (forehead,rest)]
            initial = densities(after)
            if initial[0]<min(.17,.45*initial[1]):
                alternate = fill(np.where(front,3.5,1.))
                improved = densities(alternate[1])
                if (improved[0]>initial[0]+.04 and improved[1]>=.70*initial[1]
                        and coverage(alternate[1])>=.84*coverage(after)):
                    candidate,after,packed = alternate
                    balance = dict(before=initial,after=improved)
    joined = 0
    if hints.get('expression_focus') and not hints.get('profile_back'):
        words,moves = _join_loose_ends(renderer,candidate[len(layers):],native_region,base_guard)
        if moves:
            trial = renderer.render([*layers,*words])
            if coverage(trial)>=.99*coverage(after):
                candidate,after,joined = [*layers,*words],trial,moves
    if recovered:
        linked = _connected_words(renderer,candidate,len(layers),original,gap*renderer.width/region.shape[1])
        if len(linked)!=len(candidate):
            candidate = linked
            after = renderer.render(candidate)
    start, end = coverage(before), coverage(after)
    report = {'region_pixels': int(native_region.sum()), 'coverage_before': start, 'coverage_after': end,
              'palette_keys': keys, 'fit_candidates': packed['fit_candidates'],
              'recovered_lock_pixels': recovered,
              'jaw_pixels_overlapped': int((cross & (np.ptp(after,axis=2)>.10)).sum())}
    if paths or anchors:
        report['fringe'] = dict(axes=[p.round(1).tolist() for p in paths],anchors=len(anchors),
                                protected_unchanged=bool(np.array_equal(after[guard],before[guard])))
        if balance:
            report['fringe']['density_balance'] = balance
    report['temple_words'] = sum(t.get('purpose')=='whole_native_word_along_temple' for t in candidate)
    report['joined_words'] = joined
    if (len(candidate) == len(layers) or end <= start
            or np.max(np.abs(after[guard]-before[guard]), initial=0.) > 2.e-6):
        return layers, before, dict(report, status='no_visible_gain', layers=0, coverage_after=start)
    return candidate, after, dict(report, status='generated', layers=len(candidate)-len(layers))
