"""R00/R07/R09/R10. Two-tone close-ups from source contrast and colour.

All masks here describe the planning target. A placement always references
one complete calibrated sheet, including those used to expose small details.
"""
import cv2
import numpy as np

from .subject import fill_holes, graphcut, largest


def _disk(radius):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2)


def _caption(rgb, selected, gray):
    """Group thin, nearly neutral high-contrast strokes into low text rows."""
    h, w = gray.shape
    r = max(1, round(h*.012))
    bright = (gray > .69) & (np.ptp(rgb, axis=2) < .14) & selected
    bright[:round(.74*h)] = False
    kernel = np.ones((2*r+1,)*2, np.uint8)
    solid = cv2.morphologyEx(bright.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    strokes = bright & (cv2.dilate(solid, kernel) == 0) & (cv2.erode(gray, kernel) < .54)
    rows = cv2.dilate(strokes.astype(np.uint8), np.ones((2*r+1, 4*r+1), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(rows)
    _, _, width, height, _ = stats.T
    keep = (width > w*.085) & (height < h*.18) & (width > height*2.4)
    keep[0] = False
    return keep[labels] & selected


def _features(gray, selected):
    """Look for two comparable dark lids and a separate lower mouth.

    The masked mean keeps a white cut-out surround from producing dark
    pseudo-eyes. Reject isolated dark clothing and incomplete constellations.
    """
    h = len(gray)
    sigma = h*.024
    mean = cv2.GaussianBlur(gray*selected, (0, 0), sigma)
    mean /= np.maximum(.01, cv2.GaussianBlur(selected.astype(np.float32), (0, 0), sigma))
    interior = cv2.erode(selected.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    shade = (gray < mean-.115) & (gray < .64) & interior
    _, _, stats, centers = cv2.connectedComponentsWithStats(shade.astype(np.uint8))
    candidates = []
    for i, (_, y, w, bh, area) in enumerate(stats[1:], 1):
        if (h*.03 < w < h*.42 and area >= max(4, h*h*.00028) and y < h*.86
                and .78 < w/bh < 8 and area > w*bh*.17):
            candidates.append(i)
    # Bound the search on noisy or highly textured frames.
    candidates = sorted(candidates, key=lambda i: -stats[i, 4])[:32]
    best, score = None, 0.
    for left in candidates:
        lx, ly = centers[left]
        for right in candidates:
            rx, ry = centers[right]
            gap = rx-lx
            if not (.145*h < gap < .8*h and abs(ry-ly) < .25*gap and max(ly, ry) < h*.71):
                continue
            if not (.19*gap <= stats[left, 2] <= .75*gap and .19*gap <= stats[right, 2] <= .75*gap
                    and .35 < stats[left, 4]/stats[right, 4] < 2.85):
                continue
            for mouth in candidates:
                dx, dy = (centers[mouth]-(centers[left]+centers[right])/2)/gap
                mw, mh = stats[mouth, 2:4]
                if not (.39 < dy < 1.12 and abs(dx) < .32 and .105*gap < mw < .62*gap
                        and mh < .39*gap and mw > 1.2*mh):
                    continue
                ids = [left, right, mouth]
                mass = np.prod(stats[ids, 4], dtype=float)**(1/3)
                value = mass/(1+4*abs(dx)+3*abs(ry-ly)/gap+abs(dy-.7))
                if value > score:
                    best, score = ids, value
    if best:
        return centers[best], stats[best, :4]


def _whole_mask(rgb, selected, u, v):
    # R07. Retain the framing. Estimate the background on the planning grid
    # only when a close-up provides both reliable seeds and exterior samples.
    seeds = np.where((abs(u) < 1.48+.38*v.clip(0)) & (v > -1.85),
                     cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    seeds[(abs(u) > 2.05+.36*v.clip(0)) | (v < -2.3)] = cv2.GC_BGD
    seeds[(abs(u) < .69) & (v > -.75) & (v < .84)] = cv2.GC_FGD
    seeds[(abs(u) < .44) & (v > .75) & (v < 1.68)] = cv2.GC_FGD
    seeds[~selected] = cv2.GC_BGD
    if np.count_nonzero(seeds == cv2.GC_BGD) < 5 or np.count_nonzero(seeds == cv2.GC_FGD) < 5:
        return selected
    return graphcut(np.uint8(rgb*255), seeds) & selected


def interpret_color(rgb, selected, legacy, *, whole):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    caption = _caption(rgb, selected, gray)
    extra = {}
    if caption.any():
        # Analysis only. Reconstruct covered colours before estimating masses.
        rgb = cv2.inpaint(np.uint8(rgb*255), np.uint8(caption), max(2, round(len(gray)*.017)),
                          cv2.INPAINT_NS).astype(np.float32)/255
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        extra['caption_region_pixels'] = int(caption.sum())
        legacy = legacy.copy()
        legacy[caption] = cv2.medianBlur(legacy.astype(np.uint8), 2*round(len(gray)*.04)+1)[caption]
    found = _features(gray, selected)
    if found is None:
        return legacy, extra
    centers, boxes = found
    x, y = (centers[0]+centers[1])/2
    gap = centers[1, 0]-centers[0, 0]
    yy, xx = np.indices(gray.shape)
    u, v = (xx-x)/gap, (yy-y)/gap
    subject = _whole_mask(rgb, selected, u, v) if whole else selected

    # Estimate a local skin colour even under coloured or very dim lighting.
    bridge = (abs(u) < .18) & (v > .1) & (v < .52) & subject
    if bridge.sum() < .08*gap**2:
        return legacy, extra
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    sat = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1]
    tone, chroma = np.median(gray[bridge]), np.median(sat[bridge])
    distance = np.linalg.norm(lab-np.median(lab[bridge], axis=0), axis=2)
    face = (abs(u) < .86) & (v < 1.125) & (v > -1.2) & subject
    similar = (distance < 8.5) & (sat < chroma+.079)
    similar |= (distance < 11.) & (v > .18) & (v < .61) & (sat < chroma+.112)
    kernel = _disk(max(1, round(gap*.033)))
    skin = largest(cv2.morphologyEx(np.uint8(similar & face), cv2.MORPH_CLOSE, kernel))
    if (skin & bridge).sum() < .55*bridge.sum() or skin.sum() < .48*gap**2:
        return legacy, extra
    # Close breaks from cheek shadows below the fringe. Keep the fringe itself.
    hull = np.zeros_like(gray, np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(cv2.findNonZero(np.uint8(skin))), 1)
    skin |= (hull > 0) & (v > -.18)
    inside = cv2.distanceTransform(np.uint8(subject), cv2.DIST_L2, 5) > gap*.082
    light = (gray > max(tone*1.33, .66)) | ((gray > tone*1.07) & (v > .90))
    light |= (v > .89) & (gray > tone*.801) & (sat < chroma-.042)
    light &= cv2.dilate(np.uint8(skin), kernel) == 0
    light = (light | skin) & inside

    glints = np.zeros_like(subject)
    sparkle = gray-cv2.GaussianBlur(gray, (0, 0), gap*.055)
    for i, ((cx, cy), (a, b, w, h)) in enumerate(zip(centers, boxes)):
        near = (((xx-cx)/(.31*gap))**2+((yy-cy)/(.33*gap))**2 < 1) & subject
        if i < 2:
            near &= (xx >= a) & (xx < a+w) & (yy >= b)
            gleam = near & (sparkle > .105) & (abs(xx-cx) < w*.38) & (yy <= cy+.15*gap)
            gleam &= (gray > tone*1.13) & (sat < chroma*.87)
            spot = largest(gleam)
            if spot.sum() >= 2:
                glints |= cv2.dilate(np.uint8(spot), np.ones((3, 3), np.uint8)) > 0
            light |= (cv2.dilate(np.uint8(near), kernel) > 0) & inside
            feature = (gray < tone*.755) | ((distance > 14) & (gray < tone*.93) & (yy >= b+2) & (v < .255))
        else:
            feature = gray < tone*.78
        _, labels = cv2.connectedComponents(np.uint8(feature & near))
        overlap = np.bincount(labels[b:b+h, a:a+w].ravel())[1:]
        if not overlap.size:
            return legacy, extra
        blob = labels == 1+overlap.argmax()
        if i < 2:
            blob = fill_holes(cv2.morphologyEx(np.uint8(blob), cv2.MORPH_CLOSE, kernel))
        light[blob] = False
    light |= glints & inside

    # Only long, observed strand boundaries justify cuts in the hair mass.
    lines = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, _disk(max(1, round(.055*gap))))
    marks = (v < -.24) & (lines > .021) & inside & ~skin
    _, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(marks))
    long = np.flatnonzero((stats[:, 3] > gap*.23) & (stats[:, 2] < gap*.4))
    strands = np.isin(labels, sorted(long, key=lambda j: -stats[j, 3])[:2])
    light |= (cv2.dilate(np.uint8(strands), np.ones((3, 3), np.uint8)) > 0) & inside
    dark = cv2.medianBlur(np.uint8(subject & ~light), 3) > 0
    for polarity in (True, False):
        _, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(dark == polarity))
        small = stats[:, 4] < gap**2*.012
        small[0] = False
        dark[small[labels] & ~glints] = not polarity
    dark &= subject
    extra.update(method='colour close-up with source-supported negative space',
                 detail={'features_xywh': boxes.tolist(), 'eye_gap': float(gap),
                         'glints_xywh': cv2.connectedComponentsWithStats(np.uint8(glints & ~dark))[2][1:, :4].tolist(),
                         'input': 'whole' if whole else 'extracted', 'face_verified': False})
    return dark, extra


def paired_target(rgb, selected):
    # Preserve light, enclosed gesture shapes against dark clothing. Only
    # connected, broad accents justify extra sheets in a two-person shot.
    h,w=selected.shape
    light=np.zeros_like(selected)
    gray=cv2.cvtColor(rgb.astype(np.float32),cv2.COLOR_RGB2GRAY)
    caption=_caption(rgb,selected,gray)
    inside=cv2.distanceTransform(selected.astype(np.uint8),cv2.DIST_L2,5)>max(2.,h*.016)
    sat=cv2.cvtColor(rgb.astype(np.float32),cv2.COLOR_RGB2HSV)[:,:,1]
    for part in (slice(None,w//2),slice(w//2,None)):
        keep=inside[:,part].copy()
        tone=gray[:,part]
        if keep.sum()<50:continue
        mid=float(np.median(tone[keep]))
        # Preserve dark cloth around bent arms and hands. Hair highlights,
        # overlaid captions and open gaps are not separate white rectangles.
        keep[:int(h*.32)]=False
        bright=keep & (tone>max(.36,mid+.13)) & (sat[:,part]>.18) & ~caption[:,part]
        broad=cv2.morphologyEx(bright.astype(np.uint8),cv2.MORPH_OPEN,_disk(max(1,round(h*.008))))
        broad=cv2.morphologyEx(broad,cv2.MORPH_CLOSE,_disk(max(1,round(h*.015))))
        _,labels,stats,_=cv2.connectedComponentsWithStats(broad)
        candidates=[i for i,(_,y,bw,bh,area) in enumerate(stats) if i and area>h*h*.005
                    and y<h*.82 and max(bw,bh)>.135*h and min(bw,bh)>.037*h]
        if candidates:
            chosen=max(candidates,key=lambda i:stats[i,4])
            light[:,part]=fill_holes(labels==chosen) & keep
    dark=cv2.medianBlur((selected & ~light).astype(np.uint8),3)
    return np.repeat((1-dark)[:,:,None],3,axis=2).astype(np.float32)


def feature_weights(weights, detail):
    """Both ink and negative space matter at the measured eye and mouth scale."""
    if detail.get('input')=='pair':
        return
    pad = max(1, round(detail['eye_gap']*.075))
    for i, (x, y, w, h) in enumerate(detail['features_xywh']):
        bottom = y+max(h, round(detail['eye_gap']*.34) if i < 2 else h)
        weights[max(0, y-pad):bottom+pad, max(0, x-pad):x+w+pad] *= 5
    for x, y, w, h in detail['glints_xywh']:
        weights[y:y+h, x:x+w] *= 9


def _strip_seed(dark, weights, budget, minimum, aspect, keys):
    """Budgeted horizontal bands. Adjacent runs share bottom cover sheets.

    Each new band hides the excess of its predecessor. The last one runs off
    the bottom of the canvas instead of putting a cover centre below it.
    """
    h, w = dark.shape
    last = h-int(np.ceil(minimum*aspect/2))
    height = int(minimum*aspect)
    sums = np.pad(np.cumsum(weights*np.where(dark, 1, -1), axis=0), ((1, 0), (0, 0)))
    loss = np.full((h+1, budget+1), np.inf)
    loss[0, 0] = 0
    previous = np.zeros_like(loss, dtype=np.int32)
    choices = {}
    for top in range(last+1):
        if not np.isfinite(loss[top]).any():
            continue
        bottoms = list(range(top+1, min(top+height, last)+1))
        if top+height >= h:
            bottoms.append(h)
        for bottom in bottoms:
            delta = sums[bottom]-sums[top]
            active = cv2.GaussianBlur(delta[None, :], (0, 0), w*.002)[0] > 0
            edges = np.flatnonzero(np.diff(np.r_[0, active, 0]))
            ceiling = min(w, 2*(h-(bottom if bottom < h else top))/aspect)
            strokes, covers = [], []
            end = 0
            for left, right in edges.reshape(-1, 2):
                pos = left
                while pos < right:
                    width = max(minimum, min(ceiling, right-pos))
                    strokes.append((0, pos, top, width))
                    pos += width
                if pos > right:
                    strokes.append((1, right, top, minimum))
                if bottom < h:
                    end = max(end, left)
                    while end < right:
                        width = max(minimum, min(ceiling, edges[-1]-end))
                        covers.append((1, end, bottom, width))
                        end += width
            sheets = strokes+covers
            n = len(sheets)
            if n > budget or any(x+fw/2 > w for _, x, _, fw in sheets):
                continue
            choices[top, bottom] = sheets
            trial = loss[top, :budget-n+1]-delta[active].sum()
            better = trial < loss[bottom, n:]
            loss[bottom, n:][better] = trial[better]
            previous[bottom, n:][better] = top
    count = int(loss[h].argmin())
    if not np.isfinite(loss[h, count]):
        return []
    chain = []
    bottom = h
    while bottom:
        top = previous[bottom, count]
        sheets = choices[top, bottom]
        chain.append(sheets)
        count -= len(sheets)
        bottom = top
    # Snap the common edges to the actual preview grid to avoid one-pixel
    # cracks between successive bands. The size margin is already included.
    layers = []
    for sheets in reversed(chain):
        for index, x, y, width in sheets:
            # Align common ink and cover starts on the renderer's pixel
            # boundaries. Half-pixel ties otherwise leave a white seam.
            factor = 816 / w
            left, top = round(x*factor), round(y*factor)
            extent = max(int(np.ceil(minimum*factor)),round((x+width)*factor)-left)
            layers.append(dict(asset_key=keys[index], x=min(1., (left+extent/2)/816),
                               y=min(1., (top+extent*aspect/2)/(h*factor)), width=float(extent/816),
                               angle=0., purpose='counted_silhouette_band'))
    return layers


def _candidates(dark, weights, contour, current, owners, widths, aspect):
    """Rank edge-aligned sheets and insertion depths on the planning grid."""
    h, w = dark.shape
    ys, xs, angles = contour
    errors = weights*(current != dark)
    ranked = []
    for i, want in enumerate((True, False)):
        nearby = cv2.GaussianBlur(errors*(dark == want), (0, 0), max(1.5, w*.009))
        score = nearby[ys, xs]
        indices = []
        for _ in range(30):
            j = int(score.argmax())
            if score[j] < .01:
                break
            indices.append(j)
            score[(ys-ys[j])**2+(xs-xs[j])**2 < (w*.03)**2] = 0
        if not indices:
            continue
        x, y = xs[indices], ys[indices]
        a = angles[indices]+i*np.pi
        normal = np.column_stack((np.cos(a), np.sin(a)))
        tangent = normal[:, ::-1]*[-1, 1]
        anchor = np.column_stack((x, y))+.5+normal*np.where(dark[y, x] == want, -.5, .5)[:, None]
        delta = weights*(current != want)*np.where(dark == want, 1., -1.)
        fw = widths[i]*w
        fh = fw*aspect
        radius = int(np.ceil(np.hypot(fw, fh)/2))+1
        for shift in (-.5, -.3, 0., .3, .5):
            centers = anchor+tangent*(fw*shift)+normal*(fh/2)
            for (cx, cy), angle in zip(centers, np.degrees(a)-90):
                if not (0 <= cx < w and 0 <= cy < h):
                    continue
                x0, y0 = max(0, int(cx)-radius), max(0, int(cy)-radius)
                x1, y1 = min(w, int(cx)+radius+1), min(h, int(cy)+radius+1)
                poly = cv2.boxPoints(((cx-x0-.5, cy-y0-.5), (fw-1, fh-1), angle))
                mask = np.zeros((y1-y0, x1-x0), np.uint8)
                cv2.fillConvexPoly(mask, np.int32(np.rint(poly)), 1)
                gains = np.bincount(owners[y0:y1, x0:x1].ravel(),
                                    (delta[y0:y1, x0:x1]*mask).ravel()).cumsum()
                if gains.max() > 0:
                    ranked.append((gains.max(), i, float(cx/w), float(cy/h), float(-angle)))
    return sorted(ranked, reverse=True)[:16]


def _refit(renderer, layers, wanted, weights, black_key, aspect, progress=None):
    """Fit each sheet behind the layers above it, starting at the top."""
    h,w = wanted.shape
    # A newly exposed mark well outside a boundary is worse than a small
    # corner error, even if the latter has higher feature priority.
    edge = cv2.morphologyEx(np.uint8(wanted), cv2.MORPH_GRADIENT, np.ones((3,3),np.uint8))
    remote = cv2.distanceTransform(1-edge,cv2.DIST_L2,5)>6
    beneath = np.zeros_like(wanted)
    patches = []
    for p in layers:
        (x,y,r,b), rgba = renderer.raster(p)
        # Leave space for a tilted corner. Never score only a clipped proposal.
        margin = 26
        box = np.s_[max(0,y-margin):min(h,b+margin), max(0,x-margin):min(w,r+margin)]
        patches.append((box, beneath[box].copy()))
        beneath[y:b,x:r][rgba[:,:,3] > .5] = p['asset_key'] == black_key
    covered = np.zeros_like(wanted)
    # Underlay stays valid: later updates only affect layers ABOVE this one.
    changed = 0
    offsets = np.array([-8., -4., -2., 0., 2., 4., 8.], np.float32)
    for n,(p,(box,prior)) in enumerate(zip(reversed(layers),reversed(patches))):
        if progress and n%24==0:progress(len(layers),0.)
        ink = p['asset_key'] == black_key
        sy,sx = box
        (x,y,r,b), rgba = renderer.raster(p)
        current = np.zeros_like(prior)
        current[y-sy.start:b-sy.start,x-sx.start:r-sx.start] = rgba[:,:,3] > .5
        free = ~covered[box] & (prior != ink)
        misses = free & (current != (wanted[box] == ink))
        # Refine small cuts without moving the broad sheets defining the base.
        if misses.any() and p['width']*w <= 136:
            yy,xx = np.nonzero(free)
            score = np.where(wanted[box][yy,xx] == ink, 1., -1.).astype(np.float32)*weights[box][yy,xx]
            protected = remote[box][yy,xx] & ~misses[yy,xx]
            score[protected] *= 32
            cx,cy = p['x']*w, p['y']*h
            u,v = np.float32(xx+.5+sx.start-cx), np.float32(yy+.5+sy.start-cy)
            hw = p['width']*w/2
            hh = hw*aspect
            best = score[current[yy,xx]].sum()
            initial = best
            choice = None
            for tilt in (0,-4,4,-9,9,-16,16,-24,24):
                angle = p['angle']+tilt
                rad = np.radians(angle)
                c,s = np.cos(rad),np.sin(rad)
                a,d = (c*u-s*v)[:,None],(s*u+c*v)[:,None]
                xs = (a >= offsets-hw) & (a < offsets+hw)
                ys = (d >= offsets-hh) & (d < offsets+hh)
                # One product scores all pairs of offsets in local sheet axes.
                gains = (xs*score[:,None]).T @ ys.astype(np.float32)
                i,j=divmod(int(gains.argmax()),len(offsets))
                px = (cx+c*offsets[i]+s*offsets[j])/w
                py = (cy-s*offsets[i]+c*offsets[j])/h
                if gains[i,j] > best+1 and 0<=px<=1 and 0<=py<=1:
                    choice = dict(x=float(px),y=float(py),angle=float(angle))
                    best = gains[i,j]
            if choice:
                (x,y,r,b), rgba = renderer.raster({**p,**choice})
                if x>=sx.start and r<=sx.stop and y>=sy.start and b<=sy.stop:
                    refined = np.zeros_like(prior)
                    refined[y-sy.start:b-sy.start,x-sx.start:r-sx.start] = rgba[:,:,3] > .5
                    harmed = protected & (refined[yy,xx] != current[yy,xx])
                    if not harmed.any() and score[refined[yy,xx]].sum() > initial+1:
                        p.update(choice)
                        current = refined
                        changed += 1
        covered[box] |= current
    return changed


def plan_detail(planner, budget, progress):
    """Return a native sheet plan or defer to the ordinary planner.

    At reference resolution the two measured backgrounds have hard edges.
    Require the full premultiplied light/dark range to stay on one side of
    .5 over ANY underlying RGB. Then the last covering sheet determines
    polarity exactly, including paper texture. RGB still uses Renderer.
    """
    from .render import Renderer

    keys = planner.keys
    black, paper = (planner.assets[k] for k in keys)
    if black.capacity is not None or paper.capacity is not None:
        return None
    if black.rgba.shape != paper.rgba.shape:
        return None
    for i, asset in enumerate((black, paper)):
        alpha = asset.rgba[:, :, 3]
        value = asset.rgba[:, :, :3].mean(2)*alpha
        if (i == 0 and (value+1-alpha).max() >= .5) or (i == 1 and value.min() <= .5):
            return None
    aspect = black.rgba.shape[0]/black.rgba.shape[1]
    widths = [planner.sizes.minimum(k)+.0001 for k in keys]
    if max(widths) > 1 or min(widths)*planner.w*aspect < 2:
        return None
    dark = planner.target[:, :, 0] < .5
    h, w = dark.shape
    # Keep more layers for angled corrections on pairs: the space between
    # two figures and their forearms is poorly described by flat bands.
    fraction = .52 if planner.detail.get('input') == 'pair' else .66
    layers = _strip_seed(dark, planner.weights, max(1, int(fraction*budget)), max(widths)*w, aspect, keys)
    if not layers:
        return None
    renderer = Renderer(planner.assets, 816, round(816*h/w))
    size = (renderer.width, renderer.height)
    nearest = cv2.INTER_NEAREST_EXACT
    wanted = cv2.resize(np.uint8(dark), size, interpolation=nearest) > 0
    full = cv2.resize(planner.weights, size, interpolation=nearest)
    owners = np.zeros_like(wanted, np.int16)
    actual = np.zeros_like(wanted)
    seed = []
    for pose in layers:
        (x, y, r, b), rgba = renderer.raster(pose)
        visible = rgba[:, :, 3] > .5
        ink = pose['asset_key'] == keys[0]
        if np.any(visible & (actual[y:b, x:r] != ink)):
            seed.append(pose)
            owners[y:b, x:r][visible] = len(seed)
            actual[y:b, x:r][visible] = ink
    layers = seed
    planner.trace.append({'phase': 'native_bands', 'layers': len(layers)})
    signed = (cv2.distanceTransform(np.uint8(dark), cv2.DIST_L2, 5)
              - cv2.distanceTransform(np.uint8(~dark), cv2.DIST_L2, 5))
    signed = cv2.GaussianBlur(signed, (0, 0), w*.0047)
    dx, dy = (cv2.Sobel(signed, cv2.CV_32F, i, 1-i) for i in (1, 0))
    ys, xs = np.nonzero(cv2.morphologyEx(np.uint8(dark), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)))
    contour = ys, xs, np.arctan2(dy[ys, xs], dx[ys, xs])
    for step in range(budget-len(layers)):
        if progress and step % 5 == 0:
            progress(len(layers), float(np.mean(actual != wanted)))
        current = cv2.resize(np.uint8(actual), (w, h), interpolation=nearest) > 0
        z = cv2.resize(owners, (w, h), interpolation=nearest)
        proposals = _candidates(dark, planner.weights, contour, current, z, widths, aspect)
        best, best_gain = None, 0.
        for _, i, cx, cy, angle in proposals:
            pose = dict(asset_key=keys[i], x=cx, y=cy, width=widths[i], angle=angle,
                        purpose='counted_silhouette_edge')
            (x, y, r, b), rgba = renderer.raster(pose)
            box = np.s_[y:b, x:r]
            visible = rgba[:, :, 3] > .5
            change = visible & (actual[box] != (i == 0))
            delta = full[box]*change*np.where(wanted[box] == (i == 0), 1., -1.)
            # A sheet inserted at depth k only affects pixels owned by k or
            # lower. A single cumulative sum scores every insertion depth.
            gains = np.bincount(owners[box].ravel(), delta.ravel()).cumsum()
            depth = int(gains.argmax())
            if gains[depth] > best_gain:
                best_gain = gains[depth]
                best = pose, depth, box, visible, i == 0
        if best is None:
            break
        pose, depth, box, visible, ink = best
        visible &= owners[box] <= depth
        owners[owners > depth] += 1
        owners[box][visible] = depth+1
        actual[box][visible] = ink
        layers.insert(depth, pose)
    for _ in range(2 if w>=384 else 1):
        changed = _refit(renderer, layers, wanted, full, keys[0], aspect, progress)
        planner.trace.append({'phase':'refit_visible_edges','changed':changed})
        if not changed:
            break
    for i, pose in enumerate(layers):
        pose['uid'] = f'S{i+1:04d}'
    visibility = renderer.visibility(layers)
    layers = [p for p, v in zip(layers, visibility) if v['visible_fraction'] > 1e-8]
    rendered = renderer.render(layers)
    planner.trace.append({'phase': 'native_edges', 'layers': len(layers),
                          'reference_shape_error': float(np.mean((rendered.mean(2) < .5) != wanted))})
    return layers
