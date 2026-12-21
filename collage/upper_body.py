"""R00/R09/R10/R35/R42. Fit a bust below an existing native portrait.

Coordinates for measuring clothing are in hundredths of the interocular
distance, relative to the chin in camera space. A pose, a cut, and a repeated
character have different responsibilities. Only the clothing reference can
be borrowed across a cut. The actual jaw and the visible gesture are local.
"""
from dataclasses import dataclass, replace
import hashlib

import cv2
import numpy as np

from .dialogue_identity import (bare, head_at, linked_shots, performance_cuts,
                                validate_layers)
from .limits import SizeLimits
from .portrait_ribbons import Paper, SIZE, background, normal, pose, sheet_quad, unit

ORIGIN = np.array([240., 54.])


@dataclass(frozen=True)
class HeldItem:
    center: tuple
    axis: tuple
    length: float
    width: float
    tip: float | None
    dark: bool
    warm: bool
    contact: tuple = (-.29, .105)
    wrist: tuple = (-.5, .5)


@dataclass(frozen=True)
class Garment:
    light: bool
    collar: str
    accent: str
    overlap: float
    pitch: tuple
    breadth: tuple
    hands: tuple = ()
    drift: float = 0.
    item: HeldItem | None = None
    free_hand: tuple | None = None
    light_front: bool = False
    neckband: int | None = None
    buttons: bool = False


def _fabric_view(image, geometry):
    _, points, _, gap, _ = geometry
    a = np.eye(2)*(100./gap)
    matrix = np.column_stack((a, ORIGIN-a@points[2, :2]))
    crop = cv2.warpAffine(image, matrix, (480, 285), borderMode=cv2.BORDER_REPLICATE)
    valid = cv2.warpAffine(np.ones(image.shape[:2], np.uint8), matrix, (480, 285),
                           flags=cv2.INTER_NEAREST)
    return cv2.GaussianBlur(crop, (5, 5), 1.), valid > 0


def _shoulder(lab, valid, side):
    """Vote for a long downward edge on either side of the neck.

    Keep the slope in camera space. A tilted head does not rotate a blazer
    by the same angle. A short or weak edge only gets a neutral shoulder.
    """
    u = np.arange(59, 178, 2)
    x = 240 + side*u
    best = (0., .29, 1.65)
    for slope in (.12, .20, .28, .36, .44, .52):
        y = np.rint(54 + np.arange(-14, 35, 3)[:, None] + slope*(u-59)).astype(int)
        diff = np.linalg.norm(lab[y+5, x]-lab[y-5, x], axis=2)
        good = valid[y+5, x] & valid[y-5, x]
        score = (np.clip((diff-7.)/34., 0., 1.)*good).mean(1)
        index = score.argmax()
        response = float(score[index] - .23*abs(slope-.28))
        if response > best[0]:
            edge = (diff[index] > 15) & good[index]
            reach = u[edge][-1]*.01 if edge.any() else 1.55
            best = response, slope, reach
    score, pitch, reach = best
    weight = float(np.clip((score-.12)/.33, 0., 1.))
    return .28+weight*(pitch-.28), 1.66+weight*(np.clip(reach, 1.34, 1.8)-1.6)


def _knot(bgr, visible, x, y):
    b, g, r = np.moveaxis(bgr.astype(float), 2, 0)
    garment = visible & (abs(x) < 100) & (y > 15) & (y < 190)
    # The neck strip may be crossed by pale diagonal stripes. Join gaps
    # only within a narrow band, not across an opposing lapel.
    masks = [('green', (g > r+7) & (g >= b-22) & (g > 38) & (r < 137)),
             ('red', (r > 95) & (r-g > 62) & (r-b > 65) & (g < 95)),
             ('navy', (b-r > 21) & (b-g > 8) & (r < 85))]
    for colour, binary in masks:
        m = cv2.morphologyEx(np.uint8(binary & garment), cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 12)))
        _, ids, stats, _ = cv2.connectedComponentsWithStats(m)
        for i in np.argsort(-stats[1:, 4])+1:
            left, top, w, h, area = stats[i]
            if area < 530 or h < 29 or w < 11 or top-54 > 119:
                continue
            region = (ids == i) & garment
            ys, xs = y[region], x[region]
            if not len(xs):
                continue
            center = np.median(xs[ys <= ys.min()+18])
            if abs(center) > 86:
                continue
            if colour == 'navy':
                if w > 80 and area > 1400 and xs.min() < -14 and xs.max() > 14:
                    return 'placket', colour, float(np.clip(np.median(xs[ys >= np.percentile(ys, 65)])*.01, -.32, .32))
                continue
            if colour == 'red' and area > 1800 and w > 50:
                return 'inset', colour, float(np.clip(np.median(xs)*.01, -.36, .36))
            # A fence or another uniform can fill just one side of a
            # turned head. Require two visible wings across the neck.
            if (w > 73 and h > 55 and abs(center) < 35
                    and np.count_nonzero(xs < -8) > .06*area
                    and np.count_nonzero(xs > 8) > .06*area):
                return 'bow', colour, center*.01
            if w < 63 and h >= 1.05*w and top-54 > 24 and np.mean(g[region]) < 122:
                return 'tie', colour, float(np.clip(center*.01, -.44, .44))
    return 'plain', '', 0.


def _paired_hands(lab, valid, x, y, skin):
    """Only accept paired skin islands below a contrasting neck opening."""
    if np.linalg.norm(skin[1:]-128) < 19.:
        return ()
    similar = np.linalg.norm((lab-skin)*[.65, 1.2, 1.2], axis=2) < 16.
    hands = []
    for s in (-1, 1):
        area = similar & valid & (x*s > 7) & (x*s < 146) & (y > 22) & (y < 138)
        inside = cv2.morphologyEx(np.uint8(area), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(inside)
        if len(stats) < 2:
            return ()
        i = 1 + stats[1:, 4].argmax()
        _, _, w, h, count = stats[i]
        if count < 1950 or h < 32 or w < 45:
            return ()
        u = x[labels == i]*s
        v = y[labels == i]
        # Use the inward fingers only. A bare shoulder can be the same
        # colour as the hand and connected to its outer silhouette.
        inner = np.percentile(u, 4)
        upper = np.percentile(v[(u > inner+5) & (u < inner+48)], 8)
        if not 9 < inner < 63 or not 24 < upper < 100:
            return ()
        hands.append((float((inner+35)*.01), float(upper*.01)))
    return tuple(hands)


def _necktie(lab, valid, x, y, skin, offset):
    """Estimate the tie slant and a possible foreground grip.

    A hand has to be skin-coloured, wider than the tie and meet its
    descending end. A pale shirt or a cropped lower edge is not a grip.
    """
    l, a, b = np.moveaxis(lab, 2, 0)
    green = valid & (a < 124) & (b > 129) & (l < 161) & (abs(x-offset*100) < 54)
    band = green & (y > 47) & (y < 158)
    if band.sum() < 450:
        return 0., ()
    yy, xx = y[band], x[band]
    low, high = np.percentile(yy, [22, 78])
    near = np.median(xx[yy <= low])
    far = np.median(xx[yy >= high])
    drift = np.clip((far-near) / max(high-low+14., 23.), -.4, .4)
    similar = np.linalg.norm((lab-skin)*[.37, 1., 1.4], axis=2) < 8.
    mask = valid & similar & (b >= 137.) & (abs(x) < 138) & (y > 86)
    blob = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5,5), np.uint8))
    _, _, stats, centroids = cv2.connectedComponentsWithStats(blob)
    for i in np.argsort(-stats[1:,4])+1:
        left, top, w, h, area = stats[i]
        if not (1170 < area < 7150 and 33 < w < 109 and 32 < h < 112):
            continue
        u, v = centroids[i]-ORIGIN
        if abs(u-far) < 50 and abs(top-ORIGIN[1]-high) < 42:
            return float(drift), ((float(.01*u), float(.01*v)),)
    return float(drift), ()


def _free_hand(lab, valid, x, y, skin):
    """Look for one isolated warm hand coming up across a sleeve."""
    a, b = lab[:,:,1], lab[:,:,2]
    mask = np.linalg.norm((lab-skin)*[.14,.89,1.1], axis=2) < 10.
    mask &= valid & (b>=max(135.,skin[2]-7.)) & (a>122) & (a<140) & (y>20) & (y<206)
    hands = []
    for side in (-1,1):
        m = cv2.morphologyEx(np.uint8(mask & (x*side>73)), cv2.MORPH_CLOSE,
                             np.ones((6,6),np.uint8))
        _, ids, stats, _ = cv2.connectedComponentsWithStats(m)
        for i in np.flatnonzero(stats[1:,4] > 1700)+1:
            _, top, w, h, area = stats[i]
            height = top-ORIGIN[1]
            if not (47 < w < 124 and 42 < h < 118 and 39 < height < 120):
                continue
            if not .25 < area/(w*h) < .91:
                continue
            # At the lower edge a rail or background border can intersect
            # the wrist. Use the protruding fingertips to locate the hand.
            tip = (ids==i) & (y < height+.46*h)
            u = np.median(x[tip])
            if 87. < abs(u) < 182.:
                hands.append((float(.01*u), float(.01*height)))
    return hands[0] if len(hands)==1 else None


def _raised_item(image, geometry, skin):
    """Find a flat, elongated object next to a wrist, raised towards the head.

    Use the actual support on both sides of the object. A door, shelf,
    subtitle or poster beside the character is insufficient evidence.
    """
    _, pts, _, gap, _ = geometry
    a = np.eye(2)*(100./gap)
    center = np.array([330.,224.])
    mat = np.column_stack([a, center-a@pts[2,:2]])
    patch = cv2.warpAffine(image, mat, (660,480))
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)
    yy, xx = np.indices(patch.shape[:2])-center[::-1,None,None]
    def blur(a):
        return cv2.blur(a, (9,9))
    var = np.maximum(0.,blur(lab**2)-blur(lab)**2).sum(2)
    lum = lab[:,:,0]
    flat = (var<4.) & (lum>21) & (lum<202) & (abs(xx)>80) & (yy<100)
    comp = cv2.morphologyEx(flat.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3,3),np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(comp)
    for i in np.argsort(-stats[1:,4])+1:
        area = stats[i,4]
        if not 3200 < area < 28800:
            continue
        points = np.column_stack([xx[labels==i], yy[labels==i]])
        rect = cv2.minAreaRect(np.float32(points))
        (x,y), (w,h), _ = rect
        length, width = max(w,h), min(w,h)
        if (not 115<abs(x)<263 or not -128<y<39 or not 111<length<254 or not 41<width<120
                or length<1.56*width or area<.72*length*width):
            continue
        corners = cv2.boxPoints(rect)
        edges = np.diff(corners, axis=0)
        t = unit(edges[np.argmax(np.linalg.norm(edges, axis=1))]).astype(float)
        if t[1]>0:
            t = -t
        if t[1]>-.28 or x*t[0]>=0.:
            continue
        n = -np.sign(x)*normal(t)
        along = (xx-x)*t[0]+(yy-y)*t[1]
        across = (xx-x)*n[0]+(yy-y)*n[1]
        warm = (np.linalg.norm((lab-skin)*[.11,.86,.9], axis=2)<18.) & (lab[:,:,2]>132)
        wrist = (along<-.28*length) & (along>-.75*length) & (across>.25*width) & (across<1.05*width)
        fingers = (abs(along)<.38*length) & (across<-.50*width) & (across>-.92*width)
        if (wrist & warm).sum() < 480 or (fingers & warm).sum() < 290:
            continue
        # A contrasting protrusion at the upper end may be represented
        # by the real green board. Otherwise keep the outline simple.
        b, g, r = np.moveaxis(patch.astype(float),2,0)
        end = (along>.25*length) & (along<.72*length) & (across<-.49*width) & (across>-1.18*width)
        cap = end & (g>r+20.) & (b>r+10.) & (g>42)
        tip = float(np.median(along[cap])/length) if cap.sum()>220 else None
        # The cap can be green even when most of the object is dark.
        # Estimate the main fill separately, excluding hands and edges.
        inside = labels == i
        dark = bool(np.median(lum[inside]) < 103.)
        warm_edge = bool(np.median((r-b)[inside]) > 12.)
        # Preserve the separation between the fingers on the far rim and
        # the wrist at the heel. Work in the object's own axes so a change
        # of hand mirrors the entire grasp, including the overlap.
        fingers &= warm
        wrist &= warm
        lo, hi = np.percentile(along[fingers]/length, [10, 90])
        span = np.clip(hi-lo, .305, .477)
        mid = np.clip((hi+lo)*.5-.037, -.12, .145-.5*span)
        contact = float(mid-.5*span), float(mid+.5*span)
        heel = float(np.median(along[wrist])/length), float(np.median(across[wrist])/width)
        return HeldItem((x*.01, y*.01), tuple(t), length*.01, width*.01, tip, dark, warm_edge,
                        contact, heel)


def _light_front(luma, valid, x, y):
    """A bib must continue below the bow and contrast with both sleeves."""
    chest = valid & (y > 131) & (y < 192)
    core = luma[chest & (abs(x) < 55)]
    if core.size < 2800:
        return False
    front = np.median(core)
    if front < 116:
        return False
    for s in (-1, 1):
        sleeve = luma[chest & (s*x > 109) & (s*x < 160)]
        if sleeve.size < 1300 or front-np.median(sleeve) < 36:
            return False
    return True


def _button_row(luma, valid, x, y):
    """Look for three small, similarly spaced dark buttons below the knot."""
    chest = valid & (abs(x) < 42) & (y > 80) & (y < 226)
    dots = chest & (luma < cv2.blur(luma, (28,28))-36.)
    _, _, stats, centers = cv2.connectedComponentsWithStats(dots.astype(np.uint8))
    line = []
    for (_, _, w, h, area), (u, v) in zip(stats[1:], centers[1:]):
        if 30 <= area <= 182 and 5 <= min(w,h) <= max(w,h) <= 16 and .68 < w/h < 1.47:
            if abs(u-ORIGIN[0]) < 19:
                line.append((u, v))
    line.sort(key=lambda p: p[1])
    for i, (u, v) in enumerate(line):
        below = [(a, b-v) for a,b in line[i+1:] if abs(a-u)<11]
        for a, step in below:
            if 22 < step < 53 and any(abs(d-2*step)<.28*step and abs(b-a)<11 for b,d in below):
                return True
    return False


def _neckband(lab, valid):
    """Return a native paper for a dark horizontal strip between lighter patches."""
    x, y = (int(v) for v in ORIGIN)
    box = np.s_[y-17:y+52, x-15:x+15]
    if not valid[box].all():
        return
    profile = np.median(lab[box], axis=1)
    dim = min(np.median(profile[:10,0]), np.median(profile[-10:,0]))
    band = profile[19:53]
    dark = band[band[:,0] < .68*dim]
    if len(dark) >= 5:
        l, a, b = np.median(dark, axis=0)
        return 5 if l > 74 and a > 131 and b < 134 else 1


def measure_garment(image, geometry, *, close=False):
    """Infer a small number of observable costume cues or abstain."""
    view, valid = _fabric_view(image, geometry)
    y, x = np.indices(valid.shape)-ORIGIN[::-1, None, None]
    observed = valid & (abs(x) < 90) & (y > 14) & (y < 80)
    if observed.sum() < 3600:
        return None
    lab = cv2.cvtColor(view, cv2.COLOR_BGR2LAB).astype(float)
    luma = lab[:, :, 0]
    skin = np.median(lab[30:47, 222:258], axis=(0, 1))
    # A nearly uniform patch at the lower rim may be the background of
    # a cutout. Do not infer a shirt or a hand from a blank area.
    if np.ptp(np.percentile(lab[observed], [4, 96], axis=0), axis=0).max() < 12:
        return
    cloth = luma[observed]
    light = np.median(cloth) > 140
    shoulder = [_shoulder(lab, valid, s) for s in (-1, 1)]
    accent, colour, offset = _knot(view, valid, x, y)
    hands = _paired_hands(lab, valid, x, y, skin)
    neck = luma[valid & (abs(x) < 25) & (y > 3) & (y < 27)]
    if hands and len(neck) and np.median(neck) < .51*skin[0]:
        accent, colour, offset = 'band', '', 0.
    else:
        hands = ()
    if not colour and light and accent == 'plain':
        # A pale sailor bib over darker cloth, with a contrasting split
        # below the bib, can support a small bow even without saturated ink.
        bib = luma[valid & (abs(x) < 57) & (y > 52) & (y < 83)]
        below = luma[valid & (abs(x) < 66) & (y > 119) & (y < 164)]
        if len(bib) > 1400 and len(below) > 1200 and np.median(bib)-np.median(below) > 28:
            accent, colour = 'bow', 'warm'
    drift = 0.
    if accent == 'tie':
        drift, hands = _necktie(lab, valid, x, y, skin, offset)
    item = _raised_item(image, geometry, skin) if not close and not hands else None
    hand = _free_hand(lab, valid, x, y, skin) if not (close or hands or item) else None
    bib = not close and accent == 'bow' and _light_front(luma, valid, x, y)
    return Garment(bool(light), colour, accent, float(offset), tuple(s[0] for s in shoulder),
                   tuple(s[1] for s in shoulder), hands, drift, item, hand,
                   light_front=bib, neckband=None if close else _neckband(lab, valid),
                   buttons=bib and _button_row(luma, valid, x, y))


def _stamp(index):
    return f'intl:MasterStamp:{index}:zh-Hans'


def _unlimited(paper, key):
    a = paper.limits.assets.get(key)
    return a is not None and a.capacity is None


def _letter(paper, number, center, direction, length, role):
    key = _stamp(number)
    if not _unlimited(paper, key) or (center < 0).any() or (center > SIZE).any():
        return
    return pose(key, center, direction, max(paper.limits.minimum(key)*816+.1, length), role)


def _anchors(jaw, head, gap, garment, close, shoulder_axis=None):
    """Connect to the rendered chin, not a landmark hidden behind a cut."""
    y, x = np.nonzero(jaw)
    if not len(y):
        return
    bottom = y.max()+.5
    cx = head.at(*head.jaw[2])[0]
    # The nose is the most reliable lateral clue in a turned pose. Keep
    # the neck inside both jaw branches, even for an asymmetric cheek.
    if shoulder_axis is None:
        shoulder_axis = cx + np.clip((head.center[0]-cx)*.5, -.17*gap, .17*gap)
    dx = np.clip(garment.overlap, -.34, .34) * gap
    center = shoulder_axis + dx*(.22 if close else .66)
    extent = (.50 if close else .44)*gap
    if not close:
        # A tilted jaw can end before one of the two neck edges. Move the
        # whole neck inside its span instead of tilting a cutter into it.
        left, right = x.min()+extent+6., x.max()-extent-6.
        if left > right:
            return
        center = np.clip(center, left, right)
    anchors = []
    for side in (-1, 1):
        neck_x = np.clip(center + extent*side, x.min()+7., x.max()-7.)
        outward = side*(x+.5-neck_x)
        hits = y[(outward > -1.5) & (outward < (.52*gap if not close else 2.))]
        if not len(hits):
            return
        a = np.array([neck_x, hits.max()+1.])
        rise = -.10 if close else .19
        base = np.array([center + side*extent, max(a[1]+12., bottom+rise*gap)])
        if close:
            base[1] = max(a[1]+8., min(base[1], 394.))
        if base[1] > 411.:
            return
        anchors.append((a, base))
    goal = center + .34*dx
    depths = {'band': .52, 'inset': .59, 'tie': .49, 'bow': .67}
    depth = (.25 if close else depths.get(garment.accent, .64))*gap
    join = np.array([goal, min(bottom+depth, 432. if close else 404.)])
    if join[1] < bottom+5 or join[1] < max(b[1] for a,b in anchors)+6:
        return
    return np.array([cx, bottom]), anchors, join


def _seam(paper, start, d, n, length, inks, role, *, shift=None):
    """Expose genuine strips using several parallel, overlapping sheets."""
    result = []
    for ink, offset in inks:
        if not _unlimited(paper, background(ink)):
            return
        point = start+(n if shift is None else shift)*offset
        p = paper.corner(ink, point, d, n, length, role, flip=ink in (5, 16))
        if p is None:
            return
        result.append(p)
    return result


def _collar(paper, a, join, side, width, light, colour, close, *, sailor=False):
    d = unit(join-a)
    n = -side*normal(d)
    length = np.linalg.norm(join-a)
    span = max(paper.minimum(1), length)
    start = join-span*d if close else a
    room = (458.8-start[1]-.5*span*(d[1]+.5625*n[1]))/n[1]
    if light and not close and length < span:
        # A three-quarter turn can leave less than one long edge between
        # the neck and the tie. Turn the *entire* sheet through 90 degrees.
        span = max(paper.minimum(1)*.5625, length)
        end = a+.5*span*(d+n/.5625)
        room = (458.8-end[1])/n[1]
        edge = min(width, room-3.2)
        if edge < 5.:
            return
        return _seam(paper, a, n, d, span/.5625, [(1,0.), (3,2.4), (1,edge), (3,edge+2.4)],
                     'lapel', shift=n)
    depth = min(width, room-(3.5 if light else 0.))
    if depth < 5.:
        return
    trim = 16 if colour == 'navy' and _unlimited(paper, background(16)) else 3
    if light:
        inks = [(1, 0.), (3, 2.8), (1, depth), (3, depth+2.8)]
    elif sailor:
        # The dark shoulder is already the outer edge of a sailor bib.
        inks = [(1, 0.), (3, 2.8)]
    elif close and trim == 16:
        inks = [(16, 0.), (1, min(depth, .108*span))]
    else:
        inks = [(1, 0.), (trim, 2.8), (1, depth)]
    return _seam(paper, start, d, n, span, inks, 'lapel')


def _hand(paper, top, gap, side):
    """Overlap four knuckles and use a single open palm to shorten all finger lines."""
    down = unit(np.array([side*.23, 1.]))
    across = -side*normal(down)
    start = top-.365*gap*across
    panels = []
    for i, y in enumerate((.162, .068, 0., .032)):
        p = start+gap*(.17*i*across+y*down)
        for k, inset in ((1, 0.), (3, 2.65)):
            if i==0 and k==1:
                # The dark top is already the inside edge of the hand.
                continue
            # Two slightly diverging papers give the gap between knuckles
            # a point at the palm, at no additional material cost.
            tilt = (.134-.085*i) - .065*(k==3)
            t = unit(down+across*tilt)
            q = paper.corner(k, p+(across+down)*inset, t, -side*normal(t),
                             gap*.785, 'knuckle')
            if not q:
                return []
            panels.append(q)
    palm = paper.corner(3, start+down*gap*.348+across*5., down, across,
                        1.34*gap, 'palm')
    outer = unit(down+.06*across)
    edge = paper.corner(1, top+gap*(.328*across+.014*down), outer,
                        -side*normal(outer), .82*gap, 'hand_edge')
    wrist = unit(down-.465*across)
    turn = paper.corner(1, top+gap*(.34*across+.49*down), wrist,
                        -side*normal(wrist), .77*gap, 'wrist')
    if palm and edge and turn:
        return panels+[palm, edge, turn]
    return []


def _grip(paper, join, gap, garment, *, detail=False):
    """Curl the fingers around the measured tie, then close both sides of the wrist."""
    (x, y), = garment.hands
    side = 1 if x > 0 else -1
    down = unit(np.array([side, .54]))
    across = side*normal(down)
    # Keep all four corners of the grip together when the frame crops the arm.
    reach = min(np.clip(y*.24, .26, .41)*gap, 459.-.71*gap-join[1])
    if reach < .06*gap:
        return []
    start = join+np.array([reach*garment.drift-.025*side*gap, reach])
    panels = []
    for f in np.linspace(0., 1., 4 if detail else 3):
        shift = .15*(1.-f)**2+.04*f*(f-1.)
        p = start+gap*(across*(f-.5)*.381+shift*down)
        for k, inset in ((1, 0.), (3, 2.3)):
            axis = unit(down+across*(.156*f-.058*(k == 3 and f > 0)))
            panels.append(paper.corner(k, p+inset*(down+across), axis, side*normal(axis),
                                       gap*.70, 'grip'))
    palm = start+gap*(down*.224-across*.122)
    panels.append(paper.corner(3, palm, down, across, gap*.765, 'palm'))
    # Run the pale sheet past the little finger. Otherwise its long straight
    # side continues down the jacket beyond the heel of the hand.
    lower = p+gap*(.127*across-.002*down)
    axis = unit(down+.09*across)
    out = side*normal(axis)
    panels.append(paper.corner(1, lower, axis, out, .74*gap, 'wrist'))
    panels.append(paper.corner(3, lower+2.4*out-.18*gap*axis, axis, out, .92*gap, 'wrist'))
    rim = start+gap*(.621*down-.19*across)
    cuff = unit(across-.18*down)
    ink = [(1, 0.), (3, 2.7)]
    if detail:
        ink += [(1, .10*gap), (3, .10*gap+2.35)]
    sleeve = _seam(paper, rim, cuff, -side*normal(cuff), .72*gap, ink, 'cuff')
    fold = unit(down+.582*across)
    end = start+gap*(.402*down-.173*across)
    bevel = _seam(paper, end, fold, -side*normal(fold), 1.02*gap, [(1, 0.), (3, 2.3)], 'wrist')
    if all(panels) and sleeve and bevel:
        return panels+sleeve+bevel
    return []


def _choker(paper, geometry, gap, ink):
    chin, anchors, _ = geometry
    left, right = [a+.77*(b-a) for a,b in anchors]
    left[1] = right[1] = chin[1]+gap*.045
    span = right[0]-left[0]
    if not _unlimited(paper, background(ink)):
        ink = 1
    return _seam(paper, left, np.array([1.,0.]), np.array([0.,1.]), span,
                 [(ink, 0.), (3, gap*(.095 if ink == 5 else .11))], 'choker') or []


def _tie(paper, join, gap, drift):
    axis = unit(np.array([drift, 1.]))
    n = -normal(axis)
    start = join-.118*gap*n-.121*gap*axis
    if _unlimited(paper, background(2)):
        width = max((462.-start[1])/axis[1]+6., paper.minimum(2))
        tail = paper.corner(2, start, axis, n, width, 'necktie')
        edge = paper.corner(3, start+.25*gap*n-1.4*axis, unit(axis+.055*n),
                            unit(n-.055*axis), width+4., 'necktie')
        if tail and edge:
            return [tail, edge]
    letter = _letter(paper, 62, join+.33*gap*axis, axis, .67*gap, 'necktie')
    return [letter] if letter else []


def _crease(paper, base, gap, s, pitch):
    """The seams taper into a pale blazer instead of tracing its whole surface."""
    x = .50*gap
    start = base+[s*x, x*pitch+.16*gap]
    axis = unit(np.array([-s*.62, 1.]))
    n = -s*normal(axis)
    span = min(1.06*gap, 2*(458.-start[1]-3.)/(axis[1]+.5625*n[1]))
    if span < paper.minimum(1):
        return []
    line = _seam(paper, start, axis, n, span, [(1,0.), (3,2.3)], 'blazer')
    return line or []


def _buttons(paper, join, gap, collar_top):
    """Expose three dots of 61 (有两下子……！) on the shirt front.

    For this exact zh-Hans sticker the first three dots lie between
    .125 and .27 of its width from the centre. Two counted real sheets
    must hide all ink outside this interval before adding the sticker.
    """
    x, y = join[0], 457.
    width = min(1.94*gap, (y-join[1]-.20*gap)/.27)
    low = paper.minimum(3)+2.
    high = max(low, (.23*width+3.)/.5625)
    end = y-.27*width
    if (end-.5625*high < collar_top or y-.125*width+.28125*low > 459.
            or high > 1.2*gap or width < paper.limits.minimum(_stamp(61))*816+1.):
        return []
    side, down = np.array([1., 0.]), np.array([0., 1.])
    dots = _letter(paper, 61, np.array([x, y]), -down, width, 'buttons')
    cut = paper.corner(3, np.array([x-low*.5, y-.125*width]), side, down, low, 'button_edge')
    cap = paper.corner(3, np.array([x-high*.5, end]), side, -down, high, 'button_edge')
    return [dots, cut, cap] if dots and cut and cap else []


def _round_shoulder(paper, start, tangent, arm, length, side, inks, detail, outward=False):
    """Make the shoulder and the sleeve meet on a common, bevelled arc."""
    corner = start+length*tangent
    steps = ((unit(2*tangent+arm), unit(tangent+2*arm)), (unit(tangent+arm),))
    for directions in steps if detail else steps[1:]:
        span = max(paper.minimum(1), paper.minimum(3))*.5625 + .65
        trim = span * np.linalg.norm(sum(directions)) / np.linalg.norm(tangent+arm)
        stop = corner+arm*trim
        if length-trim < paper.minimum(1) or stop[1] > 410.:
            continue
        point = corner-tangent*trim
        pieces = []
        for v in directions:
            interior = side*normal(v)
            origin = point-1.12*v
            if outward:
                origin += inks[1][1]*interior
                interior = -interior
            cap = _seam(paper, origin, interior, v, (span+2.25)/.5625,
                        inks, 'outer_cap' if outward else 'sleeve_cap', shift=interior)
            if not cap:
                break
            pieces.extend(cap)
            point += v*span
        else:
            return pieces, length-trim+.64, stop
    return [], length, corner


def _coat(paper, geometry, gap, garment, close, *, compact=False, detail=True):
    chin, anchors, join = geometry
    light = garment.light and garment.accent not in ('bow', 'band', 'inset')
    neck, torso, lapels = [], [], []
    for i,(s,(root, a)) in enumerate(zip((-1,1),anchors)):
        d = unit(a-root)
        n = -s*normal(d)
        edge = _seam(paper, root, d, n, np.linalg.norm(a-root)+2.,
                     [(1, 0.), (3, 2.6)], 'neck')
        if not edge:
            return
        neck.extend(edge)
        if not close and garment.accent == 'band':
            a = a+[0., gap*.117]
        t = unit(np.array([s, garment.pitch[i]]))
        n = s*normal(t)
        length = (garment.breadth[i]-.44)*gap/abs(t[0])
        room = 458.8-a[1]
        if close:
            length = min(length, 2*(room-4.)/(t[1]+.5625*n[1]))
            if not light and room >= 51.:
                # Leave room for a second plane curving outwards. The end
                # of a single rotated shoulder would turn back into the arm.
                reach = length*abs(t[0])
                slope = min(garment.pitch[i], (room-38.)/reach)
                t = unit(np.array([s, slope]))
                n = s*normal(t)
                length = reach/abs(t[0])
                turn = a+length*t
                axis = unit(np.array([-s, .32]))
                sleeve = paper.corner(1, turn-t*.8, axis, -s*normal(axis),
                                      1.91*(459.-turn[1]), 'sleeve')
                if not sleeve:
                    return
                torso.append(sleeve)
        inks = [(1, 0.), (3, 3.)] if light else [(1, 0.)]
        if not close and garment.accent == 'bow' and _unlimited(paper, background(16)):
            inks += [(16, 3.), (1, min(gap*.144, length*.106))]
        if not close:
            # Reserve space below the shoulder for a short bevel and the
            # centre of a full sleeve sheet, even on a low, tilted pose.
            # Lower shoulders leave less of the upper arm visible.
            slope = np.clip(.145 + .24*garment.pitch[i], .15, .31)
            axis = unit(np.array([s*slope, 1.]))
            reach = length*abs(t[0])
            slope = min(garment.pitch[i], max(.085, (351.-a[1])/reach))
            t = unit(np.array([s, slope]))
            n = s*normal(t)
            length = reach/abs(t[0])
            raised = light and garment.free_hand and garment.free_hand[0]*s > 0
            cap, length, turn = _round_shoulder(paper, a, t, axis, length, s,
                                                 inks if light else [(1, 0.)], detail, outward=raised)
            torso.extend(cap)
        shoulder = _seam(paper, a, t, n, length, inks, 'shoulder')
        if not shoulder:
            return
        torso.extend(shoulder)
        if not close:
            arm = (464.-turn[1])/axis[1]
            if raised:
                # The wrist masks the inside of the sleeve. Put the cutting
                # paper outside it so we can finish the silhouette last.
                n = s*normal(axis)
                sleeve = _seam(paper, turn-t*.8+n*inks[1][1], axis, -n, arm, inks, 'outer_sleeve')
            elif light:
                sleeve = _seam(paper, turn-t*.8, axis, s*normal(axis), arm, inks, 'sleeve')
            else:
                # Rotate the full sleeve so its long side closes the
                # underarm instead of spending a separate liner there.
                sleeve = _seam(paper, turn-t*.8, s*normal(axis), axis, arm/.5625,
                               [(1,0.)], 'sleeve')
            if not sleeve:
                return
            torso.extend(sleeve)
            if light:
                hidden = garment.hands and garment.hands[0][0]*s > 0
                if not hidden and not (garment.free_hand and garment.free_hand[0]*s > 0):
                    lapels.extend(_crease(paper, a, gap, s, garment.pitch[i]))
            elif garment.accent == 'bow' and not garment.light_front and _unlimited(paper, background(16)):
                stripe = unit(np.array([-s*.49, 1.]))
                crease = a+[s*.88*gap, .38*gap]
                span = max(paper.minimum(1), (465.-crease[1])/stripe[1])
                fold = _seam(paper, crease, stripe, s*normal(stripe), span,
                             [(16,0.), (1,.056*gap)], 'pleat')
                if fold:
                    lapels.extend(fold)
        if not close and garment.accent == 'band':
            continue
        width = gap*(.13 if close else .31)
        peak = join.copy()
        if not close and garment.accent == 'tie':
            # End each lapel on the slanted edge of the tie, including
            # its slight widening. The same axes drive _tie below.
            tie = unit(np.array([garment.drift, 1.]))
            edge = -.118 if s < 0 else .132+.055*(.133+.121)
            peak += .133*gap*tie - (edge*gap-.85*s)*normal(tie)
            peak[0] = a[0]-s*max(.152*gap, (a[0]-peak[0])*s)
            width = gap*.23
        pieces = _collar(paper, a, peak, s, width, light, garment.collar, close,
                         sailor=not close and (garment.accent == 'bow' or compact))
        if not pieces:
            return
        if not close and light and (garment.hands or garment.free_hand):
            # Leave a single collar line behind the moving hand.
            pieces = pieces[:2]
        lapels[0:0] = pieces

    down = np.array([0., 1.])
    right = np.array([1., 0.])
    length = min(3.49*(459.-join[1]), (3.14 if not close else 2.88)*gap)
    if garment.light_front:
        length = min(length, 1.56*gap)
    hem = paper.corner(3 if light or garment.light_front else 1,
                       join-[length/2, 1.], right, down, length, 'shirt')
    if compact or (not close and garment.accent == 'band'):
        center = .5*(anchors[0][1]+anchors[1][1])
        width = min((2.48 if compact else 2.04)*gap, length)
        hem = paper.corner(1, [center[0]-.5*width, join[1]-1.], right, down, width, 'shirt')
    if hem:
        torso.insert(0,hem)
    if not close and garment.buttons and _unlimited(paper, _stamp(61)):
        torso.extend(_buttons(paper, join, gap, max(b[1] for _,b in anchors)))
    if close and garment.collar == 'navy' and _unlimited(paper, background(16)):
        t = unit(np.array([.72 if garment.overlap >= 0 else -.72, 1.]))
        n = -np.sign(t[0])*normal(t)
        placket = _seam(paper, join-5.*n, t, n, 87., [(16, 0.), (1, 9.)], 'placket')
        if not placket:
            return
        torso.extend(placket)
    if not close:
        if garment.neckband:
            neck.extend(_choker(paper, geometry, gap, garment.neckband))
        if garment.accent == 'tie':
            # The pale edge of a slanted tie reaches above the high shoulder.
            # Let the shoulder cover that edge, leaving the knot in the gap.
            start = int(hem is not None)
            torso[start:start] = _tie(paper, join, gap, garment.drift)
    return neck+torso+lapels


def _bow(paper, join, gap, colour, light_front):
    """Two flared loops and two tails. Cut the real board over the jacket."""
    ink = 2 if colour == 'green' else 8
    if not _unlimited(paper, background(ink)):
        return []
    loops, tails = [], []
    cover = 3 if light_front else 1
    span = max(paper.minimum(ink), .74*gap)
    for s in (-1, 1):
        lean = .17 if ink == 2 else .22
        down = unit(np.array([s*lean, 1.]))
        across = -s*normal(down)
        width = (.10 if light_front else .135)*gap
        if light_front:
            start = join+gap*np.array([s*.06, .053])
            crease = join+gap*np.array([s*.153, .10])
            under = unit(np.array([s, -.152]))
        else:
            # Bring the tail over the printed part of the loop. Match the
            # fold to the tail so no bright corner projects between them.
            corner = join+gap*np.array([s*.145, .117])
            start = corner-width*across-1.25*down
            crease = join+[0., gap*(.117+.135*lean)]
            under = across
        ribbon = paper.corner(ink, start, down, across, max(span, gap), 'ribbon')
        offset = 0. if light_front else 1.25
        edge = paper.corner(cover, start+width*across+offset*down, down, across,
                            max(span, gap), 'ribbon')
        d = unit(np.array([s, -.225 if light_front else -.24]))
        n = s*normal(d)
        top = join+.02*gap*np.array([0.,1.])-1.4*d
        loop = paper.corner(ink, top, d, n, span, 'bow', flip=ink==8)
        cut = paper.corner(cover, crease, under, s*normal(under), span+10., 'bow_fold')
        if not all((ribbon, edge, loop, cut)):
            return []
        tails.extend((ribbon, edge))
        loops.extend((loop, cut))
    result = tails+loops if light_front else loops+tails
    # The light ribbon cutters double as the front of the blouse.
    # Both jacket margins must be put back above those sheets.
    if light_front:
        inks = [(16, 0.), (1, gap*.069)] if _unlimited(paper, background(16)) else [(1,0.)]
        for s in (-1,1):
            t = unit(np.array([-s*.16, 1.]))
            trim = _seam(paper, join+gap*np.array([s*.79,-.116]), t, -s*normal(t),
                         gap, inks, 'vest')
            if not trim:
                return []
            result.extend(trim)
    return result


def _bodice(paper, join, gap, *, compact=False):
    if not _unlimited(paper, background(5)):
        return []
    result = []
    for side in (-1, 1):
        t = unit(np.array([-.1-.078*side, 1.]))
        n = -side*normal(t)
        edge = join-t*.028*gap-n*1.5
        span = max(gap*1.45, (465.-edge[1])/t[1])
        # Only the chest below the knot has to reach the lower edge. A
        # low chin can otherwise put the centre of the last sheet off-card.
        reach = .5*t[1] + max(0., n[1])*(.28125+.123*(1 if compact else 2))
        span = min(span, (458.-edge[1])/reach)
        if span < max(paper.minimum(1), paper.minimum(5)):
            return []
        # The lettering starts at about 13 percent of this sheet's width.
        depth = min(.18*gap, .123*span)
        inks = [(5, 0.), (1, depth)] if compact else [(5, 0.), (5, depth), (1, 2*depth)]
        stripe = _seam(paper, edge, t, n, span, inks, 'bodice')
        if not stripe:
            return []
        result.extend(stripe)
    return result


def _neckline(paper, geometry, gap, garment):
    """Leave skin between the neck band, shoulder tops and the raised hands."""
    _, anchors, _ = geometry
    drop = np.array([0., gap*.117])
    z = (anchors[0][1]+anchors[1][1])*.5 + drop
    width = .874*gap
    cover = [paper.corner(3, z-[width*.5, 4.], np.array([1., 0.]), np.array([0., 1.]),
                          width, 'neckline')]
    bodice = []
    for i, side in enumerate((-1, 1)):
        t = unit(np.array([side, garment.pitch[i]]))
        n = side*normal(t)
        p = anchors[i][1]+drop+2.8*n
        cover.append(paper.corner(3, p, t, n, .948*gap, 'neckline'))
        d = unit(np.array([side, -.23]))
        edge = z+[0., .44*gap]-3*d
        bodice.append(paper.corner(1, edge, d, side*normal(d), 1.11*gap, 'neckline'))
    return cover+bodice if all(cover+bodice) else []


def _costume(paper, geometry, gap, garment, *, detail=False, compact=False):
    chin, anchors, join = geometry
    accent = garment.accent
    result = []
    if accent == 'bow':
        bow = _bow(paper, join, gap, garment.collar, garment.light_front)
        if bow:
            return bow
        number = 62 if garment.collar == 'green' else 68
        for s in (-1, 1):
            d = unit(np.array([s*.26, 1.]))
            result.append(_letter(paper, number, join+d*.32*gap, d, .65*gap, 'ribbon'))
            d = unit(np.array([s, -.13]))
            result.append(_letter(paper, number, join+d*.28*gap, d*s, .56*gap, 'bow'))
    elif accent == 'band':
        if detail and garment.light:
            result.extend(_neckline(paper, geometry, gap, garment))
        for i, ((x, y), s) in enumerate(zip(garment.hands, (-1,1))):
            hand = _hand(paper, chin+[s*gap*x, (y+.118)*gap], gap, s)
            if not hand:
                return []
            result.extend(hand)
            t = unit(np.array([s, garment.pitch[i]]))
            cut = paper.corner(3, anchors[i][1]+t*.236*gap+[0., .117*gap], t,
                               -s*normal(t), .907*gap, 'shoulder_cut')
            if not cut:
                return []
            result.append(cut)
    elif accent == 'tie' and garment.hands:
        result.extend(_grip(paper, join, gap, garment, detail=detail))
    elif accent == 'inset':
        bib = _bodice(paper, join, gap, compact=compact)
        if bib:
            return bib
        for s in (-1, 1):
            d = unit(np.array([-.16*s, 1.]))
            result.append(_letter(paper, 1000000002, join+[s*.13*gap, .30*gap],
                                  d, .98*gap, 'bodice'))
    return [p for p in result if p is not None]


def _raised_fingers(paper, chin, gap, position):
    """An index finger crossing a thumb, with the curled fingers underneath."""
    x, y = position
    side = np.sign(x)
    top = chin+np.array([x-.06*side, y])*gap
    top[1] = min(459.-.76*gap, top[1])
    if top[1] < chin[1]+.25*gap:
        return []
    panels = []
    # The back knuckle and the wrist meet at exactly the same corner.
    back, rise = .241, .14
    profile = ((-back, rise, .102), (.024, .0, .68), (.051, .231, .64), (.18, .29, .53))
    for i, (offset, rise, angle) in enumerate(profile):
        p = top+gap*np.array([side*offset, rise])
        for k, inset in ((1, 0.), (3, 2.35)):
            d = unit(np.array([-side*(angle+.061*(k == 3 and i > 0)), 1.]))
            n = -side*normal(d)
            panels.append(paper.corner(k, p+inset*(d+n), d, n, .701*gap, 'fingers'))
    d = unit(np.array([side, .15]))
    p = top+gap*np.array([-side*.25, .465])
    panels.append(paper.corner(3, p, d, side*normal(d), .72*gap, 'palm'))
    # Cut both sides after all the knuckles, so neither a finger nor the
    # original sleeve line projects from the wrist.
    for sign, offset, rise, tilt in ((1, .19, .128, .085), (-1, back, rise, .102)):
        p = top+gap*np.array([sign*side*offset, rise])
        d = unit(np.array([sign*side*tilt, 1.]))
        edge = _seam(paper, p, d, -sign*side*normal(d), .82*gap, [(1, 0.), (3, 2.3)], 'wrist')
        if not edge:
            return []
        panels.extend(edge)
    return panels if all(panels) else []


def _wrap(paper, center, t, n, span, count, contact):
    """Expose fingertips on the front, not just a strip behind the far rim."""
    width = paper.minimum(1)
    edge = center-.28125*span*n
    start = edge + contact[0]*span*t
    end = edge + contact[1]*span*t
    step = (contact[1]-contact[0])*span/count
    panels = []
    for i in range(count):
        # The white front has to reach the next finger before it turns up.
        # Reserve a common band on the face of the prop, including the ink
        # inset. A short, tilted corner alone exposes the white layer below.
        lean = .12+.063*(i-.5*(count-1))
        inset_px = 2.65
        inside = .031*span+inset_px+1.75+step*(lean+.042)  # edge sampling margin
        length = max(inside, span*(.094-.013*(i-.57*(count-1))**2))
        corner = start+step*i*t+length*n
        for k, inset in ((1, 0.), (3, inset_px)):
            tilt = lean+.042*(k == 3)
            along = unit(t-tilt*n)
            out = unit(-tilt*t-n)
            panels.append(paper.corner(k, corner+inset*(along+out), out, along, width, 'grip'))
    ridge = unit(t-.055*n)
    back = unit(-n-.055*t)
    point = start-span*(.064*n+.020*t)
    length = max(width, step*count+.02*span)
    panels.append(paper.corner(1, point, ridge, back, length, 'grip'))
    panels.append(paper.corner(3, point+2.2*back-.21*span*ridge, ridge, back,
                               length+.25*span, 'grip'))
    # The short sides face the cap. The dark sheet doubles as the object
    # surface to the right of the last fingertip.
    panels.append(paper.corner(1, end-.071*span*n, n, t, width, 'grip'))
    panels.append(paper.corner(3, end+2.5*t, -n, t, width, 'grip'))
    return panels if all(panels) else []


def _support(paper, center, t, n, span, start, forearm, right, wrist, contact):
    """Use the bottle's heel as the join between the wrist and the palm.

    The short edge of the lower cutter must lie between the wrist outlines.
    Otherwise keep the rectangular heel instead of breaking a contour.
    """
    width = paper.minimum(3)
    s = np.sign(right[0])
    if .5625*span <= .92*width or .5625*width >= .93*.5625*wrist:
        return [], []
    heel = center + span*(-.5*t+.28125*n)
    across = unit(t+.76*n)
    down = -s*normal(across)
    origin = heel-.072*span*down
    low = origin-.28125*width*across
    high = origin+.28125*width*across
    room = .28125*wrist-1.
    bevel = None
    # Verify the width of the cut over the visible part of the arm.
    if max(abs((p-start)@right) for p in (low, high)) <= room:
        bevel = paper.corner(3, low, down, across, width, 'heel')
    outer = unit(-t-.91*n)
    edge = s*normal(outer)
    tip = center-span*(.5*t+.28125*n)
    # The outside bevel must stop before the first finger.
    trim = min(.060, (.5+contact[0])*.38)
    end = tip-trim*span*outer
    outside = paper.corner(3, end-.28125*width*edge, outer, edge, width, 'heel')
    bevels = [p for p in (bevel, outside) if p]

    # Extend the inner line up from the wrist, landing on the near rim.
    # Both papers start inside the arm. The foreground prop covers the end.
    join = start-(.28125*wrist-1.2)*right+.151*span*forearm
    to = center+span*(.129*t+.249*n)
    length = np.linalg.norm(to-join)
    if length < paper.minimum(1):
        return [], bevels
    along = (to-join)/length
    inside = s*normal(along)
    palm = _seam(paper, join, along, inside, length, [(1, 0.), (3, 2.35)], 'support')
    if (not palm or (join-center)@n < .30*span
            or (join-center)@n > .415*span or abs(along@t)<.90):
        palm = []
    return palm, bevels


def _carry(paper, chin, gap, item, *, detail=False):
    """Anchor the sleeve behind the prop and wrap the knuckles over its far rim."""
    s = np.sign(item.center[0])
    t = np.array(item.axis)
    n = -s*normal(t)
    center = chin+np.array(item.center)*gap
    span = min(item.length, item.width/.5625)*gap
    if (center<0).any() or (center>SIZE).any() or span < paper.minimum(1):
        return []
    heel, under = item.wrist
    start = center+span*(np.clip(heel+.115, -.398, -.26)*t
                        + np.clip(.5625*under-.118, .109, .181)*n)
    tilt = np.clip((heel+.53)*.88+.125, .03, .28)
    forearm = unit(np.array([s*tilt, 1.]))
    right = -s*normal(forearm)
    wrist = max(paper.minimum(1)+10., .844*gap)
    panels = []
    for k, d in ((1, 0.), (3,2.55)):
        p = paper.corner(k, start+right*(d-.28125*wrist), forearm, right, wrist-2*d/.5625, 'wrist')
        if not p:
            return []
        panels.append(p)
    base = start-.34*gap*right
    cuff = base+np.clip((418.-base[1])/forearm[1], .31*gap, .53*gap)*forearm
    arm = (466.-cuff[1])/forearm[1]
    length = max((paper.minimum(1)+4.25)/.5625, arm)
    sleeve = paper.corner(1, cuff, forearm, right, length, 'raised_sleeve')
    width = .5625*length-4.
    if not sleeve:
        # Put the short side down the arm. Keep the contact point and
        # wrist fixed even when the visible sleeve ends just off-card.
        length = max(paper.minimum(1)+4.25, .71*gap, arm/.5625)
        sleeve = paper.corner(1, cuff, right, forearm, length, 'raised_sleeve')
        width = length-4.
    if not sleeve:
        return []
    panels.append(sleeve)
    if detail and _unlimited(paper, background(16)):
        # Expose the quiet long edge of the street backdrop along the cuff.
        along = unit(right+.043*forearm)
        stripe = _seam(paper, cuff+.055*gap*forearm+2.*right, along, s*normal(along),
                       width, [(16, 0.), (1, .037*gap)], 'cuff')
        if stripe:
            panels.extend(stripe)
    # Finish the sleeve after the wrist cuts. Otherwise a real white
    # sheet long enough to bevel the heel also erases the cuff.
    cuffs = panels[2:]
    panels = panels[:2]
    cap = None
    if item.tip is not None and _unlimited(paper, background(2)):
        top = center+t*(min(.46, item.tip)*span)-n*(.400*span)
        cap = paper.corner(2, top, n, -t, .71*gap, 'cap')
    fill = 1 if item.dark else 3
    edge = 8 if item.warm else 2
    if not item.dark or not _unlimited(paper, background(edge)) or span < paper.minimum(edge):
        edge = 1
    panels.append(pose(background(edge), center, t, span, 'held_item'))
    if fill != edge:
        width = max(paper.minimum(fill), .956*span)
        panels.append(pose(background(fill), center, t, width, 'held_item'))
    # A small or pale object cannot hide the dark closing sheet. Keep its
    # fingers behind the rim instead of painting across the cap or the face.
    if item.dark and .30*span >= .5625*paper.minimum(1)+2.5:
        fingers = _wrap(paper, center, t, n, span, 4 if detail else 3, item.contact)
        if fingers:
            # The wrist's final white cut can also cover the cap. Put the
            # cap back on the far rim with its own dark foreground surface.
            palm, bevels = [], []
            if detail:
                palm, bevels = _support(paper, center, t, n, span, start, forearm,
                                        right, wrist, item.contact)
                panels[2:2] = palm
            if cap:
                length = max(paper.minimum(2), paper.minimum(1), .71*gap)
                lower = top + .135*span*n
                room = (min(.46, item.tip)-item.contact[1])*span
                lid = paper.corner(1, lower, n, -t, length, 'cap_edge')
                if lid and length < span*.539 and .5625*length+2. < room:
                    fingers += [cap, lid]
                else:
                    panels.insert(-2 if edge != fill else -1, cap)
            return panels+fingers+bevels+cuffs
    if cap:
        panels.insert(-2 if edge != fill else -1, cap)
    hand = center-span*(.195*t+.222*n)
    width = max(.44*span, paper.minimum(3)+7.)
    if (hand < 0).any() or (hand > SIZE).any():
        return []
    behind = [pose(background(1), hand, t, width, 'grip'),
              pose(background(3), hand, t, width-7., 'grip')]
    return behind+panels+cuffs


def _fit_outfit(layers, gesture, budget):
    """Keep multi-sheet marks together, giving a gesture priority over seams."""
    for candidate in (layers+gesture, layers) if gesture else (layers,):
        if len(candidate) <= budget:
            return candidate
        for omit in (('buttons', 'button_edge'), ('pleat', 'blazer')):
            candidate = [p for p in candidate if p['component_role'] not in omit]
            if len(candidate) <= budget:
                return candidate
    return []


def body_layers(paper, head, gap, jaw, garment, *, close=False, budget=36):
    geometry = _anchors(jaw, head, gap, garment, close)
    if not geometry:
        return []
    if close:
        return _fit_outfit(_coat(paper, geometry, gap, garment, True) or [], [], budget)

    # Try the complete gesture on a simpler jacket before dropping it.
    # Thresholds on the budget alone used to remove a hand at 45 layers
    # that had fitted at 43. Keep the compact candidate available.
    inset = garment.item and garment.accent == 'inset' and _unlimited(paper, background(5))
    expected = bool(garment.hands or garment.item or garment.free_hand)
    plain = []
    for detail, arc, compact in ((True, True, False), (True, True, True),
                                 (True, False, True), (False, False, True)):
        if compact and detail and arc and not inset:
            continue
        simple = bool(compact and inset)
        layers = _coat(paper, geometry, gap, garment, False, compact=simple, detail=arc)
        if not layers:
            continue
        accents = _costume(paper, geometry, gap, garment, detail=detail, compact=simple)
        gesture = accents if garment.hands else []
        if not garment.hands:
            layers += accents
        if garment.item:
            gesture = _carry(paper, geometry[0], gap, garment.item, detail=detail)
            if not arc and len(layers)+len(gesture) > budget:
                for role in ('heel', 'support'):
                    gesture = [p for p in gesture if p['component_role'] != role]
                    if len(layers)+len(gesture) <= budget:
                        break
        elif garment.free_hand:
            gesture = _raised_fingers(paper, geometry[0], gap, garment.free_hand)
        if gesture and not detail and len(layers)+len(gesture) > budget:
            # The neck ribbon is separate from the structural neck edges.
            # Only trade it after trying the full and compact sleeves.
            layers = [p for p in layers if p['component_role'] != 'choker']
        chosen = _fit_outfit(layers, gesture, budget)
        if chosen and (not expected or gesture and chosen[-1] is gesture[-1]):
            if garment.free_hand:
                chosen.sort(key=lambda p: p['component_role'].startswith('outer_'))
            return chosen
        if chosen and not plain:
            plain = chosen
    return plain


def _hair(frame):
    return [p for p in frame['layers'] if p['component_role'] == 'hair_tone']


def _spare_words(anchors, renderer, count, locked):
    """Free the same overlapping words across a linked set of shots.

    Pool actual coloured ink in 12 px cells. A word which alone bridges
    a gap is more valuable than the third word at the same position. Count
    duplicate colours separately so a dark strand cannot erase all accents.
    """
    if count <= 0:
        return set()
    first = _hair(anchors[0])
    keys = [p['uid'] for p in first]
    blocked = np.array([key in locked for key in keys], dtype=bool)
    if len(keys)-count < 16 or (~blocked).sum() < count:
        return
    palette = {k:i for i,k in enumerate(sorted({p['asset_key'] for p in first}))}
    cells = 68*39
    masks = np.zeros((len(keys), len(anchors), 1+len(palette), cells), np.float32)
    for col, frame in enumerate(anchors):
        for i, p in enumerate(_hair(frame)):
            (x, y, _, _), rgba = renderer.raster(p)
            alpha = rgba[:,:,3]
            v, u = np.nonzero((alpha>.34) & (rgba[:,:,:3].min(2) < alpha*.78))
            hist = np.bincount((v+y)//12*68+(u+x)//12, minlength=cells)
            masks[i, col, 0] = np.minimum(1., hist/16.)
            masks[i, col, 1+palette[p['asset_key']]] = np.minimum(1., hist/20.)
    factors = np.ones_like(masks[0])
    factors[:, 1:] *= .19
    tip = np.array([1.65 if p.get('purpose','').endswith('fringe_tip') else 1. for p in first])
    total = masks.sum(0)
    removed = set()
    for _ in range(count):
        cost = np.sum(masks*factors/(.25+total)**3, axis=(1,2,3))*tip
        cost[blocked] = np.inf
        index = int(cost.argmin())
        removed.add(keys[index])
        total -= masks[index]
        blocked[index] = True
    return removed


def _jaw(layers, renderer):
    contours = [p for p in layers if p['component_role'] == 'jaw']
    return renderer.render(contours).min(2) < .56


def _protected(head, gap, jaw):
    # Include the real jaw and the whole facial interior. A paper placed
    # under the jaw can still hit the far cheek in a three-quarter pose.
    yy, xx = np.ogrid[:459,:816]
    dx, dy = xx+.5-head.center[0], yy+.5-head.center[1]
    u = (dx*head.axes[0,0]+dy*head.axes[0,1])/gap
    v = (dx*head.axes[1,0]+dy*head.axes[1,1])/gap
    guard = jaw | ((abs(u)<.81) & (v>-.39) & (v<.31))
    # A box around the mouth can include the *outside* of a turned cheek.
    # Stop at the visible contour, keeping all pixels inside the lower face.
    above = np.logical_or.accumulate(jaw[::-1], axis=0)[::-1]
    guard |= (abs(u)<.53) & (v>=.31) & above
    return guard


def _compose(frame, guard, body, remove, renderer, limits):
    """Keep the native facial stack below the outfit and hair in front."""
    layers = list(bare(frame['layers']))
    boundary = len(layers)
    base = renderer.render(layers)
    old = base.copy()
    for p in _hair(frame):
        renderer.paint(old, p)
    for index, p in enumerate(body):
        layers.append(dict(p, uid=f'BUST_{index}', z=len(layers)))
    for p in _hair(frame):
        if p['uid'] not in remove:
            layers.append(dict(p, z=len(layers)))
    layers = [dict(p, z=i) for i,p in enumerate(layers)]
    validate_layers(layers, renderer, limits)
    for p in layers[boundary:]:
        renderer.paint(base, p)
    old = np.uint8(np.clip(old[:,:,::-1]*255., 0, 255))
    new = np.uint8(np.clip(base[:,:,::-1]*255., 0, 255))
    if not np.array_equal(old[guard], new[guard]):
        return
    return dict(frame, layers=layers, sha=hashlib.sha256(new.tobytes()).hexdigest(),
                body_layers=len(body), released_words=len(remove))


def still_bust(frame, geometry, garment, pivot, renderer, sizes):
    """Try a compact portrait. A miss lets the caller keep the large portrait."""
    limits = SizeLimits(renderer.assets, sizes)
    gap = frame['scale']*geometry[3]
    head = head_at(frame, geometry, frame['scale'], pivot)
    jaw = _jaw(frame['layers'], renderer)
    guard = _protected(head, gap, jaw)
    paper = Paper(limits)
    budget = 200-len(frame['layers'])
    body = body_layers(paper, head, gap, jaw, garment, budget=budget)
    if not body:
        return
    dressed = _compose(frame, guard, body, set(), renderer, limits)
    # A held object crossing the far cheek should cost just the gesture.
    if dressed is None and any(p['component_role'] in ('held_item','fingers','knuckle','grip')
                               for p in body):
        plain = replace(garment, hands=(), item=None, free_hand=None)
        coat = body_layers(paper, head, gap, jaw, plain, budget=budget)
        if coat:
            dressed = _compose(frame, guard, coat, set(), renderer, limits)
    return dressed


def _collar_track(frames, shot, geometry, pivot, costume, renderer):
    """Track a torso separately from the chin.

    The neck moves less than the head during a reaction. Use the source
    intervals, not the number of intermediate blink drawings. Fit one
    shoulder span and lapel depth that are feasible throughout the shot.
    """
    gap = shot['scale']*geometry[3]
    heads = [head_at(f, geometry, shot['scale'], pivot) for f in frames]
    t = np.array([.5*(f['start']+f['stop']) for f in frames])
    lengths = np.array([f['stop']-f['start'] for f in frames])
    radius = 1.6*np.median(lengths)
    middle = [h.at(*h.jaw[2])[0] for h in heads]
    drift = np.array([h.center[0] for h in heads])-middle
    trajectory = middle+np.clip(.5*drift, -.17*gap, .17*gap)
    rest = np.average(trajectory, weights=lengths)
    poses = []
    for f, h, now in zip(frames, heads, t):
        weights = lengths*np.exp(-.5*((t-now)/radius)**2)
        move = np.average(trajectory, weights=weights)-rest
        center = rest+np.clip(.36*move, -.10*gap, .10*gap)
        jaw = _jaw(f['layers'], renderer)
        points = _anchors(jaw, h, gap, costume, True, center)
        if not points:
            return
        poses.append((h, jaw, points))
    # Each sheet must have a reachable centre even at the lowest point of
    # the nod. Solve the worst pose before placing any shoulder, so the rim
    # cannot squeeze and re-expand the shirt on consecutive frames.
    level = max(base[1] for _,_,(_,a,_) in poses for _,base in a)
    depth = max(join[1] for _,_,(_,_,join) in poses)
    for _, _, (_,anchors,join) in poses:
        join[1] = depth
        for _,a in anchors:
            a[1] = level
    return poses


def _group_plan(cuts, group, donor, ref, garments, axes, pivot, renderer, limits, report):
    template = garments[donor]
    if not template:
        template = next((garments[j] for j in group if garments[j]), None)
    if not template:
        return
    poses, anchors = [], []
    paper = Paper(limits)
    excess = 0
    for j in group:
        report(len(poses))
        shot = ref['shots'][j]
        key = shot['key']
        own = garments[j]
        # A repeated close-up may borrow colours but never another shot's
        # gesture. Use only exposed clothing for a tight crop.
        costume = replace(template, hands=(), pitch=(own or template).pitch)
        gap = axes[key][3]*shot['scale']
        cut = cuts[j]
        anchors.append(min(cut,key=lambda f:abs(f['source']-key)))
        track = _collar_track(cut, shot, axes[key], pivot, costume, renderer)
        if track is None:
            return
        for f, (h, jaw, geometry) in zip(cut, track):
            body = _coat(paper, geometry, gap, costume, True)
            if not body:
                return
            poses.append((f, _protected(h, gap, jaw), body))
            excess = max(excess, len(f['layers'])+len(body)-200)
    locked = set()
    if excess:
        tracks = {tuple((p['uid'],p['asset_key']) for p in _hair(f)) for f,*_ in poses}
        if len(tracks) != 1:
            return
        for frame, guard, _ in poses:
            for p in _hair(frame):
                if p['uid'] in locked:
                    continue
                (x, y, x1, y1), rgba = renderer.raster(p)
                if np.any(guard[y:y1, x:x1] & (rgba[:,:,3] > 0.)):
                    locked.add(p['uid'])
    remove = _spare_words(anchors, renderer, excess, locked)
    if remove is None:
        return
    result = []
    for i, args in enumerate(poses):
        if i % 3 == 0:
            report(len(poses)+i)
        dressed = _compose(*args, remove, renderer, limits)
        if not dressed:
            return
        result.append(dressed)
    return result


def restyle_bust(words, ref, images, axes, pivot, renderer, sizes, *, progress=None):
    """Freeze acting and cut intervals. Commit or reject an entire linked outfit."""
    cuts = performance_cuts(words, ref)
    limits = SizeLimits(renderer.assets, sizes)
    garments = [measure_garment(images[s['key']], axes[s['key']], close=True) for s in ref['shots']]
    fallback = []
    done = 0
    def report(offset):
        if progress:
            progress(done+offset, 2*len(words['frames']))
    for donor, group in linked_shots(ref).items():
        plan = _group_plan(cuts, group, donor, ref, garments, axes, pivot, renderer, limits, report)
        if plan:
            for j in group:
                cuts[j] = [f for f in plan if f['shot'] == j]
        else:
            fallback.extend(j+1 for j in group)
        done += 2*sum(len(cuts[j]) for j in group)
    return dict(words, style='portrait_bust', frames=[f for cut in cuts for f in cut],
                fallback_shots=sorted(fallback))


def _shoulder_caps(paper, layers, center, garment):
    """Continue each exposed colour-panel shoulder down the outside of the arm."""
    parts = []
    for p in layers:
        if p['component_role'] not in ('shoulder', 'sleeve_outer') or p['asset_key'] != background(1):
            continue
        side = 1 if p['x']*816 > center[0] else -1
        pitch = garment.pitch[1 if side > 0 else 0]
        q = sheet_quad(p)
        peak = np.argmax(side*q[:, 0])
        edge = q[peak]
        tangent = unit(edge - min((q[(peak-1)%4], q[(peak+1)%4]), key=lambda a: a[1]))
        origin = edge - 1.5*tangent
        rise = 459.-origin[1]
        if rise < 3.:
            return []
        # A lower shoulder has less room for the centre. Turn the sheet by
        # 90 degrees before reducing the visible slope of the upper arm.
        lean = np.clip(.35 + .64*pitch, .28, .64)
        arm = unit(np.array([side*lean, 1.]))
        inward = side*normal(arm)
        p = paper.corner(1, origin, arm, inward, (rise+3.)/arm[1], 'sleeve_cap')
        if not p:
            lean = min(lean, 2*(rise-.75)/paper.minimum(1)-.5625,
                       .5625*(rise-3.)/(rise+2.))
            arm = unit(np.array([side*lean, 1.]))
            inward = side*normal(arm)
            p = paper.corner(1, origin, inward, arm, (rise+2.)/(.5625*arm[1]), 'sleeve_cap')
        if p is None:
            return []
        parts.append(p)
    return parts


def _tailor_cut(frames, shot, geometry, pivot, costume, renderer, limits):
    """Add two sleeves as a unit. Never alternate between designs during a blink."""
    from .portrait_fringe import recover_fringe_space

    paper = Paper(limits)
    plans = []
    for f in frames:
        h = head_at(f, geometry, shot['scale'], pivot)
        extra = _shoulder_caps(paper, f['layers'], h.center, costume)
        if len(extra) != 2:
            return
        old = f['layers']
        if len(old) + 2 > 200:
            # Borrow only *fully* hidden sheets. The stock replay of the
            # original drawing must still match bit-for-bit before dressing.
            rows, room = recover_fringe_space(renderer, [(old, [], [])], 200-len(old), 2)
            if room < 2:
                return
            old = rows[0][0]
        plans.append((old, extra, h))

    dressed = []
    for f, (old, extra, h) in zip(frames, plans):
        canvas = renderer.render(old)
        before = np.uint8(np.clip(canvas[:, :, ::-1]*255., 0, 255))
        if hashlib.sha256(before.tobytes()).hexdigest() != f['sha']:
            return
        for p in extra:
            renderer.paint(canvas, p)
        after = np.uint8(np.clip(canvas[:, :, ::-1]*255., 0, 255))
        # Keep the jaw, expression, and the opening in front of the sleeve.
        jaw = _jaw(old, renderer)
        protected = _protected(h, geometry[3]*shot['scale'], jaw)
        if not np.array_equal(before[protected], after[protected]):
            return
        layers = [dict(p, z=i) for i, p in enumerate(old)]
        for i, p in enumerate(extra):
            layers.append(dict(p, z=len(layers), uid=f'CAP_{i}'))
        validate_layers(layers, renderer, limits)
        dressed.append(dict(f, layers=layers, sha=hashlib.sha256(after.tobytes()).hexdigest()))
    return dressed


def portrait_bust(acting, ref, images, axes, pivot, renderer, sizes, *, progress=None):
    """Prefer the linked colour rig. Fall back to lettering by whole identity."""
    from .dialogue_identity import restyle
    from .word_locks import restyle_words

    def stage(start, span):
        if progress:
            return lambda cur, total: progress(start*total + span*cur, 100*total)

    panels = restyle(acting, ref, images, axes, pivot, renderer, sizes, progress=stage(0, 47))
    missed = set(panels['fallback_shots'])
    fallback = []
    rows = panels['frames']
    if missed:
        words = restyle_words(acting, ref, images, axes, pivot, renderer, sizes, progress=stage(47, 18))
        backup = restyle_bust(words, ref, images, axes, pivot, renderer, sizes, progress=stage(65, 20))
        fallback = sorted(missed.intersection(backup['fallback_shots']))
        rows = [lettered if panel['shot']+1 in missed else panel
                for panel, lettered in zip(rows, backup['frames'], strict=True)]
    cuts = [[] for _ in ref['shots']]
    for row in rows:
        cuts[row['shot']].append(row)
    limits = SizeLimits(renderer.assets, sizes)
    tailored = []
    done = 0
    for donor, group in linked_shots(ref).items():
        if all(j+1 in missed for j in group):
            continue
        key = ref['shots'][donor]['key']
        costume = measure_garment(images[key], axes[key], close=True)
        if costume is None:
            continue
        for j in group:
            shot = ref['shots'][j]
            dressed = _tailor_cut(cuts[j], shot, axes[shot['key']], pivot, costume, renderer, limits)
            if dressed:
                cuts[j] = dressed
                tailored.append(j+1)
            done += 1
            if progress:
                progress(85*len(cuts)+15*done, 100*len(cuts))
    if progress:
        progress(100, 100)
    return dict(panels, style='portrait_bust', frames=[f for cut in cuts for f in cut],
                fallback_shots=fallback, word_hair_shots=sorted(missed),
                shaped_sleeve_shots=sorted(tailored))
