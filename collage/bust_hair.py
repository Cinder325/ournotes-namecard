"""R42. Read a bust's hair in face space and fit whole sheets to the visible locks."""
from dataclasses import dataclass
import hashlib

import cv2
import numpy as np

from . import dialogue_identity as dt, portrait_ribbons as rb, upper_body as ub
from .limits import SizeLimits
from .portrait_ribbons import Paper, SIZE, background, normal, unit


@dataclass
class Crown:
    lab: np.ndarray
    valid: np.ndarray
    colour: np.ndarray
    skin: np.ndarray
    fringe: np.ndarray
    part: float


def sample_crown(image, geometry):
    """Local x,y in hundredths of the eye separation, independent of tilt."""
    _, _, center, gap, axes = geometry
    matrix = axes * (100. / gap)
    mat = np.column_stack([matrix, [220, 175] - matrix @ center])
    src = cv2.warpAffine(image, mat, (440, 390), borderMode=cv2.BORDER_REPLICATE)
    valid = cv2.warpAffine(np.ones(image.shape[:2], np.uint8), mat, (440, 390),
                           flags=cv2.INTER_NEAREST).astype(bool)
    y, x = np.indices(valid.shape) - np.array([175, 220])[:, None, None]
    lab = cv2.cvtColor(cv2.GaussianBlur(src, (5, 5), 1.), cv2.COLOR_BGR2LAB).astype(float)
    face = valid & (abs(x) < 27) & (y > 24) & (y < 56)
    roof = valid & (abs(x) < 70) & (y < -65) & (y > -108)
    if face.sum() < 450 or roof.sum() < 760:
        return
    skin = np.median(lab[face], 0)
    crown = np.median(lab[roof], 0)
    scale = np.array([.59, 1.6, 1.4])
    axis = (crown - skin) * scale
    if np.linalg.norm(axis) < 7.:
        return
    field = ((lab - skin) * scale @ axis) / (axis @ axis)
    # A thin eyebrow is not a fringe: require support from the crown down.
    signal = cv2.GaussianBlur(np.clip((field - .28) / .43, 0., 1.), (7, 9), 2.3)
    response = np.cumsum(signal[55:155, 145:295] - .53, axis=0)
    d = np.argmax(response, axis=0).astype(np.float32) - 120
    fringe = cv2.GaussianBlur(d[None, :], (13, 1), 3.)[0]
    interior = fringe[19:132]
    gate = np.maximum(np.percentile(interior, 65) - interior - 8., 0.)**2
    part = np.average(np.arange(-56, 57), weights=gate) if gate.sum() > 440 else 0.
    return Crown(lab, valid, crown, skin, fringe, float(part))


def extent(read, h, gap, side):
    """Use separate temple and below-ear evidence, not one symmetric wig."""
    y, x = np.indices(read.valid.shape) - np.array([175, 220])[:, None, None]
    x *= side
    temple = abs(h.jaw[0 if side < 0 else 4, 0]) * 100. / gap
    shade = read.lab - read.colour
    chroma = np.linalg.norm(shade[:, :, 1:], axis=2)
    distance = np.linalg.norm(shade * [.55, 1.45, 1.45], axis=2)
    similar = (distance < 27.) | ((shade[:, :, 0] < -15.) & (distance < 46.)
                                  & (chroma < 6.) & (read.colour[0] > 140))
    similar &= np.linalg.norm((read.lab - read.skin) * [.6, 1.3, 1.4], axis=2) > 10.
    similar &= read.valid & (x > max(61, temple * .68)) & (x < temple + 70)
    hue = read.colour[1:] - 128
    if 1 < np.linalg.norm(hue) < 10:
        similar &= ((read.lab[:, :, 1:] - 128) @ unit(hue)) > 1.3

    def width(a, b):
        return (similar & (y > a) & (y < b)).sum() / float(b - a)

    broad, base, end, foot = width(-40, 10), width(30, 76), width(72, 113), width(117, 157)
    depth = np.interp(.59 * end + .41 * foot, [0, 8, 24, 40, 57], [.62, .77, 1.14, 1.72, 2.08])
    if min(broad, base) < 9 and end < 18:
        depth = .65
    # A dark lock may shift towards violet below the ear. Strict crown matching
    # then mistakes a cast shadow for a haircut. Require a single dark component
    # from temple to shoulder, never a disconnected black sleeve or subtitle.
    if (depth < 1.4 and min(broad, base) > 12 and read.colour[0] < 90
            and read.skin[0] - read.colour[0] > 38):
        band = (read.valid & (x > max(61, temple*.68)) & (x < temple+70)
                & (y >= -12) & (y < 153))
        dark = band & (shade[:, :, 0] < 16.) & (chroma < 30.)
        n, labels = cv2.connectedComponents(np.uint8(dark))
        bins = [(0, 32), (32, 72), (72, 112), (112, 150)]
        support = [np.bincount(labels[band & (y >= a) & (y < b)], minlength=n)[1:]/(b-a)
                   for a, b in bins]
        if np.any(np.min(support, axis=0) >= 12.):
            depth = 1.55
    wide = np.clip(.118 + .0042 * broad, .175, .53)
    # Fit the tangent using only edge pixels of plausible hair. The image
    # gradient is normal to a strand. Regularize towards vertical in low light.
    gy, gx = np.gradient(read.lab[:, :, 0])
    near = similar & (y > -8) & (y < 107)
    dx, dy = gx[near]*side, gy[near]
    flow = np.clip(-(dx@dy)/(dx@dx+4600.), -.35, .33)
    return float(wide), float(depth), float(flow)


def hair_guard(h, gap, canvas):
    yy, xx = np.ogrid[:459, :816]
    dx, dy = xx + .5 - h.center[0], yy + .5 - h.center[1]
    u = (dx*h.axes[0, 0] + dy*h.axes[0, 1]) / gap
    v = (dx*h.axes[1, 0] + dy*h.axes[1, 1]) / gap
    eyes = (abs(u) < .76) & (v > -.18) & (v < .25)
    return cv2.dilate(np.uint8(eyes | (canvas.min(2) < .63)), np.ones((5, 5), np.uint8))


def side_stack(paper, h, gap, side, read, guard, shape, renderer, *, compact):
    width, depth, flow = shape
    width = max(.29, width)
    short = depth < 1.4
    if short:
        depth = np.clip(depth+.03, .82, 1.06)
    else:
        depth = max(depth, 2.72 + 2.9*max(0., flow))
    y, x = np.nonzero(guard)
    u, v = ((np.column_stack([x, y]) + .5 - h.center) @ h.axes.T / gap).T
    u *= side

    def boundary(slope):
        return float((u - slope * v).max()) + 3.3 / gap

    temple = abs(h.jaw[0 if side < 0 else 4, 0]) / gap
    lean = -.109 + .34*flow if short else -.09 + .31*flow
    drift = .56*flow + (-.025 if short else .12)
    inner = max(.815, temple + .035, boundary(lean))
    edge = inner + width
    # The innermost planes follow the brow and the real cheek. Project the
    # protected ink onto each tangent instead of shifting the whole hairstyle.
    sweep = np.clip(.893 - .0064 * side * read.part, .65, 1.24)
    bend = .31
    shaded = family(read.colour)[0] in (7, 21, 15)
    planes = [
        (max(boundary(sweep), inner + .54 * (sweep - bend)), sweep, 5),
        (max(boundary(bend), inner - .012), bend, 5),
        (inner, lean, 5),
        (inner + (.161 if shaded else .305)*width, lean + (.001 if shaded else .04), 5),
        (inner + (.22 if compact or short else .61)*width, lean + (.0 if compact or short else .102) + .37*max(0., flow), 5),
        (edge + .68, .795, 3),
        (edge + .106, .39, 3),
        (edge - .009, .16, 3),
        (edge + .01, drift, 3),
    ]
    if compact or short:
        del planes[3]
    if not short:
        del planes[-2]
    if short:
        # Share one shallow bevel across the cheek.
        planes[-2:] = [(edge-.042, .5*drift, 3)]
        planes.append((edge + .035, min(-.352, drift-.205), 3))
    if short or flow < -.06:
        slope = lean-min(.70, .149 + .59*width/depth)
        planes.append((inner + (lean - slope)*depth, slope, 3))
    edges = []
    for origin, tilt, ink in planes:
        a = h.at(gap * side * max(origin, boundary(tilt)), 0.)
        t = unit(np.array([side*tilt, 1.]) @ h.axes)
        edges.append((a, t, -side * normal(t), ink))
    stack = paper.sweep(edges)
    if stack and short and depth > .98:
        height = .60
        x = inner + lean*height + .131
        t = unit(np.array([side*(lean-.19), 1.]) @ h.axes)
        n = -side*normal(t)
        p = paper.corner(3, h.at(side*x*gap, height*gap), t, n, .84*gap, 'side_hair')
        if p and rb.avoids([p], guard, renderer):
            stack.append(p)
    return stack


def _tips(read):
    """Pick the actual low points of the fringe and the slant of nearby strands."""
    f = read.fringe
    peaks = [i for i in range(4, 146) if f[i] >= f[i-4:i+5].max() and f[i] > -61]
    taken = []
    for i in sorted(peaks, key=lambda i: -f[i]) + [12, 140, 48, 102, 74, 27, 122]:
        if all(abs(i - j) >= 16 for j in taken):
            taken.append(i)
    y, x = np.indices(read.lab.shape[:2]) - np.array([175, 220])[:, None, None]
    gy, gx = np.gradient(read.lab[:, :, 0])
    for i in taken:
        px = i - 75
        py = float(np.clip(f[i], -76, -20))
        near = (abs(x-px) < 19) & (y > py-58) & (y < py+2) & read.valid
        dx, dy = gx[near], gy[near]
        prior = np.clip((px-read.part)*.006, -.66, .66)
        # The image gradient is normal to the strand. Anchor a weak
        # direction to the part instead of copying a nearby eyebrow.
        denom = dx @ dx
        slope = (prior*4600. - dx@dy) / (4600. + denom)
        yield px, py, float(np.clip(slope, -.91, .91))


def _bits(mask):
    return int.from_bytes(np.packbits(mask), 'little')


def _footprint(p, points):
    angle = np.deg2rad(-p['angle'])
    axis = np.array([np.cos(angle), np.sin(angle)])
    origin = SIZE*np.array([p['x'], p['y']])
    uv = (points-origin) @ np.array([axis, normal(axis)]).T / (p['width']*SIZE) + .5
    return (np.minimum(uv, 1.-uv) >= 0.).all(1), uv


def _fan(paper, tip, axes, sign, outer, planes):
    """Share a single real white cutter between several coloured planes."""
    panels, corners = [], []
    for origin, slope in planes:
        d = unit(np.array([-sign*slope, -1.]) @ axes)
        if d[1] >= -.1:
            return
        n = sign * normal(d)
        length = (origin[1]+2.)/-d[1]
        layer = paper.corner(5, origin, d, n, length, 'fringe')
        if not layer:
            return
        panels.append(layer)
        area, poly = cv2.intersectConvexConvex(rb.VIEW, np.float32(rb.sheet_quad(layer)))
        if area < 1.:
            return
        corners.extend(poly.reshape(-1, 2))
    t = unit(np.array([-sign*outer, -1.]) @ axes)
    n = sign * normal(t)
    spans = rb._clip(cv2.convexHull(np.float32(corners)).reshape(-1, 2), tip, n) - tip
    if not len(spans):
        return
    lo, hi = (spans@t).min()-1., (spans@t).max()+1.
    cutter = paper._edge(3, tip, t, n, lo, max(hi, lo+paper.minimum(3)), (spans@n).max()+1., 'fringe')
    if cutter:
        return panels + [cutter]


def _spread(paper, tip, axes, sign, turn, aperture, count):
    """Tangent planes on an arc meet at one visible tip.

    The native centre must remain on the card. Reduce the radius as the
    available space above the tip gets close to a minimum half diagonal.
    """
    base = turn+aperture/count
    half = .5*np.hypot(1., .5625)*paper.minimum(5)
    radius = max(0., min(tip[1]-half-3.3, 44.))*2.18
    planes = []
    for angle in np.linspace(turn+aperture, turn, count, endpoint=False):
        local = [sign*(np.cos(angle)-np.cos(base)), np.sin(base)-np.sin(angle)]
        planes.append((tip+radius*np.array(local)@axes, np.tan(angle)))
    return _fan(paper, tip, axes, sign, np.tan(turn), planes)


def _fringe_pool(paper, h, gap, read, guard, renderer):
    for j, (px, py, lean) in enumerate(_tips(read)):
        s = np.sign(lean) if abs(lean) > .055 else (1 if px >= read.part else -1)
        for direction in (s, -s):
            for n, turn, aperture in ((3, .12, .405), (4, .068, .565), (5, .05, .703),
                                      (5, .27, .725), (6, .094, .83), (3, .398, .351)):
                for rise in (0, 6, 12, 18, 26, 36, 46):
                    point = h.at(.01*gap*px, .01*gap*(py-rise))
                    if point[1] < 10.:
                        break
                    layers = _spread(paper, point, h.axes, direction, turn, aperture, n)
                    if layers and rb.avoids(layers, guard, renderer):
                        yield 1 << j, layers
                        break
        theta = abs(lean)
        # A slim and a broad lock can share a tip, but only one can win.
        for width, tilt, bend in ((.25, theta, 0.), (.43, theta, .35), (.24, theta, .28),
                                  (.44, .67*theta, 0.), (.255, theta+.2, .39),
                                  (.27, .17*theta, .52), (.56, theta, .41),
                                  (.51, theta, -2), (.73, theta+.10, -3), (.44, .72*theta+.09, -3)):
            inner = tilt + .55*width
            outer = tilt - .45*width
            for rise in (0, 5, 11, 17, 25, 34, 46):
                point = h.at(.01*gap*px, .01*gap*(py-rise))
                if point[1] < 9.:
                    break
                if bend < 0:
                    planes = ((point, m) for m in np.linspace(inner, outer, -bend, endpoint=False))
                    layers = _fan(paper, point, h.axes, s, outer, planes)
                    if layers and rb.avoids(layers, guard, renderer):
                        yield 1 << j, layers
                        break
                    continue
                if bend:
                    span = .21*gap
                    inside = [(span, inner), (185, inner+bend)]
                    outside = [(span, outer), (185, outer+.16)]
                else:
                    inside, outside = [(185, inner)], [(185, outer)]
                layers = paper.curl(point, h.axes, s, 5, inside, outside, 'fringe')
                if layers and rb.avoids(layers, guard, renderer):
                    # The lower sheet hides the print on its neighbour near the root.
                    ink = [p for p in layers if p['asset_key'] != background(3)]
                    yield 1 << j, ink[::-1] + layers[len(ink):]
                    break


def fit_fringe(paper, renderer, h, gap, read, guard, sides, room):
    """R42. Fit the cut-out after every later paper, including other locks."""
    yy, xx = np.mgrid[-172:-7:2, -96:97:2]
    xy = h.center + np.stack([xx, yy], axis=2) @ h.axes * (gap*.01)
    x, y = np.rint(xy).astype(int).transpose(2, 0, 1)
    keep = (x >= 0) & (y >= 0) & (x < 816) & (y < 459)
    keep[keep] &= guard[y[keep], x[keep]] == 0
    for p in sides:
        keep[keep] &= ~_footprint(p, xy[keep])[0]
    points = xy[keep]
    if not len(points):
        return []
    u, v = xx[keep], yy[keep]
    profile = read.fringe[np.clip(u+75, 0, 149)]
    desired = _bits(v <= profile)
    edge = _bits(abs(v-profile) < 9.)
    gaps = _bits((v > profile+6) & (abs(u-read.part) < 21))
    tips = [_bits(((u-px)/10.)**2+((v-py+11)/13.)**2 < 1.) & desired
            for px, py, _ in _tips(read)]
    tips = [(b, .24*b.bit_count()) for b in tips if b.bit_count() > 18]
    palette = family(read.colour)
    margin = {4: .205, 5: .205, 6: .23, 7: .205, 8: .216, 15: .162, 17: .14, 21: .108}.get(palette[0], .15)
    pool = []
    for slot, group in _fringe_pool(paper, h, gap, read, guard, renderer):
        cover = ink = print_risk = 0
        for p in group:
            mask, uv = _footprint(p, points)
            bits = _bits(mask)
            cover |= bits
            print_risk &= ~bits
            if p['asset_key'] == background(3):
                ink &= ~bits
            else:
                ink |= bits
                print_risk |= _bits(mask & (uv[:, 1] > margin) & (uv[:, 0] > .08) & (uv[:, 0] < .92))
        if ink.bit_count() > 13:
            pool.append((slot, group, cover, ink, print_risk))

    def score(paint, risk, cost, curves):
        holes = desired & ~paint
        spill = paint & ~desired
        missing = sum(max(0., 1.-(paint & b).bit_count()/need) for b, need in tips)
        return (holes.bit_count() + 3.1*spill.bit_count() + 2.5*(spill & gaps).bit_count()
                + .76*((holes | spill) & edge).bit_count() + 6.5*risk.bit_count()
                + 139*missing + 1.2*cost - 24*curves)

    # Search front to back. Ink hidden by a higher paper is free, while
    # a white cutter covering useful forehead detail is irreversible.
    initial = score(0, 0, 0, 0)
    best = (initial, 0, 0, 0, 0, 0, 0, ())
    beam = [best]
    for _ in range(9):
        choices = {}
        for _, used, covered, paint, risk, cost, curves, order in beam:
            for k, (slot, group, cover, ink, flags) in enumerate(pool):
                n = cost + len(group)
                if slot & used or n > room:
                    continue
                fresh = ink & ~covered
                if not fresh:
                    continue
                colored = paint | fresh
                hidden = covered | cover
                bad = risk | (flags & ~covered)
                rounded = curves + int(len(group) > 2)
                loss = score(colored, bad, n, rounded)
                priority = loss + .68*(hidden & desired & ~colored).bit_count()
                candidate = (priority, used | slot, hidden, colored, bad, n, rounded, (k,) + order)
                if loss < best[0]:
                    best = (loss,) + candidate[1:]
                key = hidden, colored
                if key not in choices or choices[key][0] > priority:
                    choices[key] = candidate
        beam = sorted(choices.values(), key=lambda a: a[0])[:25]
        if not beam:
            break
    return [p for k in best[-1] for p in pool[k][1]]


def family(lab):
    l, a, b = lab
    if a < 120 and b > 132:
        return ()
    if b < 117 and a <= 131:
        return (4, 16) if l > 154 else (16, 1)
    if b > 133 and b - 128 > (a-128)*.56:
        if l > 159:
            return (15, 8)
        if l > 96:
            return (8, 17) if b < 161 else (8,)
        return (17, 1)
    if a > 133:
        if b < 128:
            return (7, 16)
        return (6,) if l > 145 else (5, 1)
    return (21, 4) if l > 165 else (16, 1)


class Swatches:
    """A lookup of native swatches. Only asset ID and half-turn may change."""
    def __init__(self, renderer, limits):
        self.options, colours, textures = [], [], []
        for k in (1, 4, 5, 6, 7, 8, 15, 16, 17, 18, 21):
            key = background(k)
            mat = renderer.assets.get(key)
            if mat is None or mat.capacity is not None:
                continue
            thumb = cv2.resize(mat.rgba[:, :, :3], (288, 162), interpolation=cv2.INTER_AREA)
            lab = cv2.cvtColor(np.uint8(255*thumb), cv2.COLOR_RGB2LAB).astype(np.float32)
            gray = lab[:, :, 0].copy()
            detail = abs(gray - cv2.GaussianBlur(gray, (7, 7), 1.6))
            penalty = cv2.dilate(detail, np.ones((5, 5), np.uint8))
            for flip in (False, True):
                self.options.append((k, flip, limits.minimum(key)))
                colours.append(lab[::-1, ::-1] if flip else lab)
                textures.append(penalty[::-1, ::-1] if flip else penalty)
        self.maps = np.array(colours)
        self.noise = np.array(textures)

    def fit(self, p, xy, target, palette):
        sample = xy[::max(1, len(xy)//440)] - SIZE*np.array([p['x'], p['y']])
        alpha = np.deg2rad(-p['angle'])
        axis = np.array([np.cos(alpha), np.sin(alpha)])
        uv = sample @ np.array([axis, normal(axis)]).T * 288 / (p['width']*816) + [144, 81]
        x, y = np.clip(uv.astype(int), 0, [287, 161]).T
        colors = self.maps[:, y, x]
        mean = colors.mean(1)
        scatter = np.linalg.norm(colors.std(1)*[.51, 1, 1], axis=1)
        change = np.linalg.norm((mean-target)*[.62, 1.63, 1.41], axis=1)
        bad = self.noise[:, y, x]
        loss = change + 1.1*bad.mean(1) + .36*bad.max(1) + .6*scatter
        for i, (key, flip, floor) in enumerate(self.options):
            if key not in palette:
                loss[i] = np.inf
            elif key != palette[0]:
                loss[i] += 51. if key == 16 else 17.
            if key == 21 and (np.any(colors[i, :, 1] < 116.) or np.any(colors[i, :, 2] > 146.)):
                loss[i] += 120.
            if floor > p['width']:
                loss[i] = np.inf
            if key in (4, 5, 6, 7, 8) and bad[i].max() > 10:
                loss[i] += 100
        if not np.isfinite(loss).any():
            return
        ix = np.argmin(loss)
        ink, flip, _ = self.options[ix]
        return dict(p, asset_key=background(ink), angle=p['angle'] + 180*flip), mean[ix]


def shade(layers, read, cloth, h, gap, renderer, limits):
    index = rb._visible_panels(renderer, layers, cloth)
    sw = Swatches(renderer, limits)
    palette = family(read.colour)
    # The only flat mauve and chestnut sheets are too saturated for a
    # muted crown. Compare a colour-only pass with two depths of shadow.
    l, a, b = read.colour
    ash = (palette[0] == 7 and a <= 144 and b >= 118 and l > 115 and
           any(i == 18 for i, _, _ in sw.options))
    mix = not ash and palette in ((7, 16), (8, 17))
    choices = []
    for k, p in enumerate(layers):
        if p['asset_key'] == background(3):
            choices.append((p, 0, None, None))
            continue
        yy, xx = np.where(index == k)
        if not len(yy):
            continue
        xy = np.column_stack([xx, yy]) + .5
        uv = (xy-h.center) @ h.axes.T * (100./gap)
        x, y = np.clip(np.int32(uv + [220, 175]), 0, [439, 389]).T
        measured = read.lab[y, x]
        keep = read.valid[y, x] & (np.linalg.norm((measured-read.colour)*[.56, 1.3, 1.4], axis=1) < 34.)
        target = read.colour.copy()
        if keep.sum() > .18 * len(x):
            target += .69 * (np.median(measured[keep], axis=0) - target)
        tone = p.get('tone', -6)
        target[0] += tone - (28 if tone == -30 else 0)
        base = palette
        if ash:
            # Keep the hue on bangs and a thin temple stripe. The full
            # purple gradient is too bright for a low-chroma crown.
            base = (7,) if p['component_role'] == 'fringe' or tone == -30 else (18,)
        elif mix or (p['component_role'] == 'fringe' and palette[0] in (15, 21)):
            base = palette[:1]
        chosen = sw.fit(p, xy, target, base)
        if chosen is None:
            return []
        other = None
        if mix and tone in (-30, 11):
            other = sw.fit(p, xy, target, palette[1:])
        choices.append((p, len(x), chosen, other))

    # Both temples choose the same shadow depth. Judge the visible result
    # by area, not by how many sheets happened to survive the cutters.
    def score(shadow):
        colours, weights = [], []
        for p, area, base, other in choices:
            if area:
                choice = other if other and p.get('tone') in shadow else base
                colours.append(choice[1])
                weights.append(area)
        if not weights:
            return 0.
        mean = np.average(colours, axis=0, weights=weights)
        distance = np.linalg.norm((mean-read.colour)*[.44, 1., 1.])
        local = np.linalg.norm((colours-read.colour)*[.44, 1., 1.], axis=1)
        return distance + .24*np.average(local, weights=weights)

    shadow = min(((), (-30,), (11,), (-30, 11)), key=score) if mix else ()
    result = []
    for p, area, base, other in choices:
        if area:
            choice = other if other and p.get('tone') in shadow else base
            p = choice[0]
            p.pop('tone', None)
        result.append(p)
    return result


def _crossing(paper, a, along, span, field, gap, ink, light):
    """Carry an existing lock across the actual shoulder, tapering inside the jacket."""
    across = np.sign(along[0])
    down = across*normal(along)
    samples = a+np.arange(int(span))[:, None]*along-2.*down
    x, y = np.floor(samples).astype(int).T
    if x.min() < 0 or y.min() < 0 or x.max() >= 816 or y.max() >= 459:
        return []
    hair = field[y, x]
    overlap = np.flatnonzero(hair)
    thickness = min((.101 if light else .116)*gap, len(overlap)-2.)
    if thickness < max(7., gap*.065):
        return []
    # On a dark blazer the inner paper is trimmed by the lapels. A light
    # blazer needs a new outer shoulder line ending at the old sleeve cap.
    length = max(paper.minimum(ink), gap*(.713 if light else .785))
    if light:
        end = min(overlap[0]+.023*gap, span-thickness-.5625*length)
        width = (span-end-thickness+.25)/.5625
        if end < .29*gap or width > 1.13*gap or width < paper.minimum(3):
            return []
        start = end+thickness
        normal_out = along
    else:
        end = min(overlap[0]+.249*gap, span-1.5, overlap[-1])
        if end < .598*gap or end < thickness+.5625*(length+3.):
            return []
        start = end-thickness
        width = length+2.
        normal_out = -along
    lo, hi = sorted((int(end), int(start)))
    if not hair[lo:hi].all():
        return []
    root = a+end*along-.34*down
    edge = root+thickness*normal_out
    bend = edge+gap*.165*down
    point = root+down*(length-.06*gap)
    axis = unit(point-bend)
    side = -across if light else across
    role = 'shoulder_lock'
    layers = [paper.corner(ink, root, down, normal_out, length, role, flip=ink in (15, 16, 17, 21)),
              paper.corner(1, edge, down, normal_out, width, role)]
    if light:
        layers.append(paper.corner(3, edge+3.*down, down, normal_out, width, role))
    layers.append(paper.corner(3 if light else 1, bend, axis, side*normal(axis),
                               np.linalg.norm(point-bend)+4., role))
    return layers if all(layers) else []


def _drape(paper, sides, clothes, read, renderer, garment, shapes, gap, room):
    """Trade secondary pleats for a front lock. Keep the gesture and bow intact."""
    light = garment.light and garment.accent == 'tie'
    ink = family(read.colour)[0]
    if garment.item or not (light or garment.accent == 'bow' and not garment.light_front):
        return clothes, 0
    # A black lock vanishes against a dark jacket. The narrow margin
    # on the silver courtyard card exposes grass at this scale.
    if ink in (1, 17, 21):
        return clothes, 0
    index = rb._visible_panels(renderer, sides, [])
    field = np.array([p['asset_key'] != background(3) for p in sides]+[False])[index]
    added = []
    seen = set()
    for p in clothes:
        if p['component_role'] != 'shoulder' or p['asset_key'] != background(1):
            continue
        mid, t, _ = rb._paper_edge(p)
        t = t if t[1] >= 0 else -t
        side = int(np.sign(t[0]))
        if shapes[side][1] < 1.4 or side in seen:
            continue
        seen.add(side)
        if ((garment.hands and garment.hands[0][0]*side > 0)
                or (garment.free_hand and garment.free_hand[0]*side > 0)):
            continue
        span = p['width']*816
        tip = _crossing(paper, mid-.5*span*t, t, span, field, gap, ink, light)
        if not tip or len(tip) > room:
            continue
        added += tip
        room -= len(tip)
    if not added:
        return clothes, 0
    if light:
        return clothes+added, len(added)
    wardrobe = [p for p in clothes if p['component_role'] != 'pleat']
    pos = next((j for j, p in enumerate(wardrobe) if p['component_role']=='lapel'), len(wardrobe))
    return wardrobe[:pos]+added+wardrobe[pos:], len(added)


def _side_panels(paper, h, gap, read, guard, budget, renderer, shapes):
    sides = []
    for side in (-1, 1):
        stack = side_stack(paper, h, gap, side, read, guard, shapes[side], renderer,
                           compact=budget < 33)
        if not stack or not rb.avoids(stack, guard, renderer):
            return []
        for p, tone in zip((q for q in stack if q['asset_key'] != background(3)), [-18, 6, -30, 11, -8]):
            p['tone'] = tone
        sides.extend(stack)
    return sides


def _panels(image, frame, geometry, garment, pivot, renderer, sizes):
    read = sample_crown(image, geometry)
    limits = SizeLimits(renderer.assets, sizes)
    paper = Paper(limits)
    if read is None or not family(read.colour) or not all(ub._unlimited(paper, background(i))
                               for i in (1, 3, 5, family(read.colour)[0])):
        return
    head = dt.head_at(frame, geometry, frame['scale'], pivot)
    gap = geometry[3] * frame['scale']
    core = dt.bare(frame['layers'])
    jaw = ub._jaw(core, renderer)
    canvas = renderer.render(core)
    guard = hair_guard(head, gap, canvas)
    # A pair of temples plus three locks must fit even on a busy gesture.
    reserve = 25 if garment.item or garment.accent == 'band' else 29
    body = ub.body_layers(paper, head, gap, jaw, garment, budget=200-len(core)-reserve)
    if not body:
        return
    shapes = {s: extent(read, head, gap, s) for s in (-1, 1)}
    # On the long side let a lock continue behind the shirt. On the short
    # side let the neck trim any surplus paper at the temple.
    neck, clothes = [], []
    for p in body:
        if p['component_role'] == 'neck':
            side = 1 if p['x']*816 > head.center[0] else -1
            if shapes[side][1] >= 1.4:
                neck.append(p)
                continue
        clothes.append(p)
    line = guard
    if neck:
        neck_ink = renderer.render(neck).min(2) < .63
        line = guard | cv2.dilate(np.uint8(neck_ink), np.ones((3, 3), np.uint8))
    budget = 200-len(core)-len(body)
    sides = _side_panels(paper, head, gap, read, line, budget, renderer, shapes)
    if not sides:
        return
    room = budget-len(sides)
    # Reserve room for at least three tapered fringe groups.
    blocks = sum(p['component_role'] == 'pleat' for p in clothes)
    revised, extra = _drape(paper, sides, clothes, read, renderer, garment, shapes, gap, room+blocks-9)
    room += len(clothes)-len(revised)
    clothes = revised
    fringe = fit_fringe(paper, renderer, head, gap, read, line, sides, room)
    if not fringe:
        return
    locks = shade(fringe+sides, read, clothes, head, gap, renderer, limits)
    if not locks:
        return

    # Keep both eye sockets and all visible ink, including the jaw and mouth.
    protected = (canvas.min(2) < .63) | jaw | (guard.astype(bool) & ub._protected(head, gap, jaw))
    before = canvas[protected]
    layers = [dict(p, z=i) for i, p in enumerate(core)]
    for prefix, group in (('NECK', neck), ('LOCK', locks), ('BUST', clothes)):
        for i, p in enumerate(group):
            layer = dict(p, uid=f'{prefix}_{i}', z=len(layers))
            layers.append(layer)
            renderer.paint(canvas, layer)
    if not np.array_equal(canvas[protected], before):
        return
    dt.validate_layers(layers, renderer, limits)
    pixels = np.uint8(np.clip(canvas[:, :, ::-1] * 255, 0, 255))
    return dict(frame, layers=layers, sha=hashlib.sha256(pixels.tobytes()).hexdigest(),
                body_layers=len(neck)+len(clothes)-extra, hair_layers=len(locks)+extra, hair_mode='panels')


def still_bust(image, frame, geometry, garment, pivot, renderer, sizes):
    """Use whole coloured sheets where possible. Keep the letter route intact."""
    args = frame, geometry, garment, pivot, renderer, sizes
    portrait = _panels(image, *args)
    if portrait is not None:
        return portrait
    words = ub.still_bust(*args)
    if words is not None:
        return dict(words, hair_mode='words', hair_layers=len(ub._hair(words)))
