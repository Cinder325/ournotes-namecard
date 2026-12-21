"""R00/R09/R10. Fit whole native backgrounds to sloping hems on a dialogue card.

Intersections are only used to find placements. All overlap, including the
ruled-paper cuts, has to be reproduced by the renderer with real layers.
"""
import cv2
import numpy as np


SIZE = np.array([816., 459.])
VIEW = np.float32([[0, 0], [816, 0], [816, 459], [0, 459]])
ASPECT = 9 / 16


def background(index):
    return f'intl:MasterBackground:{index}:zh-Hans'


def unit(v):
    return v / np.linalg.norm(v)


def normal(v):
    return np.array([-v[1], v[0]])


def pose(key, center, axis, width, role):
    return dict(asset_key=key, x=center[0]/816, y=center[1]/459,
                angle=-np.degrees(np.arctan2(axis[1], axis[0])),
                width=width/816, component_role=role)


def sheet_quad(p):
    axis = -np.radians(p['angle'])
    half = np.array([np.cos(axis),np.sin(axis)])*p['width']*408
    across = normal(half)*.5625
    center = np.array([p['x'],p['y']])*SIZE
    return center + np.array([-half-across, half-across, half+across, across-half])


def avoids(layers, guard, renderer):
    """Test actual sticker footprints instead of source-colour similarity."""
    for p in layers:
        if renderer.assets[p['asset_key']].kind == 'background':
            quad = np.int32(sheet_quad(p))
            a,b = np.clip(quad.min(0),0,[815,458])
            z,w = np.clip(quad.max(0)+1,1,[816,459])
            local = guard[b:w,a:z]
            if local.any():
                mask = np.zeros_like(local)
                cv2.fillConvexPoly(mask, quad-[a,b], 1)
                if (mask & local).any():
                    return False
        else:
            (a,b,z,w),rgba=renderer.raster(p)
            if (guard[b:w,a:z] & (rgba[:,:,3]>0)).any():
                return False
    return True


def _clip(poly, point, n):
    """Convex polygon inside the half-space (x-point).n >= 0."""
    out = []
    heights = (poly-point) @ n
    for i, p in enumerate(poly):
        if (heights[i-1] < 0) != (heights[i] < 0):
            t = heights[i-1] / (heights[i-1]-heights[i])
            out.append(poly[i-1]+t*(p-poly[i-1]))
        if heights[i] >= 0:
            out.append(p)
    return np.array(out).reshape(-1, 2)


class Paper:
    def __init__(self, limits):
        self.limits = limits

    def minimum(self, ink):
        return self.limits.minimum(background(ink))*816 + .05

    def corner(self, ink, p, axis, n, length, role, flip=False):
        width = max(self.minimum(ink), length)
        center = p + .5*width*(axis+ASPECT*n)
        if width > 816 or (center < 0).any() or (center > SIZE).any():
            return None
        return pose(background(ink), center, normal(n)*(1 if flip else -1), width, role)

    def _edge(self, ink, p, axis, n, low, high, depth, role, minimum=0., *, toward_root=False):
        """Fit an interval of a leading edge and its required overlap depth.

        The whole centre must be reachable. Slide the unused part of a sheet
        along its edge before giving up on a clipped placement.
        """
        width = max(high-low, depth/ASPECT, self.minimum(ink), minimum)
        if width > 816:
            return None
        mid = p + n*(.5*width*ASPECT)
        left, right = high-width/2, low+width/2
        for i, v in enumerate(axis):
            if abs(v) > 1e-6:
                lo, hi = sorted([(.05-mid[i])/v, (SIZE[i]-.05-mid[i])/v])
                left, right = max(left, lo), min(right, hi)
        if left > right+1.e-6:
            return None
        # On a fringe cutter the spare length belongs above the tip. Keeping
        # it centred can erase the brow when the head rolls towards the rim.
        offset = right if toward_root else np.clip((low+high)/2, left, right)
        center = mid + axis*offset
        if (center < 0).any() or (center > SIZE).any():
            return None
        return pose(background(ink), center, -normal(n), width, role)

    def taper(self, root, tip, ink, thickness, role='fringe'):
        """Two sheets taper to a common end. Keep the far corner above the eyes."""
        axis = unit(tip-root)
        side = -1 if axis[0] > 0 else 1
        n = side*normal(axis)
        length = np.linalg.norm(tip-root)
        if root[1] < -2 and axis[1] > 0:
            cropped = (-2-root[1])/axis[1]
            thickness *= (length-cropped)/length
            length -= cropped
            root = tip-length*axis
        if length < 16 or thickness < 2:
            return None
        width = max(length, self.minimum(ink))
        first = self._edge(ink, root, axis, n, length-width, length, 0., role)
        if not first:
            return None
        # Cover all discarded ink, including what the minimum size forces
        # behind the root. The tip remains a corner even on short strokes.
        far = tip-axis*width
        across = n*(width*ASPECT)
        quad = np.float32([far, tip, tip+across, far+across])
        area, poly = cv2.intersectConvexConvex(VIEW, quad)
        if area < 1:
            return None
        start = root + n*thickness
        tangent = unit(tip-start)
        inward = normal(tangent)*side
        span = poly.reshape(-1, 2)-start
        lo, hi = (span@tangent).min()-.8, (span@tangent).max()+.8
        cover = self._edge(3, start, tangent, inward, min(lo, hi-self.minimum(3)),
                           hi, (span@inward).max()+.8, role)
        return [first, cover] if cover else None

    def bent_taper(self, tip, axes, sign, ink, slope, thickness, turn, length, bias):
        """Make the short edge end exactly at the bend, then turn the root.

        A full-length leading edge tends to project past the bend and flatten
        the curve. Clip the union of the two sheets with one shared cutter.
        """
        def tangent(m):
            direction = unit(np.array([-sign * m, -1.]) @ axes)
            return direction, sign * normal(direction)

        d, n = tangent(slope + .65 * turn + .45 * thickness)
        length = max(self.minimum(ink) * ASPECT, length)
        center = tip + .5 * length * (d + n / ASPECT)
        if d[1] > -.1 or (center < 0.).any() or (center > SIZE).any():
            return None
        first = pose(background(ink), center, n, length / ASPECT, 'fringe')
        bend = tip + length * d
        d, n = tangent(slope - .52 * turn + .48 * thickness)
        if d[1] > -.1 or bend[1] < 5:
            return None
        width = max(self.minimum(ink), (bend[1] + 2.) / -d[1])
        second = self.corner(ink, bend - .4 * d, d, n, width + .4, 'fringe')
        if not second:
            # At the top of the card the long edge can put the centre
            # outside the editor. Put the short edge on the same tangent.
            span = (bend[1] + 2.4) / -d[1]
            width = max(self.minimum(ink), span / ASPECT + .6)
            center = bend - .4*d + .5*width*(n + ASPECT*d)
            if width <= SIZE[0] and (center >= 0.).all() and (center <= SIZE).all():
                second = pose(background(ink), center, n, width, 'fringe')
            else:
                second = self._edge(ink, bend, d, n, -.4, span, 2., 'fringe', toward_root=True)
        if not second:
            return None

        t, inward = tangent(slope - bias * thickness)
        if t[1] > -.1:
            return None
        corners = []
        for panel in (first, second):
            area, polygon = cv2.intersectConvexConvex(VIEW, np.float32(sheet_quad(panel)))
            if area < 1.:
                return None
            corners.extend(polygon.reshape(-1, 2))
        hull = cv2.convexHull(np.float32(corners)).reshape(-1, 2)
        discard = _clip(hull, tip, inward) - tip
        if len(discard) < 3:
            return None
        along = discard @ t
        cover = self._edge(3, tip, t, inward, along.min() - .61, along.max() + .61,
                           (discard @ inward).max() + .61, 'fringe', toward_root=True)
        return [first, second, cover] if cover else None

    def curl(self, tip, axes, sign, ink, inside, outside, role='fringe', *, stretch=1.):
        """Fit the two boundaries of a bent lock with whole native sheets.

        Each path starts at the same point and has increasing slopes. Its
        silhouette is the envelope of the tangent planes. The cutters trim
        only the overhang of the ink still visible after earlier cuts.
        """
        pos = tip
        corners, layers = [], []
        for drop, slope in inside:
            d = unit(np.array([-sign*slope,-1.]) @ axes)
            n = sign*normal(d)
            if d[1] >= 0:
                return None
            # On a rolled head, meet the temple instead of extending a
            # nearly horizontal stroke all the way to the top of the card.
            length = min(174., (pos[1]+1)/-d[1], (drop+6)*np.hypot(1,slope))
            if length < 7:
                break
            if stretch > 1.:
                # Slide the unused ink along the tangent. Compute actual
                # cutters from its new footprint, including the larger tail.
                minimum = max(length, self.minimum(ink)) * stretch
                sheet = self._edge(ink, pos, d, n, -.2, length, .8, role, minimum)
            else:
                sheet = self.corner(ink,pos,d,n,length,role)
                if not sheet:
                    sheet = self._edge(ink,pos,d,n,-7.,length,0.,role)
            if not sheet:
                return None
            center = SIZE*np.array([sheet['x'],sheet['y']])
            along = sheet['width']*SIZE[0]*d/2
            across = sheet['width']*SIZE[0]*ASPECT*n/2
            quad = center+np.array([-along-across,along-across,along+across,across-along])
            area, clipped = cv2.intersectConvexConvex(VIEW, np.float32(quad))
            if area <= .5:
                return None
            corners.extend(clipped.reshape(-1,2))
            layers.append(sheet)
            pos = pos+drop*np.hypot(1,slope)*d
        if not layers:
            return None
        pos = tip
        hull = cv2.convexHull(np.float32(corners)).reshape(-1,2)
        cuts = []
        for drop,slope in outside:
            d = unit(np.array([-sign*slope,-1.]) @ axes)
            n = sign*normal(d)
            excess = _clip(hull,pos,n)
            if len(excess)<3:
                break
            span = excess-pos
            depth = (span@n).max()
            if depth > .6:
                lo,hi = (span@d).min()-.5, (span@d).max()+.5
                cover = self._edge(3,pos,d,n,lo,max(hi,lo+self.minimum(3)),depth+.8,role)
                if not cover:
                    return None
                cuts.append(cover)
            if pos[1]<drop+9 or len(layers)<2:
                break
            hull = _clip(hull,pos,-n)
            pos = pos+drop*np.hypot(1,slope)*d
        return layers+cuts if cuts else None

    def _pink_margin(self, a, t, n, lo, hi, depth, role, preferred):
        """Stay on the unprinted long edge even when the centre hits the frame."""
        # R09/R10. On background 6 the lettering starts around 28% of
        # the short side. Reserve a little more than a source texel.
        lower = depth / .155
        if lower >= preferred:
            return None

        def place(width):
            return self._edge(6, a, t, n, lo, hi, depth + 1.25, role, width)

        layer = place(lower)
        if layer is None:
            return None
        # Feasible centre/size pairs lie in a convex set. Keep the widest
        # reachable sheet to avoid a colour jump during a pan.
        while preferred - lower > .5:
            mid = .5 * (preferred + lower)
            candidate = place(mid)
            if candidate is None:
                preferred = mid
            else:
                layer, lower = candidate, mid
        return layer

    def sweep(self, edges, *, locks=()):
        """Lay a stack of sloping sheets, sized by their visible envelopes.

        Each (origin, tangent, outward normal, ink) covers the exterior of a
        boundary. Successive cuts can cross, creating a kink at the temple.
        """
        result = []
        for i, (a, t, n, ink) in enumerate(edges):
            role = 'shoulder_lock' if i in locks else 'side_hair'
            region = _clip(VIEW, a, n)
            for p, _, d, _ in edges[i+1:]:
                region = _clip(region, p, -d)
            if len(region) < 3:
                continue
            span = region-a
            lo, hi = (span@t).min()-1.25, (span@t).max()+1.25
            depth = (span@n).max()+1.25
            # Keep the dark/light gradient at the edge of the native sheet.
            minimum = min(700., (11.9 if ink == 17 else 10.)*depth) if ink in (5,6,17) else 0.
            # Background 5 has pale print starting about .237 of its
            # height (.133 of its width) from this edge. Try the wider
            # unprinted margin without moving the visible tangent.
            layer = None
            if ink == 5 and depth > minimum*.131:
                layer = self._edge(ink, a, t, n, lo, hi, depth, role, min(816., depth/.131))
            if layer is None:
                layer = self._edge(ink, a, t, n, lo, hi, depth, role, minimum)
            if layer is None and ink == 6:
                layer = self._pink_margin(a, t, n, lo, hi, depth - 1.25, role, minimum)
            if layer:
                result.append(layer)
                continue
            # At the card margin the single centre can be out of bounds.
            # Use a small number of overlapping segments near the margin.
            for count in (2, 3, 4):
                pieces = []
                cuts = np.linspace(lo, hi, count+1)
                for start, stop in zip(cuts, cuts[1:]):
                    part = _clip(_clip(region, a+t*start, t), a+t*stop, -t)
                    if len(part) < 3:
                        break
                    width = ((part-a)@n).max()+1.25
                    layer = self._edge(ink, a, t, n, start-.8, stop+.8, width, role)
                    if not layer:
                        break
                    pieces.append(layer)
                else:
                    result.extend(pieces)
                    break
            else:
                return None
        for p in result:
            if p['asset_key'] == background(17):
                p['angle'] = p['angle']%360 - 180
        return result


# R00/R09/R10. Use the short, logo-free edge of the wine-red background as a
# continuous shadow. All cutting, including the outer highlight, is native.
def _visible_panels(renderer, panels, shirt):
    """Topmost sheet at each pixel, including the sleeve in front of the hair."""
    labels = np.full((459, 816), -1, np.int16)
    for i, p in enumerate(panels + shirt):
        patch = renderer.raster(p)
        if patch is not None:
            (x, y, z, w), rgba = patch
            labels[y:w, x:z][rgba[:, :, 3] > .5] = i
    return labels


def hidden_by(renderer, layer, foreground):
    """A cut can be borrowed from another lock only under fully opaque ink."""
    patch = renderer.raster(layer)
    if patch is None:
        return True
    (x, y, z, w), rgba = patch
    exposed = np.zeros((renderer.height, renderer.width), bool)
    exposed[y:w, x:z] = rgba[:, :, 3] > 0
    for p in foreground:
        cover = renderer.raster(p)
        if cover is None:
            continue
        (a, b, c, d), ink = cover
        if a >= z or b >= w or x >= c or y >= d:
            continue
        exposed[b:d, a:c] &= ink[:, :, 3] < 1.
        if not exposed[y:w, x:z].any():
            return True
    return not exposed[y:w, x:z].any()


def _paper_edge(p):
    theta = -np.deg2rad(p['angle'])
    t = np.array([np.cos(theta), np.sin(theta)])
    n = normal(t)
    origin = SIZE * [p['x'], p['y']] - .5 * ASPECT * SIZE[0] * p['width'] * n
    return origin, t, n


def _reach(origin, direction):
    """Interval of centres reachable along an edge inside the card."""
    lo, hi = -np.inf, np.inf
    for x, u, limit in zip(origin, direction, SIZE):
        if abs(u) < 1.e-8:
            if x < .2 or x > limit - .2:
                return 1., -1.
        else:
            a, b = sorted(((.2 - x) / u, (limit - .2 - x) / u))
            lo, hi = max(lo, a), min(hi, b)
    return lo, hi


def _rose_underlay(p, xy, minimum):
    # Use the brighter part of the short edge behind the chin. If it cannot
    # span the exposed triangle, retain the entire original backing.
    o, t, n = _paper_edge(p)
    along = (xy - o) @ (-t)
    first, last = along.min(), along.max()
    depth = np.max((xy - o) @ n)
    for w in range(540, max(170, int(minimum)), -4):
        extent = ASPECT * w
        if last - first + 3 > extent or depth > .135 * w:
            break
        mid = o + n * w * .5
        lo, hi = _reach(mid, -t)
        lo = max(lo, last + 1.4 - extent * .5)
        hi = min(hi, first - 1.4 + extent * .5)
        if lo <= hi:
            at = .5 * (first + last) - .14 * extent
            return pose(background(5), mid - t * np.clip(at, lo, hi), n, w, p['component_role'])
    return p


def _shadow_edge(p, xy, head, flare):
    # Keep a taper of the original pink in front of the sleeve. Measure all
    # positions relative to the moving eyes, including the panel seams.
    o, t, n = _paper_edge(p)
    side = np.sign(n[0])
    down = -side * t
    if down[1] < .65:
        return None
    start = o + down * ((head.center - o) @ down - 168.)
    d = unit(SIZE[1] * down + flare * n)
    across = -side * normal(d)
    ref = start + d * ((head.center - start) @ d)
    depth = (xy - ref) @ across
    sel = depth > 0.
    if np.count_nonzero(sel) < 120:
        return None
    return ref, d, across, (xy[sel] - ref) @ d, depth[sel]


# Adjacent gradients meet at similar luminance at this pitch on background 5.
_ROSE_STEP = .711 * ASPECT


def _shared_strips(edges, minimum):
    """One size, offset and overlap for the whole shot, including blinks."""
    extents = [(o, d, n, a.min(), a.max()) for o, d, n, a, _ in edges]
    for count in (3, 4):
        for width in range(448, max(222, int(minimum)), -2):
            half = .49 * ASPECT * width
            travel = _ROSE_STEP * width * (count - 1)
            lo, hi = -np.inf, np.inf
            for origin, d, n, first, last in extents:
                a, b = _reach(origin + .5 * width * n, d)
                lo = max(lo, a, last + 1. - half - travel)
                hi = min(hi, b - travel, first - 1. + half)
                if lo > hi:
                    break
            else:
                return count, width, .5 * (lo + hi)
    return None


def shade_locks(paper, renderer, rows, heads, side, shade):
    """Plan only the dimmer curtain of a backlit, light-haired portrait."""
    edges, slots = [], []
    for (base, panels, shirt), head in zip(rows, heads, strict=True):
        idx = [i for i, p in enumerate(panels)
               if p['component_role'] == 'shoulder_lock' and p['asset_key'] == background(6)
               and side * _paper_edge(p)[2][0] > .45]
        if len(idx) != 1:
            return None
        j = idx[0]
        labels = _visible_panels(renderer, panels, shirt)
        changed = panels.copy()
        edge = None
        for i, p in enumerate(panels[:j + 1]):
            if i != j and (p['asset_key'] != background(5) or side * _paper_edge(p)[2][0] < .45):
                continue
            y, x = np.nonzero(labels == i)
            if not len(x):
                continue
            xy = np.c_[x + .5, y + .5]
            if i == j:
                edge = _shadow_edge(p, xy, head, 26. - 10. * min(shade, 1.))
            else:
                changed[i] = _rose_underlay(p, xy, paper.minimum(5))
        if edge is None:
            return None
        edges.append(edge)
        slots.append((base, changed, shirt, j))
    fit = _shared_strips(edges, paper.minimum(5))
    if fit is None:
        return None
    count, width, start = fit
    # The design starts at about 14% of the native width. Leave a margin.
    limit = width * .134
    result = []
    for (base, panels, shirt, j), (o, d, n, along, depth) in zip(slots, edges, strict=True):
        strips = [pose(background(5), o + .5 * width * n + (start + k * _ROSE_STEP * width) * d,
                       n, width, 'shadow_hair') for k in reversed(range(count))]
        risk = depth >= limit - .8
        if risk.any():
            spill = depth.max() - limit + 1.
            cover = paper._edge(6, o + n * limit, d, n, along[risk].min() - 2.,
                                along[risk].max() + 2., spill, 'rim_light', 8.5 * spill)
            if cover is None:
                return None
            strips.append(cover)
        panels[j + 1:j + 1] = strips
        result.append((base, panels, shirt))
    return result


def _temple_taper(panel, xy, fraction, reach):
    """Sweep a second, narrower wine-to-rose strip down from the part."""
    o, t, n = _paper_edge(panel)
    t = t if t[1] > 0 else -t
    if t[1] < .65:
        return None
    crown = o - t * o[1] / t[1]
    side = np.sign(n[0])
    # The visible temple is typically a triangle narrowing above the jaw.
    extent = ((xy - crown) @ t).max()
    depth = ((xy - crown) @ n).max()
    if extent < 75. or depth < 32.:
        return None
    start = crown + fraction * depth * n
    start -= t * start[1] / t[1]
    d = unit(crown + reach * extent * t - start)
    across = -side * normal(d)
    inset = (xy - start) @ across
    pts = xy[inset > 0]
    if len(pts) < 150:
        return None
    along = (pts - start) @ d
    return start, d, across, along.min(), along.max(), inset.max()


def _crown_fit(tapers, minimum):
    # All tips must remain within their original sloping panel. One common
    # exposure avoids a colour jump when the face moves in the shot.
    low = max(minimum, max((row[-1] + 1.) / .134 for row in tapers))
    for width in range(468, int(low), -4):
        half = .49 * ASPECT * width
        lo, hi = -np.inf, np.inf
        for start, d, n, first, last, _ in tapers:
            a, b = _reach(start + .5 * width * n, d)
            lo, hi = max(lo, a, last + 1. - half), min(hi, b, first - 1. + half)
            if lo > hi:
                break
        else:
            offset = np.clip(.5 * (lo + hi) - np.sign(tapers[0][2][0]) * .042 * width, lo, hi)
            return [pose(background(5), start + .5 * width * n + offset * d, n, width, 'temple_shade')
                    for start, d, n, _, _, _ in tapers]


def shade_crown(paper, renderer, rows, side, shade):
    inputs = []
    for _, panels, shirt in rows:
        idx = next((i for i, p in enumerate(panels) if p['component_role'] == 'side_hair'
                    and p['asset_key'] == background(6) and side * _paper_edge(p)[2][0] > .45), None)
        if idx is None:
            return None
        y, x = np.nonzero(_visible_panels(renderer, panels[idx:], shirt) == 0)
        if not len(x):
            return None
        inputs.append((idx, panels[idx], np.c_[x+.5, y+.5]))
    for extra in (0., .06, .12):
        fraction = .70 - .215 * min(shade, 1.) + extra
        for reach in (1.45, 1.78):
            tapers = [_temple_taper(p, pts, fraction, reach) for _, p, pts in inputs]
            if not all(tapers):
                continue
            overlays = _crown_fit(tapers, paper.minimum(5))
            if overlays:
                result = []
                for (base, panels, shirt), (i, _, _), strip in zip(rows, inputs, overlays, strict=True):
                    result.append((base, panels[:i+1] + [strip] + panels[i+1:], shirt))
                return result
    return None


def _warm_tip(p, tilt, inset, shift):
    origin, t, n = _paper_edge(p)
    width = p['width'] * 816
    sign = 1 if t[1] > 0 else -1
    tip = origin + sign * t * (width / 2 - inset) + shift * n
    axis = unit(t - sign * tilt * n)
    center = tip + (ASPECT * normal(axis) - sign * axis) * (width / 2)
    if (center < 0).any() or (center > SIZE).any():
        return None
    return pose(background(1), center, axis, width, 'fringe')


def _warm_edge(parts, k, renderer, guard, choice):
    p = parts[k]
    ink = _warm_tip(p, *choice)
    if not ink or not avoids([ink], guard, renderer):
        return None
    # Position of the old pigment and the later white cuts. The inset
    # black sheet may not produce any new ink beyond the original lock.
    prior = _visible_panels(renderer, parts[k:], [])
    cover = _visible_panels(renderer, [ink], []) == 0
    if (cover & (prior < 0)).any():
        return None
    y, x = np.nonzero((prior == 0) & ~cover)
    if len(x) < 140:
        return None
    o, _, n = _paper_edge(p)
    if ((np.c_[x + .5, y + .5] - o) @ n).max() > .17 * p['width'] * 459:
        return None
    under = dict(p, asset_key=background(5), component_role='hair_glint')
    return parts[:k] + [under, ink] + parts[k+1:]


def warm_locks(groups, paper, renderer, masks, budget):
    """Use the spare sheets for a narrow, unprinted tone along the black locks."""
    result = []
    for group in groups:
        result.append(group)
        indices = [i for i, p in enumerate(group[0]) if p['asset_key'] == background(1)]
        if budget <= 0 or not indices:
            continue
        k = max(indices, key=lambda i: group[0][i]['width'])
        if any(g[k]['asset_key'] != background(1) or g[k]['width'] * 816 < paper.minimum(5)
               for g in group):
            continue
        for choice in ((.09, 1.35, 0.), (0., 0., 5.5), (0., 0., 3.)):
            batch = []
            for parts, guard in zip(group, masks, strict=True):
                changed = _warm_edge(parts, k, renderer, guard, choice)
                if not changed:
                    break
                batch.append(changed)
            else:
                result[-1] = batch
                budget -= 1
                break
    return result
