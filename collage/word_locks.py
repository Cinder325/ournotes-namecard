"""R00/R09/R35/R42/R44. Whole printed locks for an offline dialogue performance.

One part and one set of guides per hair reference. A stroke is fitted to all
linked cuts before it is accepted, including poses during a partial blink.
"""
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import hashlib

import cv2
import numpy as np

from .dialogue_identity import (
    bare, face_guard, hair_heads, linked_shots, performance_cuts, read_style,
    render8, supports_length, validate_layers,
)
from .limits import SizeLimits
from .portrait_fringe import contour_seeds
from .portrait_ribbons import SIZE


def _stamp(number):
    return f'intl:MasterStamp:{number}:zh-Hans'


@dataclass(frozen=True)
class _Stroke:
    key: str
    start: tuple
    end: tuple
    side: int
    depth: int


def _ink_height(asset):
    """Height of the coloured letters per unit of native stamp width."""
    rgba = asset.rgba
    ink = (rgba[:, :, 3] > .5) & (rgba[:, :, :3].min(2) < .8)
    rows = np.flatnonzero(ink.any(1))
    return (rows[-1]-rows[0]+1)/rgba.shape[1] if len(rows) else 0.


def _strand_path(path, overlap, ink_height, pull):
    """Soften the guide, then size the strokes by visible ink, not whitespace."""
    points = np.array(path, float)
    points[:, 0] -= pull*np.clip((points[:, 1]-56.)/220., 0., 1.)**2
    # R44, two Chaikin passes with both endpoints retained. No image warping.
    for _ in range(2):
        delta = np.diff(points, axis=0)
        a = points[:-1] + .25*delta
        b = points[:-1] + .75*delta
        points = np.vstack((points[0], np.stack((a, b), axis=1).reshape(-1, 2), points[-1]))
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    # Target about a fifth of the eye separation after accounting for the
    # extensions at the two ends. Keep the tail finer than the root.
    required = int(np.ceil(arc[-1]*(1.+1.6*overlap)*ink_height/(.20*202.)))
    segments = min(len(path)+1, max(len(path)-1, required))
    s = arc[-1]*np.linspace(0., 1., segments+1)**.94
    return np.column_stack([np.interp(s, arc, xy) for xy in points.T])


def _guides(style, temples, inks, ink_heights):
    """Emit the principal locks first, then finer strokes between them.

    All positions are relative to the eyes (202 px apart). Depth orders the
    printed strokes independently of the available layer budget.
    """
    body, shade = inks
    part = np.clip(style.part, -118., 118.)
    seeds = contour_seeds(style.field) if style.field is not None else []
    if len(seeds) < 3:
        seeds = [(x, style.line[x+205], np.sign(x-part), .42, .4)
                 for x in (-158, -92, -25, 35, 95, 158) if abs(x-part) > 23]

    def sides(key, path, depth, overlap):
        # Bend the roots towards the part. Adjacent words extend past each
        # node, so their printed areas overlap instead of meeting end to end.
        path = _strand_path(path, overlap, ink_heights[key], (.05+.06*style.shade)*202.)
        offsets, y = path.T
        sweep = part*np.clip((-y-15)/270., 0, 1)*.32
        paths = [np.column_stack((s*(temple+offsets)+sweep, y))
                 for s, temple in zip((-1, 1), temples)]
        if style.light and key == shade and shade != body:
            # Draw the underprint inward on the lit side so the dotted
            # end doesn't hang like an extra outline outside the hair.
            for s, guide in zip((-1, 1), paths):
                if s*style.light_side >= -.15:
                    guide[:, 0] -= s*(14.+6.*np.clip(y/200., -1., 1.))
        for i in range(len(path)-1):
            for s, guide in zip((-1, 1), paths):
                a, b = guide[i:i+2]
                extension = (b-a)*overlap
                # Let the cool underprint show through on the shaded side.
                dark = style.light and key == shade and s*style.light_side < -.15
                start, end = a-extension, b+extension*.6
                # Reverse neighbouring runs of the pink word. Its long dash
                # and exclamation mark can then overlap the next pair of
                # characters rather than hanging loose beside the cheek.
                if (style.light and key == body and
                        ((depth in (2, 4) and i in (0, len(path)-3)) or (depth == 3 and i == 2))):
                    start, end = end, start
                yield _Stroke(key, start, end, s, 5 if dark else depth)

    back = [(-55, -218), (27, -92), (45, 36), (34, 157), (44, 294)]
    # Stagger the two rows of punctuation instead of ending in a flat bar.
    front = [(-89, -211), (-6, -92), (12, 28), (-3, 144), (-9, 251) if style.light else (7, 294)]
    gloss = [(-39, -206), (34, -41), (7, 115), (42, 318)]
    wisp = [(-53, -134), (-13, 22), (-59, 138)]
    rim = [(29, -136), (68, 17), (49, 143), (60, 287)]
    yield from sides(shade, back, 0, .20)
    yield from sides(body, front, 3, .25)

    fringe = []
    for x, y, sign, slope, taper in seeds:
        # Approach the observed tip along two tangents, with punctuation
        # at the narrow end. The upper runs fan out on either side of the part.
        y = min(y, -24. if abs(x) < 36 else -54.)
        reach = min(.83*abs(x-part)+8., .55*abs(x-part)+27., 108.)
        bend = sign*min(reach*.81, 19.+slope*68)
        root = x-sign*reach
        spread = sign*(7+18*taper)
        fringe.append((
            _Stroke(shade, (root, -234), (x-bend*.35, y-27), 0, 1),
            _Stroke(body, (x-bend*.9, y-(118 if style.light else 127)), (x, y), 0, 7),
            _Stroke(body, (root-spread, -218), (x-spread*.8, y-39), 0, 5),
            _Stroke(body, (root+spread, -232), (x-bend*.18+spread, y-30), 0, 2),
            _Stroke(body, (x-bend*.86+spread, y-98), (x+spread*.73, y-18), 0, 6),
        ))
    roots, tips, lights, inner, ends = zip(*fringe)
    yield from roots
    yield from tips
    yield from sides(body, gloss, 4, .22)
    yield from sides(body, wisp, 6, .17)
    yield from lights
    yield from inner
    yield from sides(body, rim, 2, .20)
    yield from ends


def _project(stroke, heads, minimum):
    """Keep the same local segment throughout a cut, even at the canvas rim."""
    a, b = np.array([stroke.start, stroke.end], float)
    length = np.linalg.norm(b-a)
    direction = (b-a)/length
    centers, axes, lag, offsets = heads
    if stroke.side:
        # A three-quarter view widens just the nearer cheek. Move the
        # linked side guides together without changing the part or tips.
        dx = offsets[:, 0 if stroke.side < 0 else 1] * stroke.side
        centers = centers + dx[:, None]*axes[:, 0]
    # Intersect the possible centre intervals along the tangent for every
    # pose. Leave room for the full lag of a tail, none for a stationary root.
    # Moving only one end keeps the junction nearest the face in place.
    c = (a+b)*.5
    uv = centers + c@axes
    d = direction@axes
    margin = np.abs(lag) if c[1] > 10 else 0.
    low = .5+margin-uv
    high = SIZE-.5-margin-uv
    moving = np.abs(d) > 1.e-8
    if np.any(~moving & ((low > 0) | (high < 0))):
        return
    lo = np.max(np.where(d > 0, low, high)[moving]/d[moving])
    hi = np.min(np.where(d > 0, high, low)[moving]/d[moving])
    if lo > hi:
        return
    slide = np.clip(0., lo, hi)
    width = length-2*abs(slide)
    if width < minimum*.64 or minimum > SIZE[0]:
        return
    width = max(minimum, width)
    c += slide*direction
    t = np.clip((c[1]-10.)/264., 0., 1.)
    origin = centers + c@axes + lag*(t**1.8)
    tangent = direction@axes + lag*(direction[1]*1.8*t**.8/264.)
    if (origin < 0).any() or (origin > SIZE).any():
        return
    angles = -np.degrees(np.arctan2(tangent[:, 1], tangent[:, 0]))
    return [dict(asset_key=stroke.key, x=float(x), y=float(y), angle=float(angle),
                 width=float(width/816.), component_role='hair_tone',
                 purpose='whole_native_word_along_lock' if stroke.side else 'whole_native_word_at_fringe_tip')
            for (x, y), angle in zip(origin/SIZE, angles)]


def _print_fits(layer, guard, renderer):
    if not (0. <= layer['x'] <= 1. and 0. <= layer['y'] <= 1.):
        return False
    patch = renderer.raster(layer)
    if patch is None:
        return False
    (x, y, right, bottom), rgba = patch
    return not (guard[y:bottom, x:right] & (rgba[:, :, 3] > 0.)).any()


def _fit(stroke, heads, masks, renderer, limits):
    minimum = 816.*limits.minimum(stroke.key)
    for step in (0, 8, 17, 28, 42, 58, 76):
        shift = np.array([stroke.side, 0 if stroke.side else -1])*step
        candidate = _Stroke(stroke.key, stroke.start+shift, stroke.end+shift,
                            stroke.side, stroke.depth)
        rows = _project(candidate, heads, minimum)
        if not rows:
            continue
        if all(_print_fits(p, guard, renderer) for p, guard in zip(rows, masks, strict=True)):
            return rows


def _guard(head, canvas):
    mask = face_guard(head, canvas)
    # Also keep the lower jaw ink and the entire interior below the eyes.
    jaw = np.rint(head.center+head.jaw@head.axes).astype(np.int32)
    cv2.fillConvexPoly(mask, jaw, 1)
    ink = np.uint8(canvas.min(2) < .71)
    return mask | cv2.dilate(ink, np.ones((5, 5), np.uint8))


def _shade_print(style, fitted, masks, renderer, limits):
    """Share a dark underprint along a whole path, never switch at a blink.

    The broad two-line violet print has a similar footprint to the pink
    word. Keep the narrow punctuation runs and the face-side tips intact.
    Test the *replacement* alpha, including its white outline, at every pose.
    """
    violet = _stamp(57)
    asset = renderer.assets.get(violet)
    if (not style.light or not style.palette_ok or style.shade < .35 or
            asset is None or not asset.text or asset.capacity is not None):
        return
    minimum = limits.minimum(violet)
    bands = {}
    for stroke, _, track in fitted:
        if stroke.key != _stamp(58):
            continue
        side = stroke.side or np.sign(stroke.start[0]+stroke.end[0])
        shadow = -side*style.light_side
        if stroke.side:
            # Gloss follows the outer arc. On the unlit temple also shade
            # the inner path, leaving the short wisps as pink highlights.
            use = ((stroke.depth == 4 and (style.shade >= .6 or shadow > .15))
                   or (stroke.depth == 3 and style.shade*shadow > .42))
        else:
            # Only the lower print behind the tapered end, not the end itself.
            use = stroke.depth == 5 and style.shade*shadow > .22
        if use:
            bands.setdefault((stroke.depth, side), []).append(track)

    def fits(track):
        return all(p['width'] >= minimum and
                   _print_fits(dict(p, asset_key=violet), guard, renderer)
                   for p, guard in zip(track, masks, strict=True))

    for group in bands.values():
        if all(fits(track) for track in group):
            for track in group:
                for p in track:
                    p['asset_key'] = violet


def _steady_print(fitted, axes, shots, masks, renderer):
    """R00. Fit one subpixel offset per fringe word, shared across all cuts.

    Renderer.raster rounds the top left of the rotated sprite. Even a rigid
    lock can jump when the sprite changes parity. Measure this rounding in
    head space. A cut shares the offset but is never scored as a motion.
    """
    adjacent = np.diff(shots) == 0
    if not adjacent.any():
        return
    steps = (0., -.16, .16, -.32, .32, -.48, .48)
    offsets = np.array([(x, y) for x in steps for y in steps])
    shifts = np.einsum('pi,tij->ptj', offsets, axes)
    cost = .4 * (offsets**2).sum(1)
    for stroke, _, track in fitted:
        if stroke.side:
            continue  # Keep the original side and shoulder motion.
        corners = []
        for p in track:
            sprite = renderer.sprite(p['asset_key'], max(1, round(p['width']*renderer.width)),
                                     round(p['angle'], 2))
            corners.append(SIZE*[p['x'], p['y']] - .5*np.array(sprite.shape[1::-1]))
        xy = corners + shifts
        local = np.einsum('pti,tji->ptj', np.rint(xy)-xy, axes)
        jumps = (np.diff(local, axis=1)[:, adjacent]**2).sum(2)
        moving = max(1, np.count_nonzero(jumps[0] > 1.e-5))
        score = jumps.max(1) + .6*jumps.sum(1)/moving + cost
        best = int(np.argmin(score))
        if best == 0:
            continue
        trial = [dict(p, x=p['x']+dx, y=p['y']+dy)
                 for p, (dx, dy) in zip(track, shifts[best]/SIZE, strict=True)]
        if all(_print_fits(p, g, renderer) for p, g in zip(trial, masks, strict=True)):
            track[:] = trial


def _dress(cut, heads, guides, renderer, limits, style):
    cores = [bare(f['layers']) for f in cut]
    budget = 200-max(map(len, cores))
    if budget < 16:
        return
    jaw = np.array([np.abs(h.jaw[[0, 4], 0]) for h in heads])
    offsets = np.clip(jaw-np.median(jaw, axis=0), -26., 32.)*.68
    poses = (*[np.stack([getattr(h, attr) for h in heads]) for attr in ('center', 'axes', 'lag')],
             offsets)
    # Linked cuts can span the entire clip. Retain only their one-byte
    # exclusion masks while fitting, not a float RGB canvas per pose.
    masks = [_guard(h, renderer.render(core)) for h, core in zip(heads, cores, strict=True)]
    fitted = []
    for index, stroke in enumerate(guides):
        rows = _fit(stroke, poses, masks, renderer, limits)
        if rows:
            fitted.append((stroke, index, rows))
            if len(fitted) == budget:
                break
    if len(fitted) < 16:
        return
    _shade_print(style, fitted, masks, renderer, limits)
    _steady_print(fitted, poses[1], [f['shot'] for f in cut], masks, renderer)
    fitted.sort(key=lambda group: group[0].depth)
    for i, (frame, layers) in enumerate(zip(cut, cores, strict=True)):
        for _, index, rows in fitted:
            layers.append(dict(rows[i], uid=f'WORD_{index}', z=len(layers)))
        validate_layers(layers, renderer, limits)
        image = render8(renderer, layers)
        frame.update(layers=layers, sha=hashlib.sha256(image.tobytes()).hexdigest())
    return True


def restyle_words(baseline, ref, images, axes, pivot, renderer, sizes, *, progress=None):
    """Return an independent /2 sequence, preserving the original acting layers."""
    output = deepcopy(baseline)
    cuts = performance_cuts(output, ref)
    output['style'] = 'portrait_words'
    output['fallback_shots'] = []
    limits = SizeLimits(renderer.assets, sizes)
    def available(k):
        a = renderer.assets.get(k)
        return a is not None and a.text and a.capacity is None

    done = 0
    for donor, group in linked_shots(ref).items():
        key = ref['shots'][donor]['key']
        counts = Counter(p['asset_key'] for f in cuts[donor] for p in f['layers']
                         if p['component_role'] == 'hair_tone')
        frames, heads = [], []
        long_hair = True
        for j in group:
            if progress:
                progress(done, len(cuts))
            done += 1
            shot = ref['shots'][j]
            current = hair_heads(cuts[j], axes[shot['key']], shot['scale'], pivot)
            long_hair &= supports_length(cuts[j], current)
            frames.extend(cuts[j])
            heads.extend(current)
        if counts and long_hair:
            word = counts.most_common(1)[0][0]
            style = read_style(images[key], axes[key], word)
            temples = np.maximum(181., np.median([np.abs(h.jaw[[0, 4], 0]) for h in heads], axis=0))+12.
            if available(word):
                palette = (58, 61) if style.light else (1000000001, 1000000002)
                # For an unfamiliar hair colour retain the donor's own word.
                inks = [k if style.palette_ok and available(k) else word for k in map(_stamp, palette)]
                heights = {k: _ink_height(renderer.assets[k]) for k in set(inks)}
                guides = _guides(style, temples, inks, heights)
                if _dress(frames, heads, guides, renderer, limits, style):
                    continue
        # A tight pose must not switch a single cut to a different haircut.
        output['fallback_shots'].extend(j+1 for j in group)
        for f in frames:
            validate_layers(f['layers'], renderer, limits)
    output['fallback_shots'].sort()
    return output
