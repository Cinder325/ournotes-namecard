"""R00/R09/R10/R35/R42. Fit a cut's fringe with whole native sheets.

The low-resolution masks rank candidates only. Every accepted group contains
actual placements for every pose of the cut. No mask is a renderable layer.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from collage.portrait_ribbons import (
    ASPECT, SIZE, _paper_edge, avoids, background, normal, pose,
    sheet_quad, unit,
)


def forehead(lab, skin, light):
    """Dye likelihood in eye coordinates x = -200..199, y = -200..-6."""
    crown = lab[55:175, 170:510]
    l, a, _ = lab.transpose(2, 0, 1)
    if np.mean(crown[:, :, 0] > 0) < .64 or skin[0] <= 0:
        return None
    if light:
        # In backlight the pink can be as dark as the skin, but is redder.
        chroma = np.clip((np.percentile(crown[:, :, 1], 78) - skin[1]) * .44, 3.6, 13.)
        score = np.maximum((a - skin[1] - chroma) / 4., (l - skin[0] - 36.) / 16.)
    else:
        contrast = np.clip((skin[0] - np.percentile(crown[:, :, 0], 25)) * .49, 19., 80.)
        score = (skin[0] - contrast - l) / 20.
    field = np.clip(.5 + .65 * score, 0, 1) * (l > 0)
    return cv2.GaussianBlur(field, (9, 9), 2.)[30:225, 140:540].copy()


def cropped_forehead(image, geometry):
    """Keep visible tips when a close-up borrows the crown from a wider cut."""
    _, _, center, gap, basis = geometry
    transform = basis * (202. / gap)
    matrix = np.column_stack((transform, [200., 200.] - transform @ center))
    pixels = cv2.warpAffine(image, matrix, (400, 195))
    lightness = cv2.cvtColor(pixels, cv2.COLOR_BGR2LAB)[:, :, 0].astype(float)
    valid = cv2.erode(np.uint8(lightness > 4), np.ones((7, 7), np.uint8)).astype(bool)
    # Do not infer hair from black letterboxing or a fully visible forehead.
    if valid.sum() < 1500 or valid[:60].mean() > .75:
        return None
    # Thin separated tips can occupy less than a sixth of the crop.
    # The geometry check below still requires two independent locks.
    thin, dark, light = np.percentile(lightness[valid], [7, 16, 75])
    if light - dark < 55:
        dark = thin
    if light - dark < 55:
        return None
    score = np.clip(.5 + (.49 * light + .51 * dark - lightness) / 36., 0., 1.)
    return score, valid


def _observed_tips(fragment, head, guard):
    score, valid = fragment
    y, x = np.mgrid[-200:-5, -200:200]
    xy = np.stack((x, y), axis=2) @ head.axes + head.center
    blocked = cv2.remap(guard, np.float32(xy), None, cv2.INTER_NEAREST,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=1)
    region = valid & (blocked == 0) & (np.abs(x) < 137) & (y < -40)
    # A brow may cross a dark lock. Ignore wide, horizontal strokes and
    # isolated tips that did not enter the scene from above.
    _, ids, stats, _ = cv2.connectedComponentsWithStats(np.uint8((score > .5) & region))
    tips = []
    for k, (_, start, width, height, area) in enumerate(stats[1:], 1):
        if start > 129 or height < 22 or width > 1.6 * height or area < 118:
            continue
        v, u = np.nonzero(ids == k)
        levels, inverse, counts = np.unique(v, return_inverse=True, return_counts=True)
        mid = np.bincount(inverse, weights=u) / counts - 200.
        slope = np.polyfit(levels - 200., mid, 1, w=np.sqrt(counts))[0]
        sign = 1 if slope >= 0 else -1
        taper = (np.median(counts[:max(4, height // 3)]) - 2.) / height
        tips.append((mid[-4:].mean() + sign * 1.75, float(levels[-1] - 200), sign,
                     np.clip(abs(slope), .2, 1.35), np.clip(taper, .145, .58)))
    distinct = []
    for tip in sorted(tips, key=lambda t: (t[1], t[4]), reverse=True):
        if all(abs(tip[0] - other[0]) > 16. for other in distinct):
            distinct.append(tip)
    return sorted(distinct[:5]), region


def _reference(style, head, mask):
    seeds = contour_seeds(style.field)
    if style.fragment is not None:
        tips, region = _observed_tips(style.fragment, head, mask)
        if len(tips) >= 2:
            score, valid = style.fragment
            # Preserve the wider shot where the present cut has no evidence.
            rest = [(x, min(-51., y), *parts) for x, y, *parts in seeds
                    if all(abs(x - tip[0]) > 34 for tip in tips)]
            return np.where(valid, score, style.field), (tips + rest)[:8], region
    return style.field, seeds, None


def shared_reference(style, fragments):
    """Fuse partial tips once in eye space. Each cut contributes one vote.

    A tight crop cannot supply a missing crown. Use the wide reference
    there, and never average together locks pointing in opposite directions.
    """
    total = np.zeros_like(style.field, dtype=float)
    count = np.zeros_like(total)
    measured = np.zeros_like(total, bool)
    tips = []
    for fragment, head, guard in fragments:
        observed, region = _observed_tips(fragment, head, guard)
        if len(observed) < 2:
            continue
        score, valid = fragment
        total += score * valid
        count += valid
        measured |= region
        tips.extend(observed)
    if not tips:
        return None
    clusters = []
    for tip in sorted(tips):
        matches = [g for g in clusters if g[0][2] == tip[2] and tip[0] - g[0][0] <= 25.]
        if matches:
            matches[-1].append(tip)
        else:
            clusters.append([tip])
    # Narrow a blunt cropped termination slightly. It is usually a section
    # through the lock near an eyebrow, rather than the actual point.
    points = [(x, y, sign, m, .78*w)
              for x, y, sign, m, w in (np.median(g, axis=0) for g in clusters)]
    extra = [(x, min(-51., y), *parts) for x, y, *parts in contour_seeds(style.field)
             if all(abs(x - t[0]) > 34 for t in points)]
    field = np.where(count > 0, .18*style.field + .82*total/np.maximum(1., count), style.field)
    return field, (points+extra)[:8], measured


def spans(profile, threshold):
    edges = np.flatnonzero(np.diff(np.r_[False, profile > threshold, False]))
    return [(int(a) - 200, int(b) - 200) for a, b in edges.reshape(-1, 2) if b - a >= 7]


def contour_seeds(field):
    """Find the open part, then follow each distinct lock towards the brow."""
    def measure(yi):
        return spans(field[yi - 6:yi + 6].mean(0), .53)

    # The best-separated cross-section need not be at the eyebrows. Two
    # separate strands often merge just before reaching the same brow.
    def separation(yi):
        return sum(min(1., (b - a) / 16.) for a, b in measure(yi)) - .011 * abs(yi - 115)

    start = max(range(88, 129, 4), key=separation)
    upper = field[54:108].mean(0)
    gaps = [(a, b) for a, b in spans(1 - upper, .4) if a >= -165 and b <= 165]
    if not gaps:
        return []
    a, b = max(gaps, key=lambda g: (g[1] - g[0]) * (1. - abs(g[0] + g[1]) / 560))
    part = .5 * (a + b)
    locks = []
    for left, right in measure(start):
        x = .5 * (left + right)
        width = right - left
        sign = 1 if x > part else -1
        if left <= -187 or right >= 187:
            edge = right if x < 0 else left
            tip = np.clip(edge + sign * 31, -174, 174)
            locks.append((tip, -53., sign, .38, np.clip(width / 125., .32, .61)))
            continue
        last, end = x, start
        for yi in range(start + 4, 191, 4):
            near = measure(yi)
            if not near:
                break
            l, r = min(near, key=lambda z: max(z[0] - last, last - z[1], 0))
            # Stop at a merger or an eyebrow. A central lock can go lower.
            if not l - 7 < last < r + 7 or r - l > width * 1.38 + 7 or (abs(last) > 43 and yi > 145):
                break
            last, end = .5 * (l + r), yi
        reach = max(1, end - start)
        tip = np.clip(last + .16 * (last - x), -161., 161.)
        slope = np.clip(.38 * abs(tip - part) / 140. + .45 * abs(last - x) / reach, .12, .70)
        y = max(-94., end - 199.)
        taper = np.clip((width - 3) / (y + 122.), .20, .74)
        locks.append((tip, y, sign, slope, taper))
    # Reject isolated slivers next to a stronger tip. Limit the search on noise.
    chosen = []
    for seed in sorted(locks, key=lambda p: (-p[1], -p[4])):
        if all(abs(other[0] - seed[0]) > 19. for other in chosen):
            chosen.append(seed)
    return sorted(chosen[:6])


def _lock(paper, h, ink, point, sign, slope, taper, shape, option):
    x, y = point
    tip = h.at(x, y)
    if shape == 'bend':
        return paper.bent_taper(tip, h.axes, sign, ink, slope, taper, *option)
    if shape == 'taper':
        root = h.at(x - sign * (slope + taper * .5) * (211 + y), -211.)
        return paper.taper(root, tip, ink, taper * (211. + y))
    start = slope + taper * .86
    if shape == 'sweep':
        inside = [(21., start), (145., start + .57)]
        outside = [(204., slope)]
    elif shape == 'arc':
        inside = [(23., start), (125., start + .52)]
        outside = [(28., slope - .098), (200., slope + .32)]
    elif shape == 'full':
        # Dense bangs leave much less daylight between adjacent tips.
        inside = [(22., slope + .61 * taper), (120., slope + .89 * taper + .38)]
        outside = [(134., max(-.17, slope * .42 - .29))]
    else:
        # Turn the tip back towards the cheek. The two inner and outer
        # tangents exchange roles, so this still needs just four sheets.
        sign = -sign
        inside = [(25., .04 - slope), (136., .56 - slope)]
        outside = [(30., -start), (160., .57 - start)]
    return paper.curl(tip, h.axes, sign, ink, inside, outside, stretch=option)


def _stencil(layer, h, shape):
    # One sample every three pixels in the normalised forehead.
    xy = (sheet_quad(layer) - h.center) @ h.axes.T
    quad = np.int32(np.rint((xy + 199.) / 3.))
    out = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(out, quad, 1)
    return out


def _bits(mask):
    # A one-bit shift must move to the adjacent sample, including across
    # the boundary between bytes. The row stride is the stencil width.
    return int.from_bytes(np.packbits(mask, bitorder='little'), 'little')


@dataclass
class _Candidate:
    lock: int
    covered: int
    pigment: int
    cost: int
    layouts: list
    print_bits: int = 0


def _mark_map(renderer, ink):
    # Fine lettering stands out from the native smooth gradient.
    tex = renderer.assets[background(ink)].rgba[:, :, 1]
    small = cv2.resize(tex, (240, 135), interpolation=cv2.INTER_AREA)
    residue = cv2.morphologyEx(small, cv2.MORPH_TOPHAT, np.ones((11, 11), np.uint8))
    return cv2.dilate(np.uint8(residue > .042), np.ones((5, 5), np.uint8))


def _print_risk(layer, head, stencil, logo):
    y, x = np.nonzero(stencil)
    uv = (np.c_[x, y] * 3 - 199.) @ head.axes + head.center
    o, t, n = _paper_edge(layer)
    u = (uv - o) @ t / (layer['width'] * 816) + .5
    v = (uv - o) @ n / (layer['width'] * 459)
    mask = np.zeros_like(stencil)
    mask[y, x] = logo[np.int32(np.clip(v * 135, 0, 134)), np.int32(np.clip(u * 240, 0, 239))]
    return _bits(mask)


def _logo_bits(candidate, head, ref, target, logo):
    risk = 0
    for layer in candidate.layouts[ref]:
        stencil = _stencil(layer, head, target.shape)
        risk &= ~_bits(stencil)
        if layer['asset_key'] == background(6):
            risk |= _print_risk(layer, head, stencil, logo)
    return risk & candidate.pigment


def _candidates(seeds, paper, renderer, ink, heads, masks, ref, visible, close=False):
    """Lift a tip just enough to clear *all* protected eyes and eyebrows."""
    bits = _bits(visible)
    order = [ref] + [i for i in range(len(heads)) if i != ref]
    shapes = [('taper', 1.), ('sweep', 1.), ('arc', 1.), ('flick', 1.)]
    offsets = [(0., 1.), (.19, 1.), (-.22, 1.21), (.09, .67), (-.17, .82)]
    if close:
        # The visible segment of a cropped lock must be able to bend near
        # the brow without the broad triangular root of a full bang.
        shapes = [('taper', 1.), ('bend', (.38, 49., .32)), ('bend', (.24, 57., .51)),
                  ('bend', (.64, 50., .12)), ('bend', (.45, 60., .25))]
        offsets = [(0., 1.), (.115, .83), (-.24, 1.21), (.09, .67), (-.17, .82),
                   (-.34, .76), (-.46, 1.)]
    elif ink == 6:
        shapes.extend((shape, 1.75) for shape in ('sweep', 'arc', 'flick'))
    else:
        shapes.append(('full', 1.))
    for leaf, (x, y, sign, slope, taper) in enumerate(seeds):
        for shape, option in shapes:
            for offset, scale in offsets:
                for lift in range(0, 76, 6):
                    if y - lift < -132:
                        break
                    tip = (x if y < -24 else x * .56, y - lift)
                    layouts = [None] * len(heads)
                    for j in order:
                        parts = _lock(paper, heads[j], ink, tip, sign, max(.1, slope + offset),
                                      min(.63, taper * scale), shape, option)
                        if not parts or (j != ref and len(parts) != len(layouts[ref])):
                            break
                        if not avoids(parts, masks[j], renderer):
                            break
                        layouts[j] = parts
                    else:
                        covered = pigment = 0
                        for layer in layouts[ref]:
                            mask = _bits(_stencil(layer, heads[ref], visible.shape)) & bits
                            covered |= mask
                            if layer['asset_key'] == background(3):
                                pigment &= ~mask
                            else:
                                pigment |= mask
                        if pigment.bit_count() > 20:
                            yield _Candidate(1 << leaf, covered, pigment, len(layouts[ref]), layouts)
                        break


def _islands(pix, edge):
    mask = np.unpackbits(np.frombuffer(pix.to_bytes((edge.size + 7) // 8, 'little'),
                                       np.uint8), bitorder='little')[:edge.size].reshape(edge.shape)
    n, ids, stats, _ = cv2.connectedComponentsWithStats(mask)
    rooted = set(ids[edge])
    return sum(stats[q, 4] for q in range(1, n) if q not in rooted)


def _sliver_deficit(pool, order):
    """Measure whole locks reduced to stray spikes by the papers above."""
    covered = deficit = 0
    for index in reversed(order):
        lock = pool[index]
        visible = (lock.pigment & ~covered).bit_count()
        # At the 3 px sampling pitch, a lock with <15 samples left is
        # fragile. This is a soft cost on a whole group, never on its tip.
        deficit += max(0, 15 - visible)
        covered |= lock.covered
    return deficit


def fit_fringe(paper, renderer, style, heads, masks, budget, rows, *, fragments=()):
    """Jointly choose locks and their stacking order, including paper cuts."""
    if style.field is None:
        return []
    ref = min(range(len(heads)), key=lambda j: np.linalg.norm(heads[j].center - [408., 168.]))
    head = heads[ref]
    shared = shared_reference(style, fragments) if fragments else None
    field, seeds, observed = shared or _reference(style, head, masks[ref])
    if len(seeds) < 2:
        return []
    target = field[1::3, 1::3]
    y, x = np.mgrid[:target.shape[0], :target.shape[1]] * 3 - 199.
    xy = head.center + np.stack((x, y), 2) @ head.axes
    visible = (xy[:, :, 1] >= 0) & (xy[:, :, 0] >= 0) & (xy[:, :, 0] < 816)
    for p in rows[ref][1]:
        visible &= _stencil(p, head, target.shape) == 0
    guard = cv2.remap(masks[ref], np.float32(xy), None, cv2.INTER_NEAREST) > 0
    visible &= ~guard & (np.abs(x) < 191) & ((y < -49) | (abs(x) < 36))
    want = (target > .56) & visible
    goal = _bits(want)
    close = observed is not None
    if close:
        measured = observed[1::3, 1::3] & visible
        exposed = _bits(measured & (target < .36))
        dark = _bits(measured & (target > .64))
        lower = _bits(visible & (y > -127) & (abs(x) < 143))
        crown = _bits(want & (xy[:, :, 1] < 48))
    if shared:
        # Count horizontal chops only on the exposed outline. A hidden
        # corner or the boundary of the eye guard is not a cut-off lock.
        band = _bits(visible & (y > -134) & (y <= -54) & (np.abs(x) < 158))
        band &= _bits(visible) >> visible.shape[1]
        roots = _bits(want & (y < -116) & (y > -155) & (np.abs(x) < 136))
        principal = sum(1 << i for i, seed in enumerate(seeds) if abs(seed[0]) < 135)
    # Keep the measured opening at the part and the mass on its far side.
    # In sparse bangs the few strands opposite the part matter most.
    distance = np.abs(x - style.part)
    gap = _bits((target < .30) & visible & (y < -80))
    part = _bits((target < .30) & visible & (distance < 49))
    crest = _bits(want & (distance > 61) & (np.abs(x) < 110))
    contrast = 1.3 + 1.2 * (1. - style.fringe)
    # Matching only the overall area permits one broad triangle to hide
    # two small, distinctive locks. Give their real endpoints more weight.
    near = np.zeros_like(visible)
    tips = []
    for px, py, side, _, _ in seeds:
        y0 = min(-50. if py > -29 else -79., py - 9.)
        near |= ((x - px + 6 * side) / 15.)**2 + ((y - y0) / 14.)**2 < 1.
        if (style.light and abs(px) <= 145.) or (close and abs(px) <= 136.):
            # A light pointed lock is hard to see against white. Count
            # coverage of each visible strand separately, after occlusion.
            y1 = py - 14. if close else min(-52. if py > -33 else -84., py - 12.)
            area = ((x - px + 8 * side) / 17.)**2 + ((y - y1) / 18.)**2 < 1.
            tip = _bits(area & want)
            if shared:
                # The actual point may be occluded by the eyebrow in one
                # cut. Score the entry of the strand above that eyebrow too.
                zone = ((x-px+10.*side)/15.)**2 + ((y-min(py-17., -81.))/20.)**2 < 1.
                entry = _bits(zone & visible)
                if entry.bit_count() > 15:
                    tips.append((entry, min(36., entry.bit_count()*.47)))
            if tip.bit_count() > 9:
                tips.append((tip, max(5., min(35., tip.bit_count() * .55))))
    focus = _bits(want & near)
    blank = _bits((target < .4) & visible)
    detail = _bits(visible & (y > -100))
    contour = cv2.morphologyEx(np.uint8(target > .5), cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
    boundary = _bits(visible & (contour > 0))
    edge = visible & (cv2.erode(np.uint8(visible), np.ones((3, 3), np.uint8),
                                borderType=cv2.BORDER_CONSTANT, borderValue=0) == 0) & (y < -78)
    # Blink and speech often change only the face layers. Fit such poses
    # once against the union of the protected eyes, not just the key pose.
    unique, index, guards, poses = {}, [], [], []
    for h, m in zip(heads, masks, strict=True):
        key = (h.center.tobytes(), h.axes.tobytes())
        if key not in unique:
            unique[key] = len(poses)
            poses.append(h)
            guards.append(m)
        else:
            i = unique[key]
            guards[i] = guards[i] | m
        index.append(unique[key])
    pool = list(_candidates(seeds, paper, renderer, 6 if style.light else 1,
                            poses, guards, index[ref], visible, close))
    if style.light:
        logo = _mark_map(renderer, 6)
        for candidate in pool:
            candidate.print_bits = _logo_bits(candidate, head, index[ref], target, logo)

    def loss(paint, cost, printed):
        missing, spill = goal & ~paint, blank & paint
        loss_at_tips = sum(max(0., 1. - (paint & bits).bit_count() / need) for bits, need in tips)
        # Local tips have little area compared with the borrowed roots.
        # Give the gaps around them priority but keep a connected crown.
        local = 0.
        if close:
            local = ((10. if shared else 35.) *
                     ((paint & exposed).bit_count() + 1.25 * (dark & ~paint).bit_count())
                     + .67 * (lower & paint).bit_count() + 4. * (crown & missing).bit_count())
        return ((1.85 if style.light else 1.) * missing.bit_count() + 1.45 * spill.bit_count()
                + (1200. if shared else 760. if close else 620.) * loss_at_tips + local
                + 1.6 * (missing & detail).bit_count() + 3. * (spill & detail).bit_count()
                + .75 * ((missing | spill) & boundary).bit_count()
                + 4. * (missing & focus).bit_count() + 2. * cost
                + 1.5 * (gap & spill).bit_count() + 8. * printed.bit_count()
                + contrast * ((crest & missing).bit_count() + 1.75 * (part & spill).bit_count()))

    def rank(paint, cost, printed, order):
        # Prefer bent boundaries when masks are otherwise close.
        bends = sum(max(0, pool[t].cost - 2) for t in order)
        stray = 55. * _sliver_deficit(pool, order) if close else 0.
        bonus = 95. if shared else (16. if style.light else 20.)
        score = loss(paint, cost, printed) + stray - bonus * bends
        if shared:
            ledge = paint & band & ~(paint >> visible.shape[1])
            flat = (ledge & (ledge >> 1) & (ledge >> 2)).bit_count()
            pinhole = (paint & (paint << 2) & ~(paint << 1) & band).bit_count()
            used = sum(pool[i].lock for i in order)
            score += (135.*flat + 16.*pinhole + 11.*(roots & ~paint).bit_count()
                      + 2300.*(principal & ~used).bit_count())
        return score

    # Score the exposed union. A white cutter can erase an earlier lock.
    beam = [(rank(0, 0, 0, ()), 0, 0, 0, (), 0)]
    fragments_allowed = 1 if shared else 4
    best = beam[0]
    for _ in seeds:
        states = {}
        for _, paint, z, used, order, marks in beam:
            for i, c in enumerate(pool):
                if used & c.lock or z + c.cost > budget:
                    continue
                pix = (paint & ~c.covered) | c.pigment
                if pix == paint:
                    continue
                printed = (marks & ~c.covered) | c.print_bits
                score = rank(pix, z + c.cost, printed, order + (i,))
                if pix not in states or score < states[pix][0]:
                    states[pix] = (score, pix, z + c.cost, used | c.lock, order + (i,), printed)
        if not states:
            break
        beam = []
        for score, pix, z, used, order, marks in sorted(states.values(), key=lambda v: v[0])[:128]:
            bad = _islands(pix, edge)
            if bad > fragments_allowed:
                score += 220 + 3. * bad
            item = (score, pix, z, used, order, marks)
            beam.append(item)
            if bad <= fragments_allowed and len(order) >= 2 and score < best[0]:
                best = item
        beam.sort(key=lambda v: v[0])
        beam = beam[:24]

    # A lock may work underneath an existing cutter even though adding it
    # on top would erase a better tip. Recheck the missing seeds at every
    # depth. Bend bonuses alone must never justify another group of sheets.
    while best[4] and best[2] + 2 <= budget:
        before = best
        _, paint, cost, used, order, marks = before
        threshold = loss(paint, cost, marks) - 15.
        for i, c in enumerate(pool):
            total = cost + c.cost
            if used & c.lock or total > budget:
                continue
            for at in range(len(order) + 1):
                trial = order[:at] + (i,) + order[at:]
                pix = printed = 0
                for pick in trial:
                    layer = pool[pick]
                    pix = (pix & ~layer.covered) | layer.pigment
                    printed = (printed & ~layer.covered) | layer.print_bits
                if pix == paint or loss(pix, total, printed) >= threshold:
                    continue
                score = rank(pix, total, printed, trial)
                if score < best[0] and _islands(pix, edge) <= fragments_allowed:
                    best = (score, pix, total, used | c.lock, trial, printed)
        if best is before:
            break
    return [[pool[i].layouts[j] for j in index] for i in best[4]]


def bind_translation(stacks, heads, guards, renderer):
    """Keep complete sheets fixed to a lifted head, including their texture.

    A downward reference already covers the largest visible forehead.
    Translating that rig upwards only hides more of the crown. Do not use
    this shortcut through a roll or a crop that could expose a side edge.
    """
    if len(heads) < 2:
        return stacks
    anchor = max(range(len(heads)), key=lambda i: heads[i].center[1])
    h0, rig = heads[anchor], stacks[anchor]
    if any(not np.allclose(h.axes, h0.axes, atol=1.e-7, rtol=0.) for h in heads):
        return stacks
    delta = np.stack([h.center-h0.center for h in heads])
    if not delta.any():
        return stacks
    if np.any(delta[:, 0]) and any((sheet_quad(p)[:, 0] < 0).any()
                                    or (sheet_quad(p)[:, 0] > SIZE[0]).any() for p in rig):
        return stacks
    result = []
    for (dx, dy), guard in zip(delta/SIZE, guards, strict=True):
        row = [dict(p, x=p['x']+dx, y=p['y']+dy) for p in rig]
        if (any(not (0 <= p['x'] <= 1 and 0 <= p['y'] <= 1) for p in row)
                or not avoids(row, guard, renderer)):
            return stacks
        result.append(row)
    return result


def recover_fringe_space(renderer, rows, available, desired=17, *, stacks=None):
    """Reclaim only occluded sheets from busy poses, without touching input."""
    if available >= desired:
        return rows, available
    revised = []
    allowance = desired
    for j, (base, edge, shirt) in enumerate(rows):
        short = desired - (200 - len(base) - len(edge) - len(shirt))
        if short > 0:
            kept = set()
            front = stacks[j] if stacks is not None else []
            _exposure(renderer, base, front+edge+shirt, kept)
            skipped = [i for i in range(len(base)) if i not in kept][:short]
            if skipped:
                base = [p for i, p in enumerate(base) if i not in skipped]
        revised.append((base, edge, shirt))
        allowance = min(allowance, 200 - len(base) - len(edge) - len(shirt))
    return revised, allowance


def _native_lettering(renderer, ink=6):
    """Fine, pale strokes in a native gradient, at the original texture size."""
    green = renderer.assets[background(ink)].rgba[:, :, 1]
    size = 2 * int(round(green.shape[0] * .019)) + 1
    return cv2.morphologyEx(green, cv2.MORPH_TOPHAT, np.ones((size, size), np.uint8))


def _printed(layer, x, y, residue):
    """Check only real exposed pixels, not the bounding box of a strand."""
    origin, t, n = _paper_edge(layer)
    points = np.c_[x + .5, y + .5] - origin
    uv = points @ np.stack((t, n), axis=1) / (SIZE * layer['width'])
    texels = np.float32((uv + [.5, 0.]) * residue.shape[::-1] - .5)
    # Bilinear samples match the background renderer. Chunk long edges to
    # stay below remap's signed-short dimension limit.
    out = np.empty(len(x), bool)
    for i in range(0, len(x), 16384):
        block = texels[i:i+16384, None, :]
        value = cv2.remap(residue, block, None, cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
        out[i:i+len(block)] = value[:, 0] > .04
    return out


def _lining(sheet, inset, stretch, tilt, minimum):
    """An inset native gradient sharing the leading edge of the parent."""
    origin, t, n = _paper_edge(sheet)
    if t[1] > 0:
        t = -t
    width = SIZE[0] * sheet['width']
    anchor = origin + width * (ASPECT * inset * n - .5 * t)
    direction = unit(t + tilt * n)
    inward = normal(direction) * np.sign(normal(direction) @ n)
    offset = .5 * (direction + ASPECT * inward)
    size = stretch * width
    if offset[1] < -1.e-6:
        size = min(size, (anchor[1] - .05) / -offset[1])
    center = anchor + size * offset
    if size < minimum or size > SIZE[0] or (center < 0.).any() or (center > SIZE).any():
        return None
    return pose(background(6), center, -normal(inward), size, sheet['component_role'])


def _clean_lining(overlay, labels, index, samples, guard, renderer, residue):
    patch = renderer.raster(overlay)
    if patch is None:
        return False
    (a, b, c, d), rgba = patch
    ink = rgba[:, :, 3] > 0
    # The sheet may only show through its original parent. Later cuts and
    # other strands retain their ownership, even at a single-pixel seam.
    if np.any(ink & ((labels[b:d, a:c] < index) | (guard[b:d, a:c] > 0))):
        return False
    x, y, marks = samples
    inside = (x >= a) & (x < c) & (y >= b) & (y < d)
    inside[inside] = ink[y[inside] - b, x[inside] - a]
    if (marks & ~inside).any():
        return False
    return not _printed(overlay, x[inside], y[inside], residue).any()


def _exposure(renderer, layers, foreground, kept):
    """Map each pixel to its frontmost opaque sheet.

    The ruled paper has some translucent texels. A layer there still
    contributes until it is completely hidden by a later opaque pixel.
    """
    labels = np.full((renderer.height, renderer.width), -1, np.int16)
    for i in range(len(layers) + len(foreground) - 1, -1, -1):
        item = layers[i] if i < len(layers) else foreground[i - len(layers)]
        patch = renderer.raster(item)
        if patch is None:
            continue
        (a, b, c, d), rgba = patch
        region = labels[b:d, a:c]
        free = region < 0
        if i < len(layers) and (free & (rgba[:, :, 3] > 0)).any():
            kept.add(i)
        region[free & (rgba[:, :, 3] == 1.)] = i
    return labels


def _quiet_path(choices, corners):
    """Minimise motion of the four native corners in head space.

    Entry zero at every step is the original placement. A small *mean*
    deviation cost favours the current framing without letting a long hold
    pull the texture back to a visibly different position.
    """
    links = []
    last = None
    for options in choices:
        q = corners[list(options)]
        cost = ((q-q[0])**2).sum(1) * (.1 / len(choices))
        if last is not None:
            step = ((last[:, None, :]-q)**2).sum(2) + prior[:, None]
            links.append(step.argmin(0))
            cost += step.min(0)
        prior, last = cost, q
    path = [int(prior.argmin())]
    for link in reversed(links):
        path.append(int(link[path[-1]]))
    return [list(options.values())[i] for options, i in
            zip(choices, reversed(path), strict=True)]


def _fixed_tip(renderer, k, track, quads, heads, turn, guards, labels, field, print_map):
    """Recover an endpoint lost to a sliding sheet near the screen rim.

    Borrow the lowest corner only when all new ink was visible on the same
    sheet in the donor pose AND supported by the wider source portrait.
    """
    depth = quads[:, :, 1].max(1)
    if np.ptp(depth) < 2.:
        return None
    i = int(depth.argmax())
    src, center = heads[i], quads[i].mean(0)
    # One pixel of tolerance for mapping between two raster grids.
    observed = cv2.dilate(np.uint8(labels[i] == k), np.ones((3, 3), np.uint8))
    plan = []
    for j, (h, p, guard, index) in enumerate(zip(heads, track, guards, labels, strict=True)):
        pos = h.center + center @ h.axes
        if (pos < 0.).any() or (pos > SIZE).any():
            return None
        item = dict(p, x=pos[0]/SIZE[0], y=pos[1]/SIZE[1],
                    angle=track[i]['angle']+turn[i]-turn[j], width=track[i]['width'])
        ink = _exposure(renderer, [item], [], set()) == 0
        if (ink & (guard > 0)).any() or ((index == k) & ~ink).any():
            return None
        y, x = np.nonzero(ink & (index < k))
        if len(x):
            xy = (np.c_[x+.5, y+.5]-h.center) @ h.axes.T
            u, v = np.rint(xy + 200.).astype(int).T
            if ((u < 0) | (u >= field.shape[1]) | (v < 0) | (v >= field.shape[0])).any():
                return None
            if (field[v, u] < .76).any():
                return None
            a, b = np.floor(src.center + xy @ src.axes).astype(int).T
            if ((a < 0) | (a >= renderer.width) | (b < 0) | (b >= renderer.height)).any():
                return None
            if not observed[b, a].all():
                return None
        if print_map is not None:
            yy, xx = np.nonzero(ink & (index <= k))
            if _printed(item, xx, yy, print_map).any():
                return None
        plan.append((item, x, y))
    return plan if any(len(x) for _, x, _ in plan) else None


def _steady_corner(renderer, k, track, heads, guards, labels, field, residue):
    """Keep the long edge through a roll that would expose the short one.

    The upper and lower gradients already meet at one corner. Slide the
    upper sheet *along* its edge by the minimum common clearance. A width
    already used by this material respects its measured lower bound.
    """
    quads = np.stack([(sheet_quad(p)-h.center) @ h.axes.T
                      for p, h in zip(track, heads, strict=True)])
    along = quads[:, 1]-quads[:, 0]
    along /= np.linalg.norm(along, axis=1, keepdims=True)
    if np.min(np.abs(along @ along[0])) > .01:
        return
    # A quarter turn can move the common corner from edge 0-1 to 3-0.
    # Use the low corner of the entire sheet, not its texture coordinates.
    low = quads[:, :, 1].argmax(1)
    points = quads[np.arange(len(track)), low]
    if np.ptp(points, axis=0).max() > .15:
        return
    i = int(np.argmax(np.abs(along[:, 1])))
    side = along[i]
    d = side if low[i] in (0, 3) else -side
    n = normal(side) if low[i] in (0, 1) else -normal(side)
    width = min(p['width'] for p in track)*SIZE[0]
    o = points[i] + .5*width*(d+ASPECT*n)
    shift = 0.
    for h in heads:
        v = (d @ h.axes)[1]
        if v >= 0:
            return
        shift = max(shift, (.1-(h.center+o@h.axes)[1])/-v)
    if shift > .075*width:
        return
    origin = o-shift*d
    plan = []
    for p, h, guard, idx in zip(track, heads, guards, labels, strict=True):
        pos = h.center+origin@h.axes
        if (pos < 0).any() or (pos > SIZE).any():
            return
        item = pose(p['asset_key'], pos, side@h.axes, width, p['component_role'])
        ink = _exposure(renderer, [item], [], set()) == 0
        if (ink & (guard > 0)).any() or ((idx == k) & ~ink).any():
            return
        y, x = np.nonzero(ink & (idx <= k))
        if _printed(item, x, y, residue).any():
            return
        # Only the adjacent sheet of the same dye can be overlapped.
        # Permit a raster rounding fringe on its white cutter at the joint.
        extra = ink & (idx < k-1)
        if extra.any():
            if (extra & (idx != k-2)).any():
                return
            y, x = np.nonzero(extra)
            uv = (np.c_[x+.5, y+.5]-h.center) @ h.axes.T
            if np.linalg.norm(uv-points[i], axis=1).max() > shift+1.:
                return
            band = cv2.dilate(np.uint8(idx == k-1), np.ones((3, 3), np.uint8))
            if not band[y, x].all():
                return
            u, v = np.rint(uv + 200.).astype(int).T
            if (u.min() < 0 or v.min() < 0 or u.max() >= field.shape[1] or
                    v.max() >= field.shape[0] or field[v, u].min() < .9):
                return
        plan.append((item, np.nonzero(ink & (idx < k))))
    return plan


def steady_tones(renderer, stacks, front, heads, guards, *, field=None):
    """Bind supported tips, then stabilise native gradients through a roll.

    A short edge may replace a long one when the crown crosses the canvas
    rim. The outline can stay put while the print and gradient jump. Borrow
    a placement from the same sheet in this cut only if every exposed pixel
    still belongs to exactly the same layer and no lettering becomes visible.
    """
    if len(stacks) < 2:
        return stacks
    result = [row.copy() for row in stacks]
    labels = None
    residue = {}
    turn = np.degrees([np.arctan2(*h.axes[0, ::-1]) for h in heads])
    for k, track in enumerate(zip(*stacks, strict=True)):
        key = track[0]['asset_key']
        solid = key == background(1)
        if ((key not in (background(5), background(6)) and not (field is not None and solid))
                or any(p['asset_key'] != key or p['component_role'] not in
                       ('fringe', 'hair_glint') for p in track)
                or renderer.assets[key].rgba[:, :, 3].min() < 1.):
            continue
        quads = np.stack([(sheet_quad(p)-h.center) @ h.axes.T
                          for p, h in zip(track, heads, strict=True)])
        corners = quads.reshape(len(track), 8)
        unique = np.unique(corners.round(6), axis=0, return_index=True)[1]
        if len(unique) < 2:
            continue
        # Keep the search bounded on long continuous camera moves.
        if len(unique) > 16:
            unique = np.sort(unique)[np.linspace(0, len(unique)-1, 16, dtype=int)]
        if labels is None:
            labels = [_exposure(renderer, row, fore, set())
                      for row, fore in zip(stacks, front, strict=True)]
        if not solid and key not in residue:
            residue[key] = _native_lettering(renderer, 5 if key == background(5) else 6)
        if field is not None:
            plan = _fixed_tip(renderer, k, track, quads, heads, turn, guards, labels,
                              field, residue.get(key))
            if plan:
                for row, index, (item, x, y) in zip(result, labels, plan, strict=True):
                    row[k] = item
                    index[y, x] = k
                continue
        if solid:
            continue
        centers = quads.mean(1)
        choices = []
        for j, (p, h, guard, index) in enumerate(zip(track, heads, guards, labels, strict=True)):
            options = {j: p}
            y, x = np.nonzero(index == k)
            samples = x, y, np.ones(len(x), bool)
            for i in unique:
                if np.max(np.abs(corners[i]-corners[j])) < 1.e-6:
                    continue
                pos = h.center + centers[i] @ h.axes
                if (pos < 0.).any() or (pos > SIZE).any():
                    continue
                layer = dict(p, x=pos[0]/SIZE[0], y=pos[1]/SIZE[1],
                             angle=track[i]['angle']+turn[i]-turn[j], width=track[i]['width'])
                if _clean_lining(layer, index, k, samples, guard, renderer, residue[key]):
                    options[i] = layer
            choices.append(options)
        path = _quiet_path(choices, corners)
        if (field is not None and key == background(5) and k >= 2 and
                all(row[k-2]['asset_key'] == background(3) and row[k-1]['asset_key'] == key
                    for row in result)):
            seated = _steady_corner(renderer, k, path, heads, guards, labels, field, residue[key])
            if seated:
                for row, idx, (layer, extra) in zip(result, labels, seated, strict=True):
                    row[k] = layer
                    idx[extra] = k
                continue
        for row, layer in zip(result, path, strict=True):
            row[k] = layer
    return result


def _bevel(paper, renderer, k, origin, d, n, points, labels, guard):
    """Expose a narrow gradient along a bend, inside its original silhouette."""
    xy, lettering = points
    delta = xy - origin
    depth = delta @ n
    tone = depth < 0
    count = int(tone.sum())
    if count < 65 or count == len(xy) or (lettering & tone).any():
        return None
    # One ordinary black sheet hides the rest of both colour panels.
    along = delta @ d
    dark = along[~tone]
    panel = paper._edge(1, origin, d, n, dark.min()-.55, dark.max()+.7,
                        depth.max()+.8, 'fringe', toward_root=True)
    if not panel:
        return None
    (x, y, right, bottom), rgba = renderer.raster(panel)
    occupied = rgba[:, :, 3] > 0
    if (occupied & ((labels[y:bottom, x:right] < k) | (guard[y:bottom, x:right] > 0))).any():
        return None
    if lettering.any():
        u, v = np.int32(xy[lettering]).T
        if (u < x).any() or (v < y).any() or (u >= right).any() or (v >= bottom).any():
            return None
        if not occupied[v-y, u-x].all():
            return None
    return panel, count, count / len(xy), np.std(along[tone])


def _shade_pair(paper, renderer, k, stacks, heads, guards, labels, residue):
    # A bent lock starts on the short side of the first sheet. Follow
    # that side towards the crown in eye space even as the head rolls.
    h = heads[0]
    quad = (sheet_quad(stacks[0][k])-h.center) @ h.axes.T
    a, tip = sorted((quad[0], quad[3]), key=lambda p:p[1])
    t = unit(a-tip)
    inward = normal(t)
    if (quad.mean(0)-a) @ inward < 0:
        inward = -inward
    samples = []
    for layers, m in zip(stacks, labels, strict=True):
        y, x = np.nonzero((m == k) | (m == k+1))
        if len(x) <= 65:
            return None
        marks = np.zeros(len(x), bool)
        for index in (k, k+1):
            on = m[y, x] == index
            marks[on] = _printed(layers[index], x[on], y[on], residue)
        samples.append((np.c_[x+.5, y+.5], marks))

    order = sorted(range(len(heads)), key=lambda i: -samples[i][1].sum())
    best = None
    # Vary the angle of the exposed strip, not the colour of the asset.
    for tilt in (-.12, -.05, 0., .06, .17, .25):
        d, n = unit(t-tilt*inward), unit(inward+tilt*t)
        for offset in (0., 2.5, 4., 6., 8., 10., 14.):
            pack = [None]*len(heads)
            stats = []
            for i in order:
                h = heads[i]
                origin = h.center + (tip+inward*offset) @ h.axes
                trial = _bevel(paper, renderer, k, origin, d@h.axes, n@h.axes,
                               samples[i], labels[i], guards[i])
                if not trial:
                    break
                pack[i] = trial[0]
                stats.append(trial[1:])
            else:
                area, fraction, length = np.array(stats).T
                score = (.4*np.sqrt(area.mean()) + .12*length.mean()
                         - 9.*abs(fraction.mean()-.30) - 3.*np.ptp(fraction))
                if best is None or score > best[0]:
                    best = score, pack
    return best


def _join_root(paper, renderer, row, k, head, guard, labels, field):
    """Steer the upper sheet of a bent lock across a neighbouring paper gap."""
    # The preceding short edge is the exposed lower tangent. Start the
    # root a little before its end, leaving a real overlap at the joint.
    quad = sheet_quad(row[k-1])
    tip, bend = sorted((quad[0], quad[3]), key=lambda p: -p @ head.axes[1])
    if np.linalg.norm(sheet_quad(row[k])-bend, axis=1).min() > 1.:
        return None
    t, n = unit(bend-tip), unit(quad[1]-quad[0])
    start = tip + .82*(bend-tip) + .8*n
    axis, inside = unit(t-.08*n), unit(n+.08*t)
    if axis[1] >= -.4:
        return None
    length = (start[1]+1.2) / -axis[1]
    q = (paper.corner(1,start,axis,inside,length,'fringe')
         or paper.corner(1,start,inside,axis,length/ASPECT,'fringe')
         or paper._edge(1,start,axis,inside,-5.,length,2.,'fringe',toward_root=True))
    if not q or not avoids([q], guard, renderer):
        return None
    # Preserve the entire visible old junction, down to its last pixel.
    # The only newly exposed pigment may replace the previous white cut.
    ink = _exposure(renderer, [q], [], set()) == 0
    lost = (labels == k) & ~ink
    if lost.any() and (_exposure(renderer, [row[k-1]], [], set())[lost] < 0).any():
        return None
    if (ink & (labels < k-2)).any():
        return None
    y, x = np.nonzero(ink & (labels == k-2))
    if len(x) < 60:
        return None
    xy = np.c_[x+.5, y+.5]
    if ((xy-tip) @ head.axes[1]).max() > -24.:
        return None
    # A gap in the close-up is not necessarily missing hair. Keep it if
    # the wide reference shows skin or does not cover the proposed area.
    u, v = np.rint((xy-head.center) @ head.axes.T + 200.).astype(int).T
    valid = (u>=0) & (u<field.shape[1]) & (v>=0) & (v<field.shape[0])
    if field[v[valid],u[valid]].sum() < .76*len(x):
        return None
    return q


def shade_bends(paper, renderer, stacks, front, heads, masks, budget, *, field=None):
    """Choose the same overlaid pairs and the same light direction in all cuts."""
    if (renderer.assets[background(5)].rgba[:, :, 3].min() < 1.
            or renderer.assets[background(1)].rgba[:, :, 3].min() < 1.):
        return stacks
    kept = set()
    labels = [_exposure(renderer, row, fore, kept)
              for row, fore in zip(stacks, front, strict=True)]
    residue = _native_lettering(renderer, 5) if len(kept) < budget else None
    options = []
    for k in sorted(kept) if residue is not None else ():
        if k+1 not in kept or any(
                p['asset_key'] != background(1) or p['width']*SIZE[0] < paper.minimum(5)
                for row in stacks for p in row[k:k+2]):
            continue
        best = _shade_pair(paper, renderer, k, stacks, heads, masks, labels, residue)
        if best and best[0] > 0:
            options.append((best[0], k, best[1]))
    changes = {}
    for _, k, pack in sorted(options, reverse=True):
        if k-1 in changes or k+1 in changes:
            continue
        changes[k] = pack
        if len(kept)+len(changes) >= budget:
            break
    # After spending the lighting budget, a remaining pair of black sheets
    # can still overlap at the crown. Keep the same joint in every view.
    joined = {}
    if field is not None:
        pattern = [background(i) for i in (3,1,1,3)]
        for k in sorted(kept):
            if (k < 2 or k-2 not in kept or k-1 in changes
                    or any([p['asset_key'] for p in row[k-2:k+2]] != pattern for row in stacks)):
                continue
            pack = []
            for row, h, mask, m in zip(stacks, heads, masks, labels, strict=True):
                q = _join_root(paper, renderer, row, k, h, mask, m, field)
                if not q:
                    break
                pack.append(q)
            else:
                joined[k] = pack
    if not changes and not joined:
        return stacks
    result = []
    for i, row in enumerate(stacks):
        layers = []
        for k in sorted(kept):
            p = joined[k][i] if k in joined else row[k]
            if k in changes or k-1 in changes:
                p = dict(p, asset_key=background(5), component_role='hair_glint')
            layers.append(p)
            if k-1 in changes:
                layers.append(changes[k-1][i])
        result.append(layers)
    return result


def _fold_pair(paper, cut, head, span, turn, width, tip):
    """Shorten a ruled cut from its root, then close it with a diagonal shade."""
    o, t, n = _paper_edge(cut)
    if t @ head.axes[1] > 0:
        t = -t
    endpoint = head.center + tip @ head.axes
    if abs((endpoint-o) @ n) > 1.e-5:
        return
    root = endpoint + span*t
    center = root + .5*span*(ASPECT*n-t)
    if (center < 0).any() or (center > SIZE).any():
        return
    white = dict(cut, x=center[0]/SIZE[0], y=center[1]/SIZE[1], width=span/SIZE[0])
    angle = np.radians(turn)
    across = np.cos(angle)*n + np.sin(angle)*t
    along = np.sin(angle)*n - np.cos(angle)*t
    shade = paper.corner(5, root+1.2*t+.5*n, along, across, width, 'hair_glint')
    if shade:
        return white, shade


def _fold_fits(renderer, row, head, mask, field, index, k, fold, print_map):
    _, shade = fold
    if not avoids(fold, mask, renderer):
        return False
    exposed = _exposure(renderer, fold, [], set())
    new = (index <= k) & (exposed == 1)
    if (new & (index < k-1)).any():
        return False
    y, x = np.nonzero(new)
    if len(x) < 60 or _printed(shade, x, y, print_map).any():
        return False
    # All newly uncovered ink must come from the immediately underlying
    # black lock. A white cut over blank paper can simply end in white.
    unveiled = (index == k) & (exposed < 0)
    prior = _exposure(renderer, row[:k], [], set())
    if (unveiled & (prior >= 0) & (prior != k-1)).any():
        return False
    gain = ((index == k) & new) | (unveiled & (prior == k-1))
    y, x = np.nonzero(gain)
    if len(y) < 60 or len(y) > .46*np.count_nonzero(index == k):
        return False
    uv = (np.c_[x+.5, y+.5]-head.center) @ head.axes.T
    if uv[:, 1].max() > -80.:
        return False
    u, v = np.rint(uv + 200.).astype(int).T
    ok = (u >= 0) & (u < field.shape[1]) & (v >= 0) & (v < field.shape[0])
    return field[v[ok], u[ok]].sum() >= .88*len(y)


def fold_root(paper, renderer, stacks, front, heads, masks, field):
    """Narrow the largest supported gap once, using a shared, angled seam."""
    if field is None or renderer.assets[background(5)].rgba[:, :, 3].min() < 1.:
        return stacks
    pattern = [background(i) for i in (1, 3, 1)]
    options = []
    for k in range(1, len(stacks[0])-1):
        if any([p['asset_key'] for p in row[k-1:k+2]] != pattern for row in stacks):
            continue
        # Measure from the lower corner along the actual cutter. The eye
        # separation in this basis is 202 pixels. Leave the lower strands open.
        tips, slopes = [], []
        for row, h in zip(stacks, heads, strict=True):
            p = row[k]
            o, t, _ = _paper_edge(p)
            slope = abs(t @ h.axes[1])
            edge = t if t @ h.axes[1] < 0 else -t
            tips.append((o-h.center-.5*p['width']*SIZE[0]*edge) @ h.axes.T)
            slopes.append(slope)
        if min(slopes) < .65 or np.ptp(tips, axis=0).max() > 5.:
            continue
        # A cutter can slide along the strand when the crown crosses the
        # screen edge. The added join must not inherit that slide. Use the
        # uppermost of the common ends so the new cut can only shrink.
        tip = tips[np.argmin(np.asarray(tips)[:, 1])]
        span = max(paper.minimum(3), (.68*202 + tip[1])/np.median(slopes))
        if all(row[k]['width']*SIZE[0] > span+8. for row in stacks):
            options.append((k, span, tip))
    if not options:
        return stacks
    labels = [_exposure(renderer, row, fore, set())
              for row, fore in zip(stacks, front, strict=True)]
    print_map = _native_lettering(renderer, 5)
    order = sorted(range(len(heads)), key=lambda i: heads[i].center[1])
    for k, span, tip in sorted(options, key=lambda pair: -sum(
            np.count_nonzero(m == pair[0]) for m in labels)):
        for turn, ratio in ((36., 1.08), (39., 1.18), (33., 1.), (42., 1.12)):
            width = max(paper.minimum(5), span*ratio)
            pairs = [_fold_pair(paper, row[k], h, span, turn, width, tip)
                     for row, h in zip(stacks, heads, strict=True)]
            if all(pairs) and all(_fold_fits(renderer, stacks[i], heads[i], masks[i], field,
                                            labels[i], k, pairs[i], print_map) for i in order):
                return [row[:k]+list(pair)+row[k+1:]
                        for row, pair in zip(stacks, pairs, strict=True)]
    return stacks


def _seam(p, h, long=True):
    """Lower and upper endpoints of a native long or short leading edge."""
    quad = (sheet_quad(p) - h.center) @ h.axes.T
    a, b = quad[0], quad[1 if long else 3]
    tip, root = (a, b) if a[1] > b[1] else (b, a)
    return tip, root


def _arc_shape(row, k, h):
    # A folded root bridges a straight white cutter to a two-piece taper.
    # Check the actual endpoints as well as the materials. An unrelated
    # run of papers in the same colours is not a shared bend.
    first, root = _seam(row[k], h)
    _, fold = _seam(row[k+1], h)
    tip, elbow = _seam(row[k+2], h, False)
    cut, end = _seam(row[k+4], h)
    if (np.linalg.norm(root-fold) > 3. or np.linalg.norm(cut-tip) > 3.
            or first[1]-root[1] < 55. or tip[1]-root[1] < 38.
            or not 24. < abs(tip[0]-first[0]) < 84.
            or not 24. < tip[1]-elbow[1] < 60.):
        return
    sign = np.sign(tip[0]-first[0])
    slope = (first[0]-root[0])*sign/(first[1]-root[1])
    if cut[1]-end[1] < 40. or not .12 < slope < .65 or (tip[0]-elbow[0])*sign < 10.:
        return
    # The far end of the last cutter can slide off-screen. Its tangent,
    # not its length, is shared.
    return np.stack((first, root, tip, cut, cut+80.*unit(end-cut)))


def _swept_edges(paper, shape, roll, rim):
    """A common, eye-relative rig. Both sides turn, at staggered distances.

    Only the short edge of a sheet can end at the near bend. Its lower
    overhang must fit under the next cutter. The long edge behind that
    bend continues the gradient up the crown, rather than ending across
    the lock like the flat face of a pencil.
    """
    first, root, tip, cut, end = shape
    sign = np.sign(tip[0]-first[0])

    def slope(a, b):
        return sign*(a[0]-b[0])/(a[1]-b[1])

    def direction(m):
        return unit(np.array([-sign*m, -1.]))

    panels = []

    def edge(ink, origin, d, length=0., *, short=False, overlap=0.):
        w = max(paper.minimum(ink), length/ASPECT if short else length)
        n = sign*normal(d)
        c = origin-overlap*d + w*.5*((n+ASPECT*d) if short else (d+ASPECT*n))
        panels.append((ink, c, n if short else d, w))

    # Leave the tip of the previous lock in place and narrow its white
    # slot towards the crown. Rejoin the two white edges exactly.
    white = paper.minimum(3)*ASPECT
    tangent = direction(slope(first, root) + .075)
    hinge = first + .975*white*tangent
    far = root + np.array([.075*(tip[0]-first[0]), 0.]) - hinge
    edge(3, first, tangent, short=True, overlap=.025*white)
    edge(3, hinge, unit(far), np.linalg.norm(far), short=True)

    # Orient the inner edge about the measured chord joining the two
    # locks. Overlap the same two gradients in every roll and lift.
    chord = np.arctan(slope(tip, root))
    turn = direction(np.tan(chord+roll))
    base = np.tan(chord-.078)
    side = paper.minimum(5)*ASPECT
    bend = tip + .895*side*turn
    spine = direction(base)
    edge(5, bend, spine, overlap=.5)
    edge(5, tip, turn, short=True, overlap=.105*side)
    dark = tip + .17*side*turn + sign*rim*normal(turn)
    # Run the bevel to just beyond the far corner. A parallel shadow
    # leaves a bright rectangular cap at the top of a lifted head.
    corner = bend+(paper.minimum(5)-.5)*spine-sign*normal(spine)
    along = corner-dark
    edge(1, dark, unit(along), np.linalg.norm(along)+1.)

    # The outside elbow sits higher. Matching both elbows made a sharp
    # diamond, and a single long straight edge flattened the curl.
    outer = slope(cut, end)
    turn = direction(outer+.238)
    edge(3, cut, turn, short=True, overlap=.118*white)
    edge(3, cut+.882*white*turn, direction(outer-.077), 1.085*white,
         short=True, overlap=.18)
    return panels


def _place_edges(panels, h):
    return [pose(background(k), h.at(*center), tangent @ h.axes, width,
                 'hair_glint' if k == 5 else 'fringe')
            for k, center, tangent, width in panels]


def _outer_wedge(stacks, heads, keys, k, tip, sign):
    """Bias the next isolated wedge towards the arc without exposing its cap."""
    for i in range(k+5, len(keys)-1):
        if keys[i-1:i+2] != [background(3), background(1), background(3)]:
            continue
        wings, clearance = [], {}
        for row, h in zip(stacks, heads, strict=True):
            a, b = _seam(row[i], h)
            cut, _ = _seam(row[i+1], h)
            if (np.linalg.norm(a-cut) > 4. or (a[0]-tip[0])*sign < 35.
                    or a[1]-b[1] < 40.):
                break
            m = (a[0]-b[0])/(a[1]-b[1])*sign
            if not .28 < m < 1.2:
                break
            d = unit(np.array([-sign*(m+.11), -1.])) @ h.axes
            start = h.at(*a)
            if d[1] > -.15:
                break
            length = max(row[i]['width']*SIZE[0], (start[1]+.8)/-d[1])
            step = .5*(d+sign*ASPECT*normal(d))
            angle = round(float(np.arctan2(d[1], d[0])), 6)
            room = (start[1]-.05)/-step[1]
            clearance[angle] = min(clearance.get(angle, SIZE[0]), room)
            wings.append((start, step, d, angle, length))
        else:
            # Share the longest reach through a lift. At a steep roll,
            # shorten only the section that is already outside the card.
            reach = max(w[-1] for w in wings)
            panels = []
            for start, step, d, angle, required in wings:
                width = min(clearance[angle], reach)
                if width < required:
                    break
                panels.append(pose(background(1), start+width*step, d, width, 'fringe'))
            else:
                return i, panels


def _sweep_gain(renderer, before, after, head, field, old, front, residue):
    """Recheck exposed ink after stacking, including a displaced temple seam."""
    new = _exposure(renderer, after, front, set())
    for j, p in enumerate(after):
        if p['asset_key'] == background(5):
            y, x = np.nonzero(new == j)
            if len(x) and _printed(p, x, y, residue).any():
                return

    def ink(labels, row):
        swatches = np.array([p['asset_key'] != background(3) for p in row])
        on = (labels >= 0) & (labels < len(row))
        return on & swatches[labels.clip(0, len(row)-1)]

    a, b = ink(old, before), ink(new, after)
    added, lost = b & ~a, a & ~b
    if added.sum() < 60 or lost.sum() > .16*a.sum():
        return
    y, x = np.nonzero(a ^ b)
    uv = (np.c_[x+.5, y+.5]-head.center) @ head.axes.T
    u, v = np.rint(uv+200.).astype(int).T
    valid = (u >= 0) & (u < field.shape[1]) & (v >= 0) & (v < field.shape[0])
    # Out-of-crop pixels supply no colour evidence. Reject an excursion
    # past the lower fringe even if the colours at the crown match.
    if uv[:, 1].max() > -36. or valid.mean() < .90:
        return
    dye = field[v[valid], u[valid]]
    plus = added[y[valid], x[valid]]
    if not plus.any() or dye[plus].mean() < .78:
        return
    # No large loss of a source-supported region to buy a nicer curve.
    return np.mean((2.*dye-1.)*np.where(plus, 1., -1.))


def sweep_fringe(paper, renderer, stacks, front, heads, guards, field, budget):
    """R00. Turn a supported pair of locks together, or keep every old pose."""
    if field is None or len(stacks) < 2:
        return stacks
    keys = [p['asset_key'] for p in stacks[0]]
    pattern = [background(k) for k in (3, 5, 1, 1, 3)]
    if (any(background(i) not in keys or renderer.assets[background(i)].capacity is not None
            for i in (3, 5))
            or any([p['asset_key'] for p in row] != keys for row in stacks)):
        return stacks
    # At full budget the only donors are the two uncropped caps on a
    # distant temple. Never take an eye, costume, or tapered strand.
    borrow = len(keys)+2 > budget
    if borrow and (len(keys) > budget or keys[-2:] != [background(1)]*2):
        return stacks
    stop = len(keys)-2 if borrow else len(keys)
    labels = None
    for k in range(stop-4):
        if keys[k:k+5] != pattern:
            continue
        measurements = [_arc_shape(row, k, h) for row, h in zip(stacks, heads, strict=True)]
        if any(m is None for m in measurements) or np.ptp(measurements, axis=0).max() > 1.:
            continue
        shape = np.mean(measurements, axis=0)
        first, _, tip, _, _ = shape
        sign = np.sign(tip[0]-first[0])
        if borrow:
            anchors = [_seam(row[stop], h)[0] for row, h in zip(stacks, heads)]
            if any(sign*p[0] > -135. for p in anchors):
                continue
        if labels is None:
            labels = [_exposure(renderer, row, fore, set())
                      for row, fore in zip(stacks, front, strict=True)]
            if borrow and any(((m >= stop) & (m < len(keys))).sum() > .02*202**2
                              for m in labels):
                return stacks
            residue = _native_lettering(renderer, 5)
        neighbor = _outer_wedge(stacks, heads, keys, k, tip, sign)
        # A tighter inside shadow can hide lettering close to the ridge.
        # The geometry is chosen once for the entire linked performance.
        for roll, rim in ((.10, 3.1), (.093, 3.5), (.08, 2.8)):
            edges = _swept_edges(paper, shape, roll, rim)
            proposal = []
            for i, (row, h, guard) in enumerate(zip(stacks, heads, guards, strict=True)):
                panels = _place_edges(edges, h)
                trial = row[:k]+panels+row[k+5:stop]
                changes = list(panels)
                if neighbor:
                    index, wings = neighbor
                    trial[index+2] = wings[i]
                    changes.append(wings[i])
                if (any(not (0 <= p['x'] <= 1 and 0 <= p['y'] <= 1 and p['width'] <= 1)
                        for p in changes) or not avoids(changes, guard, renderer)):
                    break
                proposal.append(trial)
            else:
                scores = []
                for row, trial, h, old, fore in zip(stacks, proposal, heads, labels, front, strict=True):
                    gain = _sweep_gain(renderer, row, trial, h, field, old, fore, residue)
                    if gain is None or gain < -.04:
                        break
                    scores.append(gain)
                else:
                    if np.mean(scores) >= 0.:
                        return proposal
    return stacks


def _crossing_edges(track, heads):
    """Refit a bent glint when its upper panel has slid past the tip edge."""
    quads = np.array([[(sheet_quad(p)-h.center) @ h.axes.T for p in pair]
                      for pair, h in zip(track, heads, strict=True)])
    # The lower sheet presents its short edge, the upper one its long
    # edge. Read the direction from the corners so either temple works.
    lower = quads[:, 0, [0, 3]]
    upper = quads[:, 1, :2]
    tail = int(lower[0, :, 1].argmax())
    start = int(upper[0, :, 1].argmax())
    tips = lower[:, tail]
    a = lower[:, 1-tail] - tips
    b = upper[:, 1-start] - upper[:, start]
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    if (np.ptp(tips, axis=0).max() > .5 or np.ptp(a, axis=0).max() > .01
            or np.ptp(b, axis=0).max() > .01 or max(a[0, 1], b[0, 1]) > -.5):
        return
    a, b = a[0], b[0]
    side = np.sign((quads[0, 0, 1]-quads[0, 0, 0])[0])
    offsets = upper[:, start] - tips
    protrusion = offsets @ (-side*normal(a))
    if protrusion.max() < 2. or np.ptp(protrusion) < 2. or side*normal(a) @ b < .08:
        return

    # Reverse the turn. Both sheets now continue beyond the intersection
    # *inside* the lock, hiding the square end even at the canvas rim.
    toe = unit(.45*a + .55*b)
    root = unit(.7*a + .3*b)
    span = .8*np.linalg.norm(offsets, axis=1).min()
    join = tips[0] + toe*span
    origin = join-2.*root
    result = []
    for (first, second), h in zip(track, heads, strict=True):
        tip_width, root_width = first['width']*SIZE[0], second['width']*SIZE[0]
        if span < 4. or span+2. > ASPECT*tip_width:
            return
        n = side*normal(toe)
        c = tips[0]+.5*tip_width*(n+ASPECT*toe)
        # Extend the leading edge past the top so the other end of the
        # sheet does not make a new step in the crown.
        vy = (root @ h.axes)[1]
        if vy >= 0:
            return
        root_width = max(root_width, ((h.center+origin@h.axes)[1]+2.) / -vy)
        if root_width > SIZE[0]:
            return
        d = origin+.5*root_width*(root+ASPECT*side*normal(root))
        pair = [pose(first['asset_key'], h.center+c@h.axes, n@h.axes, tip_width, 'hair_glint'),
                pose(second['asset_key'], h.center+d@h.axes, side*root@h.axes, root_width, 'hair_glint')]
        if any(not (0 <= p['x'] <= 1 and 0 <= p['y'] <= 1) for p in pair):
            return
        result.append(pair)
    return result


def tuck_glints(renderer, stacks, front, heads, guards, field):
    """Keep a common bend only when every view can hide both paper ends."""
    if field is None or len(heads) < 2:
        return stacks
    pattern = [background(i) for i in (1, 3, 5, 5, 1, 3)]
    for k in range(2, len(stacks[0])-3):
        if any([p['asset_key'] for p in row[k-2:k+4]] != pattern for row in stacks):
            continue
        pairs = _crossing_edges([row[k:k+2] for row in stacks], heads)
        if not pairs:
            continue
        residue = _native_lettering(renderer, 5)
        for row, cover, pair, h, guard in zip(stacks, front, pairs, heads, guards, strict=True):
            if not avoids(pair, guard, renderer):
                break
            index = _exposure(renderer, row, cover, set())
            old = (index == k) | (index == k+1)
            ink = _exposure(renderer, pair, [], set())
            ink[index > k+1] = -1
            new = ink >= 0
            if not old.any() or new.sum() < .6*old.sum():
                break
            if any(_printed(p, *np.nonzero(ink == i)[::-1], residue).any()
                   for i, p in enumerate(pair)):
                break
            # Any extra colour must stay on the root of the previous lock
            # or its cutter, never on another strand or the forehead.
            extra = new & ~old
            if (extra & (index < k-2)).any():
                break
            prior = index == k-2
            if (extra & prior).sum() > .1*prior.sum():
                break
            y, x = np.nonzero(extra)
            if len(y):
                u, v = np.rint((np.c_[x+.5, y+.5]-h.center) @ h.axes.T + 200.).astype(int).T
                if (v.max() >= min(86, field.shape[0]) or v.min() < 0 or u.min() < 0 or u.max() >= field.shape[1]
                        or field[v, u].mean() < .9):
                    break
        else:
            stacks = [row[:k]+pair+row[k+2:] for row, pair in zip(stacks, pairs, strict=True)]
    return stacks


def _square_part(layer, index, layers, labels):
    """Measure a straight-sided white slot that ends abruptly inside the crown."""
    o, t, n = _paper_edge(layer)
    if t[1] > 0:
        t = -t
    length = SIZE[0] * layer['width']
    tip = o - .5 * length * t
    # Walk from the tip up the leading edge. Read the sheet just inside
    # and the width of the white cutter just outside, in the same basis.
    depth = np.r_[-2, 2:39]
    xy = tip + np.arange(int(length))[:, None, None] * t - depth[None, :, None] * n
    x, y = np.int32(np.floor(xy)).transpose(2, 0, 1)
    inside = (x >= 0) & (y >= 0) & (x < labels.shape[1]) & (y < labels.shape[0])
    ids = np.full_like(x, -1)
    ids[inside] = labels[y[inside], x[inside]]
    white = np.flatnonzero([p['asset_key'] == background(3) for p in layers[:index]])
    widths = np.logical_and.accumulate(np.isin(ids[:, 1:], white), axis=1).sum(1)
    visible = np.flatnonzero((ids[:, 0] == index) & (widths > 1))
    if not len(visible):
        return None
    stop = visible[-1]
    if stop < 54 or stop + 4 >= len(widths) or not inside[stop + 3, 1]:
        return None
    # A natural fork has a decreasing opening here. Keep it as drawn.
    band = widths[stop - 37:stop - 2]
    width = np.median(band)
    if not 12 <= width <= 30 or np.ptp(band) > 7:
        return None
    return tip + t * stop, t, n, width, stop


def _root_panels(paper, renderer, gap, width, labels, index, mask):
    root, t, n, _, stop = gap
    reach = min(3.7 * width, stop - 10.)
    parts = []
    for span, fraction in ((reach, .56), (.48 * reach, 1.)):
        slope = fraction * (width + 3.) / span
        d, inward = unit(t - slope * n), unit(n + slope * t)
        # Cover the open part plus a few pixels already under the crown.
        length = (span + 5.) * np.hypot(1., slope)
        p = paper._edge(1, root - span * t, d, inward, -.5, length, 2., 'fringe')
        if not p:
            return None
        parts.append(p)
    # Do not leak past the root, onto bare skin or another separated tip.
    cover = _exposure(renderer, parts, [], set()) >= 0
    if np.any(cover & (mask > 0)):
        return None
    y, x = np.nonzero(cover & (labels < index))
    if not len(x) or (labels[y, x] < 0).any():
        return None
    delta = np.c_[x + .5, y + .5] - root
    along, depth = delta @ t, delta @ (-n)
    if (along.min() < -reach - 2 or along.max() > 5 or depth.min() < -2
            or depth.max() > width + 4):
        return None
    return parts


def soften_part(paper, renderer, stacks, front, masks, budget):
    """Turn a square notch into two tangents, using the same gap in every pose."""
    kept = set()
    labels = [_exposure(renderer, row, fore, kept)
              for row, fore in zip(stacks, front, strict=True)]
    if len(kept) + 2 > budget:
        return stacks
    order = sorted(kept)
    for k, i in enumerate(order):
        if any(row[i]['asset_key'] != background(1) for row in stacks):
            continue
        gaps = [_square_part(row[i], i, row, m)
                for row, m in zip(stacks, labels, strict=True)]
        if any(g is None for g in gaps):
            continue
        width = np.median([g[3] for g in gaps])
        results = []
        for row, m, guard, g in zip(stacks, labels, masks, gaps, strict=True):
            cap = _root_panels(paper, renderer, g, width, m, i, guard)
            if not cap:
                break
            layers = [row[j] for j in order]
            layers[k:k] = cap
            results.append(layers)
        else:
            return results
    return stacks


def clean_fringe(paper, renderer, stacks, front, masks, budget):
    """Recycle fully hidden sheets to cover lettering without changing a tip."""
    if renderer.assets[background(6)].rgba[:, :, 3].min() < 1.:
        return stacks
    used = set()
    labels = [_exposure(renderer, layers, fore, used)
              for layers, fore in zip(stacks, front, strict=True)]
    kept = sorted(used)
    residue = _native_lettering(renderer)
    requests = []
    for i in kept:
        if any(layers[i]['asset_key'] != background(6) for layers in stacks):
            continue
        samples = []
        for layers, m in zip(stacks, labels, strict=True):
            y, x = np.nonzero(m == i)
            samples.append((x, y, _printed(layers[i], x, y, residue)))
        total = sum(int(m.sum()) for _, _, m in samples)
        if total:
            requests.append((total, i, samples))
    additions = {}
    minimum = paper.minimum(6)
    for _, i, samples in sorted(requests, reverse=True):
        if len(kept) + len(additions) >= budget:
            break
        # Check the worst exposure first. Angles and offsets stay fixed
        # across a pan, including the intermediate blink poses.
        order = sorted(range(len(stacks)), key=lambda j: -int(samples[j][2].sum()))
        for options in _lining_options():
            pack = [None] * len(stacks)
            for j in order:
                overlay = _lining(stacks[j][i], *options, minimum)
                if overlay is None or not _clean_lining(
                        overlay, labels[j], i, samples[j], masks[j], renderer, residue):
                    break
                pack[j] = overlay
            else:
                additions[i] = pack
                break
    result = []
    for j, layers in enumerate(stacks):
        row = []
        for i in kept:
            row.append(layers[i])
            if i in additions:
                row.append(additions[i][j])
        result.append(row)
    return result


def _lining_options():
    for tilt in (.08, 0., .14):
        for inset in (.15, .2, .10, .25):
            for stretch in (1., 1.24, 1.6, .82):
                yield inset, stretch, tilt
