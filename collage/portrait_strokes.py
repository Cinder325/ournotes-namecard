"""R00/R09/R10/R35/R42: fit source facial strokes with complete native planes."""

import math
from collections import Counter

import cv2
import numpy as np

from .limits import SizeLimits
from .part_cleanup import _ink
from .primitives import choose_background_pair, composite_bundle, rectangle_layers
from .refine import InsertionContext
from .source_nose import observed_nose


def _band(shape, points, thickness):
    mask = np.zeros(shape, np.uint8)
    cv2.polylines(mask, [np.rint(points).astype(np.int32)], False, 1, thickness)
    return mask > 0


def _axis_mark(mask):
    y, x = np.nonzero(mask)
    if len(x) < 4:
        return []
    points = np.column_stack((x, y)).astype(np.float32)
    center, axes = cv2.PCACompute(points, mean=None)
    axis = axes[0]
    lo, hi = np.quantile((points - center) @ axis, [.05, .95])
    return [(center[0] + lo * axis, center[0] + hi * axis)]


def _tapered_mark(renderer, dark, paper, center, length, thickness, angle, limits):
    """One corner of a dark sheet, cut diagonally by a single real paper."""
    w, h = renderer.width, renderer.height
    aspect = renderer.assets[dark].rgba.shape[0] / renderer.assets[dark].rgba.shape[1]
    paper_aspect = renderer.assets[paper].rgba.shape[0] / renderer.assets[paper].rgba.shape[1]
    width = max(limits.minimum(dark)*w, length+2, (thickness+2)/aspect)
    corners = np.array([[0, 0], [width, 0], [0, width*aspect], [width, width*aspect]])
    slope = math.atan2(thickness, length)
    tangent = np.array([math.cos(slope), -math.sin(slope)])
    inward = np.array([-tangent[1], tangent[0]])
    edge = thickness * inward[1]
    along = corners @ tangent
    paper_width = max(limits.minimum(paper)*w, np.ptp(along)+4,
                      ((corners @ inward).max()-edge+2)/paper_aspect)
    paper_center = tangent * (along.max()+along.min())/2 + inward * (edge+paper_width*paper_aspect/2)
    rad = math.radians(angle)
    transform = np.array([[math.cos(rad), math.sin(rad)], [-math.sin(rad), math.cos(rad)]])
    origin = center - transform @ np.array([length/2, thickness/3])
    poses = []
    for key, position, span, turn in ((dark, corners[-1]/2, width, angle),
                                      (paper, paper_center, paper_width, angle+math.degrees(slope))):
        x, y = (origin + transform @ position) / (w, h)
        poses.append(dict(asset_key=key, width=span/w, x=x, y=y, angle=turn))
    return poses


def _fit(renderer, layers, target, segments, subject, guard, sizes, role, limit, *,
         fine=False, stroke_widths=None, join_strokes=False):
    """Fit connected marks to source support, scoring the composited ink."""
    assets = renderer.assets
    black, paper = choose_background_pair(assets)
    w, h = renderer.width, renderer.height
    limits = SizeLimits(assets, sizes)
    allowed = cv2.dilate(target.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    weights = np.where(target, 1., np.where(allowed, -.28, -2.0))
    widths = stroke_widths or ((1.4, 2., 2.8) if fine else (2., 3.5, 5., 7.))
    result = list(layers)
    for start, end in segments:
        cost = 2 if fine else 3
        if len(result) + cost > limit:
            break
        vector = end - start
        length = max(3., float(np.linalg.norm(vector)))
        if not np.any(vector):
            continue
        tangent = vector / np.linalg.norm(vector)
        normal = np.array([-tangent[1], tangent[0]])
        angle = -math.degrees(math.atan2(tangent[1], tangent[0]))
        center = (start + end) / 2
        width = max(limits.minimum(black), limits.minimum(paper) / 1.07, (length + 5.) / w)
        depths = {0, len(result)}
        if fine or join_strokes:
            depths.update(i for i in range(1, len(result))
                          if result[i]['component_role'] != result[i-1]['component_role']
                          and (join_strokes or result[i]['component_role'] in
                               ('expression_iris', 'colour_mass', 'lip_line')))
        if fine and join_strokes:
            # Earlier paper can act as the cover for a missing junction.
            # Try around the nearby physical layers, including within one role.
            nearby = []
            for i, pose in enumerate(result):
                raster = renderer.raster(pose)
                if raster:
                    l, t, r, b = raster[0]
                    if l-5 <= center[0] <= r+5 and t-5 <= center[1] <= b+5:
                        nearby.append(i)
            if nearby:
                depths.update(nearby[j] for j in np.linspace(0, len(nearby)-1, min(7, len(nearby))).astype(int))
        context = InsertionContext(renderer, result, depths)
        ink = _ink(context.base)
        used = Counter(pose['asset_key'] for pose in result)
        if any(assets[key].capacity is not None and used[key] + count > assets[key].capacity
               for key, count in ((black, 1), (paper, cost-1))):
            break
        best = None
        for offset in (0., -2., 2.):
            for thickness in widths:
                origin = center + offset * normal
                tilts = (0., -10., 10.) if fine else (0.,)
                variants = ((turn+tilt, mirror) for tilt in tilts for turn in (0., 180.)
                            for mirror in ((False, True) if fine or join_strokes else (False,)))
                for turn, reflect in variants:
                    if fine:
                        poses = _tapered_mark(renderer, black, paper, origin, length+1.5,
                                              thickness, angle+turn, limits)
                    else:
                        poses = rectangle_layers(assets, black, paper, origin,
                                                 length+1.5, thickness, angle+turn, width, (w, h))
                    if reflect:
                        radians = math.radians(angle+turn)
                        mirror_normal = np.array([math.sin(radians), math.cos(radians)])
                        for pose in poses:
                            xy = np.array([pose['x'] * w, pose['y'] * h])
                            xy -= 2 * ((xy-origin) @ mirror_normal) * mirror_normal
                            pose['x'], pose['y'] = xy / (w, h)
                            pose['angle'] = 2*(angle+turn) - pose['angle']
                    if any(not (0 <= p['x'] <= 1 and 0 <= p['y'] <= 1 and p['width'] <= 1) for p in poses):
                        continue
                    choices = (poses, poses[:1]) if fine and join_strokes else (poses,)
                    for drawn in choices:
                        bundle = composite_bundle(renderer, drawn)
                        for depth in sorted(depths):
                            patch = context.composite_patch(bundle, depth)
                            if patch is None:
                                continue
                            (x, y, right, bottom), image = patch[:2]
                            region = np.s_[y:bottom, x:right]
                            before = context.base[region]
                            if (fine or join_strokes) and np.abs(image-before)[guard[region]].max(initial=0.) > .001:
                                continue
                            dark = _ink(image)
                            local_ink = ink[region]
                            erased = local_ink & ~dark
                            forbidden_loss = (erased & ~allowed[region]) if join_strokes else erased
                            if forbidden_loss.any() or (dark & guard[region] & ~local_ink).any():
                                continue
                            new = dark & ~local_ink
                            if (new & ~allowed[region]).sum() > 4:
                                continue
                            outside = ~subject[region]
                            texture = np.maximum(0., before.min(2) - image.min(2))
                            paper_change = float(texture[outside].sum())
                            gain = float(weights[region][new].sum())
                            if join_strokes:
                                gain -= 1.5 * float((erased & target[region]).sum())
                            # Use visible paper texture to break a tie between
                            # equally legible candidates for a faint stroke.
                            score = (gain, -paper_change) if fine else (gain - .20*paper_change, 0.)
                            if score[0] >= 4. and (best is None or score > best[0]):
                                best = score, depth, drawn
        if best is not None:
            _, depth, poses = best
            addition = [dict(p, uid=f'STROKE_{role}_{len(result)}_{i}', component_role=role,
                             purpose='whole_native_source_contour') for i, p in enumerate(poses)]
            result[depth:depth] = addition
    return result


def source_face_strokes(renderer, source, subject, analysis, irises, sizes, budget, guard):
    """Construct both eyes jointly and preserve their actual gaze offsets."""
    eye_features = sorted((f for f in analysis['features'] if f['role'] == 'eye'),
                          key=lambda f: f['center'][0])
    if len(eye_features) != 2 or budget < 18:
        return [], {'accepted': False, 'reason': 'insufficient paired eye evidence or budget'}
    gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
    points = analysis['keypoints']
    landmarks = sorted((points[11:17], points[17:23]), key=lambda eye: float(eye[:, 0].mean()))
    local_dark = cv2.GaussianBlur(gray, (0, 0), 3.2) - gray
    layers = []
    observations = []
    yy, xx = np.indices(subject.shape)
    for eye, feature, iris in zip(landmarks, eye_features, irises):
        a, mid, b, lower_right, lower_mid, lower_left = eye[:, :2]
        control = 2 * mid - .5 * (a + b)
        t = np.linspace(0, 1, 4)[:, None]
        upper = (1-t)**2*a + 2*(1-t)*t*control + t*t*b
        upper_band = _band(subject.shape, upper, 11)
        upper_ink = upper_band & subject & (local_dark > .025)
        # Measure against observed dark pixels at the lid. The interpolated
        # landmarks propose segments, they do not add target ink on their own.
        mask = np.zeros(subject.shape, np.uint8)
        cv2.fillConvexPoly(mask, np.rint(iris['polygon']).astype(np.int32), 1)
        inside = (mask > 0) & feature['support']
        values = gray[inside]
        if len(values) < 12 or upper_ink.sum() < 8:
            return [], {'accepted': False, 'reason': 'weak contrast in one eye'}
        dark_pupil = inside & (gray <= np.quantile(values, .31)) & ~_band(subject.shape, upper, 7)
        py, px = np.nonzero(dark_pupil)
        if len(py) < 4 or np.quantile(values, .78) - np.quantile(values, .22) < .035:
            return [], {'accepted': False, 'reason': 'no compact pupil contrast in one eye'}
        # Select a compact source-dark window away from the upper lashes.
        # The full dark connected component may span the entire iris.
        eye_span = float(np.linalg.norm(b - a))
        pupil_radius = float(np.clip(eye_span * .09, 3., 8.))
        density = cv2.GaussianBlur(dark_pupil.astype(np.float32), (0, 0), pupil_radius / 2)
        anchor = np.average(np.column_stack((px, py)), axis=0, weights=.05 + local_dark[py, px].clip(0))
        proximity = np.hypot(px - anchor[0], py - anchor[1]) / eye_span
        peak = int(np.argmax(density[py, px] - .25 * proximity))
        disk = (xx - px[peak]) ** 2 + (yy - py[peak]) ** 2 <= pupil_radius ** 2
        pupil = dark_pupil & disk
        lower = np.array([lower_left, lower_mid, lower_right])
        lower_ink = _band(subject.shape, lower, 7) & subject & (local_dark > .025)
        target = upper_ink | pupil | lower_ink
        segments = _axis_mark(pupil) + list(zip(upper[:-1], upper[1:])) + _axis_mark(lower_ink)
        layers = _fit(renderer, layers, target, segments, subject, guard, sizes,
                      'player_eyes', min(budget, len(layers) + 15))
        observations.append((upper_ink, pupil))
    ink = _ink(renderer.render(layers))
    evidence = [{'lid_recall': float(ink[lid].mean()), 'pupil_recall': float(ink[pupil].mean()) if pupil.any() else 0.}
                for lid, pupil in observations]
    accepted = all(row['lid_recall'] >= .25 and row['pupil_recall'] >= .18 for row in evidence)
    return (layers if accepted else []), {'accepted': accepted, 'eyes': evidence}


def source_detail_strokes(renderer, layers, source, subject, analysis, sizes, budget, guard, role):
    """Offer only source-supported mouth, nose or jaw marks."""
    gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
    contrast = cv2.GaussianBlur(gray, (0, 0), 3.2) - gray
    points = analysis['keypoints']
    if role == 'nose':
        polygon, _ = observed_nose(source, points)
        if polygon is None:
            return layers
        mask = np.zeros(subject.shape, np.uint8)
        cv2.fillConvexPoly(mask, np.rint(polygon).astype(np.int32), 1)
        target = mask > 0
        segments = _axis_mark(target)
    elif role == 'mouth':
        feature = next((f for f in analysis['features'] if f['role'] == 'mouth'), None)
        if feature is None:
            return layers
        target = feature['support'] & (contrast > .018)
        segments = _axis_mark(target)
    else:
        jaw = points[:5, :2]
        target = _band(subject.shape, jaw, 11) & subject & (contrast > .025)
        segments = list(zip(jaw[:-1], jaw[1:]))
    return _fit(renderer, layers, target, segments, subject, guard, sizes, role, budget)
