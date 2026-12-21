"""R00/R07/R09/R10/R35/R42: source-supported nose with counted native covers.

Landmark 23 bounds a search, rather than inventing a nose at that point.
The observed dark component supplies the polygon. Whole black and ruled-paper
objects must reproduce it without erasing existing facial ink.
"""
import cv2
import numpy as np

from .assets import validate_stock
from .convex_parts import compile_convex_part, outset_convex
from .part_cleanup import _ink, remove_fully_hidden
from .primitives import choose_background_pair
from .render import Renderer


def observed_nose(source, keypoints):
    points = np.asarray(keypoints, float)
    if points.shape != (28, 3) or points[23, 2] < .65:
        return None, {'status': 'unsupported_landmark'}
    h, w = source.shape[:2]
    eye_centres = [points[11:17, :2].mean(0), points[17:23, :2].mean(0)]
    gap = float(np.linalg.norm(eye_centres[1] - eye_centres[0]))
    at = points[23, :2]
    radius = max(5, round(gap * .10))
    x0, y0 = np.maximum(0, np.rint(at).astype(int) - radius)
    x1, y1 = np.minimum([w, h], np.rint(at).astype(int) + radius + 1)
    if x1 <= x0 or y1 <= y0:
        return None, {'status': 'landmark_outside_source'}
    gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)[y0:y1, x0:x1]
    candidate = np.uint8(gray < float(np.median(gray)) - .07)
    count, labels, stats, centres = cv2.connectedComponentsWithStats(candidate)
    proposals = []
    for i in range(1, count):
        x, y, bw, bh, area = stats[i]
        distance = float(np.linalg.norm(centres[i] + [x0, y0] - at))
        if not 4 <= area <= gap * gap * .015 or distance > gap * .07:
            continue
        # A touching ROI edge can be part of an eyelash, not a compact nose.
        if x == 0 or y == 0 or x + bw == x1-x0 or y + bh == y1-y0:
            continue
        ys, xs = np.nonzero(labels == i)
        hull = cv2.convexHull(np.column_stack((xs+x0, ys+y0)).astype(np.float32))
        polygon = cv2.approxPolyDP(hull, max(.75, gap*.009), True)[:, 0]
        if len(polygon) < 3 or cv2.contourArea(polygon) < cv2.contourArea(hull)*.7:
            continue
        proposals.append((distance, polygon, int(area)))
    if not proposals:
        return None, {'status': 'no_compact_source_contrast'}
    _, polygon, area = min(proposals, key=lambda p:p[0])
    return polygon, {'status': 'source_supported', 'landmark': points[23].tolist(),
        'source_component_pixels': area, 'polygon': polygon.tolist(),
        'source_rgb_modified': False}


def insert_source_nose(assets, layers, source, keypoints, sizes, *, budget=200):
    if not len(layers) <= budget <= 200:
        raise ValueError('Actual native layers must fit the bounded budget')
    h, w = source.shape[:2]
    renderer = Renderer(assets, w, h)
    before = renderer.render(layers)
    polygon, report = observed_nose(source, keypoints)
    report.update(accepted=False, aesthetic_approved=False)
    if polygon is None:
        return list(layers), before, report
    black, paper = choose_background_pair(assets)
    # Convex compilation is only a proposal. Full-scene replay below decides
    # whether its large real covers fit beside the eyes and mouth.
    target = np.zeros((h,w), np.uint8)
    cv2.fillConvexPoly(target, np.rint(polygon).astype(np.int32), 1)
    tolerance = cv2.dilate(target, np.ones((3,3),np.uint8)) > 0
    protected = _ink(before) & ~tolerance
    roles = ('mouth','symbolic_eyes','brows','hair')
    depths = sorted({0,len(layers),*(next((i for i,p in enumerate(layers)
        if p.get('component_role')==role),len(layers)) for role in roles)})
    best = None
    rejected = []
    for outset in (0., .35, .7):
      proposed, compiler = compile_convex_part(assets,
        {'asset_key':black, 'polygon':outset_convex(polygon,outset)},
        paper, sizes, (w,h), compact_papers=True)
      proposed, _, cleanup = remove_fully_hidden(renderer, proposed)
      if len(layers)+len(proposed)>budget:
        rejected.append(dict(outset=outset,reason='insufficient_actual_layer_budget'))
        continue
      for depth in depths:
        group = [dict(p,uid=f'SOURCE_NOSE{i:02d}',component_role='nose')
            for i,p in enumerate(proposed)]
        trial = [dict(p) for p in layers[:depth]]+group+[dict(p) for p in layers[depth:]]
        for z,p in enumerate(trial):p['z']=z
        image = renderer.render(trial)
        ink = _ink(image)
        changed = float(np.abs(image-before)[protected].max()) if protected.any() else 0.
        spill = int((ink & ~_ink(before) & ~tolerance).sum())
        coverage = float(ink[target>0].mean())
        if changed > .01 or spill > 3 or coverage < .75:
            rejected.append(dict(depth=depth,outset=outset,protected_rgb_delta=changed,
                new_stray_ink_pixels=spill,source_nose_coverage=coverage))
            continue
        # Quiet paper, not merely a passing local black polygon.
        texture = float(np.abs(image-before)[~(protected|tolerance)].sum())
        score = coverage*100-texture*.01
        if best is None or score > best[0]:
            best=(score,trial,image,depth,coverage,texture,spill,
                dict(outset=outset,compiler=compiler,cleanup=cleanup,native_layers=len(proposed)))
    report.update(evaluated_depths=depths,rejected_depths=rejected)
    if best is None:
        report['reason']='native_covers_interfere_or_nose_occluded'
        return list(layers),before,report
    _,trial,image,depth,coverage,texture,spill,details=best
    validate_stock(trial,assets)
    report.update(accepted=True,depth=depth,source_nose_coverage=coverage,
        existing_ink_rgb_preserved=True,new_stray_ink_pixels=spill,
        quiet_area_rgb_change=texture,**details)
    return trial,image,report
