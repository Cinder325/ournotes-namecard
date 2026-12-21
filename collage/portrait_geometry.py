"""R00/R35. Geometry shared by the source portrait and the lightweight card worker."""
import math

import cv2
import numpy as np


def _clip_rect_edge(assets, asset_key, point_xy, width, angle_deg, keep_outward_dir, canvas):
    """Place a rotated rectangle so its edge facing keep_outward_dir passes through point_xy."""
    w, h = canvas
    sh, sw = assets[asset_key].rgba.shape[:2]
    rw = width * w
    rh = rw * sh / sw
    rad = math.radians(angle_deg)
    ux = np.array([math.cos(rad), -math.sin(rad)])
    uy = np.array([math.sin(rad), math.cos(rad)])
    direction = np.asarray(keep_outward_dir, float)
    norm = float(np.linalg.norm(direction))
    if norm > 1e-6:
        direction /= norm
    best_n, half_d = max([(ux, rw / 2), (-ux, rw / 2), (uy, rh / 2), (-uy, rh / 2)],
                         key=lambda item: float(np.dot(item[0], direction)))
    center = np.asarray(point_xy, float) - best_n * half_d
    return dict(asset_key=asset_key, x=float(center[0] / w), y=float(center[1] / h),
                width=float(width), angle=float(angle_deg))


def _head_axes(hints):
    eyes = sorted((f['center'] for f in hints.get('features', ()) if f['role'] == 'eye'),
                  key=lambda p: p[0])
    if 'keypoints' not in hints or 'face' not in hints:
        return None
    if len(eyes) == 2:
        left, right = np.asarray(eyes)
        gap = np.linalg.norm(right - left)
        return ((left + right) / 2, (right - left) / gap, gap) if gap >= 5 else None
    box = hints.get('face_box')
    if len(eyes) != 1 or box is None:
        return None
    # In profile, estimate the head scale from the detected face. Only the
    # visible eye defines tilt, since a hidden eye has no reliable position.
    points = np.asarray(hints['keypoints'])
    if points.shape != (28, 3):
        return None
    eye = min((points[11:17], points[17:23]), key=lambda g: np.linalg.norm(g[:, :2].mean(0)-eyes[0]))
    left, right = eye[[0, 2], :2]
    if left[0] > right[0]:
        left, right = right, left
    span = np.linalg.norm(right - left)
    if span < 4 or min(eye[[0, 2], 2]) < .28 or right[0]-left[0] < .72*span:
        return None
    across = (right-left)/span
    bx, _, width, height = box
    gap = max(5., width*.43, height*.27)
    center = np.asarray(eyes[0]) + across * np.clip(bx+width*.5-eyes[0][0], -.58*gap, .58*gap)
    return center, across, gap


def _expression_guard(renderer, layers, canvas, hints):
    native=(renderer.width,renderer.height)
    mask=np.zeros(canvas.shape[:2],bool)
    for feature in hints.get('features',()):
        mask |= cv2.resize(feature['support'].astype(np.uint8),native,
                           interpolation=cv2.INTER_NEAREST)>0
    if 'reserved_accessory' in hints:
        mask |= cv2.resize(hints['reserved_accessory'].astype(np.uint8),native,
                           interpolation=cv2.INTER_NEAREST)>0
    mask=cv2.dilate(mask.astype(np.uint8),np.ones((5,5),np.uint8))>0
    # Coloured insets can borrow the paper and ink of lower layers. Keep their
    # actual visible footprint, including the spaces inside their letters.
    transparency=np.ones(mask.shape,np.float32)
    for pose in reversed(layers):
        raster=renderer.raster(pose)
        if raster is None:
            continue
        (l,t,r,b),rgba=raster
        if pose.get('component_role') in ('side_accent','costume_accent','gesture_accent'):
            if renderer.assets[pose['asset_key']].kind=='stamp':
                mask[t:b,l:r] |= transparency[t:b,l:r]*rgba[:,:,3]>.12
        transparency[t:b,l:r]*=1-rgba[:,:,3]
    return mask


def eye_apertures(keypoints, *, eye_indices=(0, 1)):
    points=np.asarray(keypoints,float)
    eyes=sorted((points[11:17],points[17:23]),key=lambda eye:float(eye[:,0].mean()))
    outer=[];inner=[]
    for index in eye_indices:
        eye = eyes[index]
        # The three upper landmarks describe a curved lid, not a triangular
        # peak. A five-point quadratic arc buys contour detail with only two
        # extra physical supporting edges. Source eyelash thickness belongs
        # mainly above this arc, instead of an equally thick lower outline.
        a,m,b=eye[:3,:2];u=(b-a)/np.linalg.norm(b-a);v=np.array([-u[1],u[0]])
        t=np.linspace(0,1,5)[:,None];control=2*m-(a+b)/2
        upper=(1-t)**2*a+2*t*(1-t)*control+t*t*b
        height=float(np.ptp(eye[:,1]));out=upper-v*(height*.12*np.sin(np.pi*t))
        lower=eye[3:6,:2][::-1]
        poly=cv2.convexHull(np.vstack((out,lower)).astype(np.float32))[:,0]
        inner_upper=upper+v*(height*.065)
        inner_upper[0]+=u*1.5;inner_upper[-1]-=u*1.5
        inner_lower=lower-v*1.1
        sclera=cv2.convexHull(np.vstack((inner_upper,inner_lower)).astype(np.float32))[:,0]
        # Oblique eyes can put a nominal inset point past a canthus.
        # Intersect the analysis polygons and inset the shared edges slightly.
        visible_area,visible=cv2.intersectConvexConvex(poly,sclera)
        if visible is None or visible_area<20:raise ValueError('Source eye white has insufficient supported area')
        sclera=visible[:,0]
        centre=sclera.mean(0)
        sclera=(centre+(sclera-centre)*.995).astype(np.float32)
        outer.append(poly);inner.append(sclera)
    return outer,inner
