"""Offline single-portrait tracking. All drawing is replayed from native layers."""
from dataclasses import dataclass
import math

import cv2
import numpy as np


def aligned_frame(bgr):
    """Match the standard portrait detector's white 384 x 216 input."""
    h, w = bgr.shape[:2]
    scale = min(384/w, 216/h)
    sw, sh = max(1, round(w*scale)), max(1, round(h*scale))
    x, y = (384-sw)//2, (216-sh)//2
    out = np.full((216,384,3),255,np.uint8)
    out[y:y+sh,x:x+sw] = cv2.resize(bgr,(sw,sh),interpolation=cv2.INTER_AREA)
    return out


def homogeneous(affine):
    return np.vstack((affine,[0.,0.,1.]))


@dataclass
class Motion:
    kind: str
    matrix: np.ndarray
    support: int = 0
    error: float = 0.
    local: float = 0.


def estimate_motion(first, second):
    """Measure a similarity from verified forward/backward tracks.

    The aligned difference is measured on the input only. It never serves
    as an output image or as an extra uncounted texture.
    """
    identity = np.eye(3)
    delta = cv2.absdiff(first,second)
    if delta.mean() < .85 and np.count_nonzero(delta.max(2)>17)<18:
        return Motion('hold',identity)
    a,b = [cv2.cvtColor(x,cv2.COLOR_BGR2GRAY) for x in (first,second)]
    corners = cv2.goodFeaturesToTrack(a,260,.006,5,blockSize=5)
    if corners is None or len(corners)<6:
        return Motion('reset',identity)
    opts=dict(winSize=(19,19),maxLevel=3)
    nxt,ok,_ = cv2.calcOpticalFlowPyrLK(a,b,corners,None,**opts)
    back,reverse,_ = cv2.calcOpticalFlowPyrLK(b,a,nxt,None,**opts)
    good = ((ok & reverse).ravel()>0)&(np.linalg.norm((back-corners)[:,0],axis=1)<1.)
    if good.sum()<6:
        return Motion('reset',identity)
    affine,inliers = cv2.estimateAffinePartial2D(corners[good],nxt[good],
        method=cv2.RANSAC,ransacReprojThreshold=1.65,maxIters=800)
    if affine is None or inliers.sum()<max(6,.57*good.sum()):
        return Motion('reset',identity)
    n = int(inliers.sum())
    scale = np.linalg.norm(affine[0,:2])
    turn = abs(math.atan2(affine[1,0],affine[0,0]))
    if not .82<scale<1.22 or turn>.26:
        return Motion('reset',identity,n)
    h,w = a.shape
    source = cv2.warpAffine(first,affine,(w,h),borderMode=cv2.BORDER_REPLICATE)
    inside = cv2.warpAffine(np.ones_like(a),affine,(w,h))>0
    active = inside & ((source.min(2)<242)|(second.min(2)<242))
    err = cv2.absdiff(source,second).astype(np.float32).mean(2)
    err[~inside] = 0
    average = float(err[active].mean()) if active.any() else 0.
    # Small mouth or eyelid changes are easily lost in the global average.
    local = float(cv2.boxFilter(err,-1,(14,14))[8:-8,8:-8].max())
    kind = 'track'
    if average>15:
        kind = 'reset'
    elif average>5.5 or local>21:
        kind = 'expression'
    return Motion(kind,homogeneous(affine),n,round(average,3),round(local,3))


def segments(frames):
    """Align to an anchor, never integrate frame-to-frame drift."""
    start = 0
    reason = 'start'
    while start<len(frames):
        stop = start+1
        while stop<len(frames):
            m = estimate_motion(frames[start],frames[stop])
            if m.kind not in ('hold','track'):
                break
            stop += 1
        key = (start+stop-1)//2
        motions = [estimate_motion(frames[key],f) for f in frames[start:stop]]
        if any(m.kind not in ('hold','track') for m in motions):
            key = start
            motions = [estimate_motion(frames[key],f) for f in frames[start:stop]]
        yield start,key,motions,reason
        if stop<len(frames):
            reason = m.kind
        start = stop


def replay_poses(layers, matrix, size=(816,459)):
    """Map a complete assembly including all masks, using native pixel centres."""
    scale = float(np.linalg.norm(matrix[0,:2]))
    turn = math.degrees(math.atan2(matrix[1,0],matrix[0,0]))
    poses = []
    for layer in layers:
        point = np.array([layer['x'],layer['y']])*size
        x,y = (matrix[:2,:2]@point+matrix[:2,2])/size
        if not (-1e-9<=x<=1+1e-9 and -1e-9<=y<=1+1e-9):
            raise ValueError('Transformed layer leaves the canvas')
        poses.append(dict(layer,x=max(0.,min(float(x),1.)),y=max(0.,min(float(y),1.)),
                          angle=layer['angle']-turn,width=layer['width']*scale))
    return poses


def solve_view(layers, framing, motions, limits):
    """Combine detector crop and source motion with one shared feasible zoom.

    Scale about card centre. Constrain the whole assembly, never clamp
    individual covers, which would expose a sticker behind a pupil.
    """
    size = np.array([816.,459.])
    center = size/2
    fit = homogeneous(framing)
    native = np.diag([816/384,816/384,1])
    mapping = native@fit
    matrices = np.array([mapping@m.matrix@np.linalg.inv(mapping) for m in motions])
    floor = max(limits.minimum(p['asset_key'])/p['width'] for p in layers)
    ceiling = 1/max(p['width'] for p in layers)
    points = np.array([[p['x'],p['y']] for p in layers])*size
    for amount in (1.,.86,.7,.55,.4,.25,0.):
        trial = np.eye(3)+amount*(matrices-np.eye(3))
        scales = np.linalg.norm(trial[:,0,:2],axis=1)
        zoom = max(1.,floor/scales.min())
        if zoom*scales.max()>ceiling+1e-9:
            continue
        trial[:,:2,:] *= zoom
        trial[:,:2,2] += (1.-zoom)*center
        all_points = points@trial[:,:2,:2].transpose(0,2,1)+trial[:,None,:2,2]
        lo = -all_points.min(axis=1)
        hi = size-all_points.max(axis=1)
        if (lo>hi+1e-7).any():
            continue
        shift = np.clip(np.zeros_like(lo),lo,hi)
        if abs(shift).max()>16:
            continue
        trial[:,:2,2] += shift
        return trial,amount
    raise ValueError('No feasible assembly transform')

def verify_projection(reference, rendered, matrix):
    """Look for newly exposed donors, not ordinary resampling of thin strokes."""
    h,w = reference.shape[:2]
    prediction = cv2.warpAffine(reference,matrix[:2],(w,h),borderValue=(1.,1.,1.))
    def ink(image):
        return (image.mean(2)<.62)|(np.ptp(image,2)>.22)
    expected = ink(prediction)
    actual = ink(rendered)
    kernel = np.ones((5,5),np.uint8)
    spill = actual & (cv2.dilate(expected.astype(np.uint8),kernel)==0)
    loss = expected & (cv2.dilate(actual.astype(np.uint8),kernel)==0)
    # Prefer undisturbed layout. Only shift toward exposed card edges.
    _,_,stats,_ = cv2.connectedComponentsWithStats(spill.astype(np.uint8))
    shift = np.zeros(2)
    for x,y,bw,bh,area in stats[1:]:
        if area<9:
            continue
        if x==0 and bw<w*.10:
            shift[0] = min(shift[0],-bw-1.)
        elif x+bw==w and bw<w*.10:
            shift[0] = max(shift[0],bw+1.)
        elif y==0 and bh<h*.10:
            shift[1] = min(shift[1],-bh-1.)
        elif y+bh==h and bh<h*.10:
            shift[1] = max(shift[1],bh+1.)
    return int(spill.sum()),int(loss.sum()),shift


def project_shot(renderer, layers, framing, motions, limits):
    """One correction for the entire shot prevents a discontinuous camera jump."""
    reference = renderer.render(layers)
    for strength in (1.,.65,.35,0.):
        subset = [Motion(m.kind,np.eye(3)+strength*(m.matrix-np.eye(3))) for m in motions]
        matrices,amount = solve_view(layers,framing,subset,limits)
        adjustments = []
        for attempt in range(2):
            result = []
            shifts = []
            seen = {}
            for m in matrices:
                address = m.tobytes()
                if address in seen:
                    result.append(seen[address])
                    continue
                poses = replay_poses(layers,m)
                image = renderer.render(poses)
                spill,lost,shift = verify_projection(reference,image,m)
                if shift.any() or spill>48 or lost>65:
                    if not shift.any() or attempt:
                        break
                    shifts.append(shift)
                result.append((poses,image,dict(matrix=m.tolist(),spill=spill,lost=lost)))
                seen[address] = result[-1]
            if len(result)!=len(matrices):
                break
            if not shifts:
                return result,dict(motion_fraction=round(strength*amount,4),correction=adjustments)
            move = np.array(shifts)
            offset = move[np.abs(move).argmax(0),[0,1]]
            centers = np.array([[p['x']*816,p['y']*459] for poses,_,_ in result for p in poses])
            if (abs(offset).max()>38 or (centers+offset<0).any()
                    or (centers+offset>[816,459]).any()):
                break
            matrices[:,:2,2] += offset
            adjustments.append(offset.tolist())
    raise ValueError('Keyframe failed replay validation')

