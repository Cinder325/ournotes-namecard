"""R00/R35. Recover the pupil independently of the eyelash and lid detector.

Positions are in head coordinates, with 202 units between the eye landmarks.
Only measurement patches are resampled. No recording pixels enter a layout.
"""
import cv2
import numpy as np


ORIGIN = np.array([186., 100.])
PATCH_SIZE = (372, 156)
ANGLES = np.arange(8)*np.pi/4


def pupil_peak(gray, center, span, height):
    """Find a dark core with lighter flanks, not a strong edge or a lid.

    Compare opposing sectors before averaging. A bright reflection in one
    sector cannot by itself make the adjacent iris border a good pupil.
    """
    if span < 35 or height < 16:
        return np.zeros(5)
    x0, y0 = np.rint(center).astype(int)
    rx = int(np.clip(span*.41, 18, 46))
    ry = int(np.clip(height*.31, 7, 26))
    if x0-rx < 18 or y0-ry < 18 or x0+rx+18 >= gray.shape[1] or y0+ry+18 >= gray.shape[0]:
        return np.zeros(5)
    roi = gray[y0-ry-18:y0+ry+19, x0-rx-18:x0+rx+19].astype(np.float32)
    y, x = np.mgrid[-ry:ry+1, -rx:rx+1]
    bias = (x/rx)**2 + (y/ry)**2
    best = np.zeros(5)
    for radius in (4.5, 6.3, 8.3, 10.4):
        im = cv2.GaussianBlur(roi, (0,0), radius*.32)

        def offset(dx, dy):
            a, b = 18+round(dx*radius), 18+round(dy*radius)
            return im[b:b+2*ry+1, a:a+2*rx+1]

        core = offset(0, 0)
        ring = np.stack([offset(np.cos(t)*1.31, np.sin(t)*1.45) for t in ANGLES])
        delta = ring-core
        balance = np.minimum(delta[:4], delta[4:])
        score = (.42*np.clip(delta,-30,62).mean(0) + .58*np.clip(balance,-30,62).mean(0)
                 - 12*bias - .68*np.maximum(core-np.percentile(core,4),0))
        iy, ix = np.unravel_index(score.argmax(), score.shape)
        if score[iy,ix] > best[3]:
            # Sub-pixel centroid in the peak's immediate neighbourhood.
            peak = np.s_[max(iy-1,0):iy+2, max(ix-1,0):ix+2]
            weight = np.exp((score[peak]-score[iy,ix])*.4)
            best = np.array([x0+np.average(x[peak],weights=weight),
                             y0+np.average(y[peak],weights=weight),
                             radius, score[iy,ix], np.median(ring[:,iy,ix])])
    return best


def reflection(gray, pupil):
    """Measure the dominant bright lobe relative to the dark core.

    Exclude the sclera with a local contrast test and a bounded search.
    A weak or clipped response gives no evidence for a tilted highlight.
    """
    px,py,r,score,_ = pupil
    if score < 12.:
        return np.zeros(5)
    x,y = np.rint([px,py]).astype(int)
    a = int(round(4.1*r))
    if x<a or y<a or x+a>=gray.shape[1] or y+int(r)>=gray.shape[0]:
        return np.zeros(5)
    patch = gray[y-a:y+1+int(r),x-a:x+a+1].astype(np.float32)
    dy,dx = np.mgrid[-a:1+int(r),-a:a+1]
    blur = cv2.GaussianBlur(patch,(0,0),max(1.,r*.24))
    base = cv2.GaussianBlur(patch,(0,0),r*1.3)
    ring = np.hypot(dx,dy)/r
    valid = (ring>1.23)&(ring<3.85)&(abs(dx)>r*.62)&(dy<.5*r)
    value = blur-.74*base-.26*blur.mean()-np.maximum(ring-2.6,0)*12
    peak = np.unravel_index(np.argmax(np.where(valid,value,-np.inf)),patch.shape)
    med = np.median(blur[valid])
    if value[peak]<28 or blur[peak]-med<36:
        return np.zeros(5)
    _,labels = cv2.connectedComponents(np.uint8(blur>blur[peak]*.65+med*.35))
    take = (labels==labels[peak]) & (np.hypot(dx-dx[peak],dy-dy[peak])<1.6*r)
    if take.sum()<8:
        return np.zeros(5)
    points = np.stack([dx[take],dy[take]])
    vals,vec = np.linalg.eigh(np.cov(points))
    if vals[0]<.5 or vals[1]>16*vals[0]:
        return np.zeros(5)
    angle = np.arctan2(vec[1,1],vec[0,1])
    angle = (angle+np.pi/2)%np.pi-np.pi/2
    return np.r_[points.mean(1),2*np.sqrt(vals[::-1]),angle]


def measure_pair(raw, frame_size, center, gap, basis, points):
    """Sample at recording resolution, even for a small 384 px detector input."""
    a = basis*(202/gap)
    factor = np.array(frame_size)/raw.shape[1::-1]
    # Account for the pixel centres used by the detector's resize.
    mat = np.column_stack([a*factor, ORIGIN-a@(center+.5-.5*factor)])
    patch = cv2.warpAffine(raw, mat, PATCH_SIZE, borderMode=cv2.BORDER_REPLICATE)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    eyes = ((points[11:23,:2]-center)@a.T+ORIGIN).reshape(2,6,2)
    result = np.array([pupil_peak(gray, eye.mean(0), *np.ptp(eye,axis=0)) for eye in eyes])
    result = np.column_stack([result,[reflection(gray,p) for p in result]])
    result[:,:2] -= ORIGIN
    return result


def gaze_track(samples, closed, holds):
    """Keep paired motion in one shot. Never estimate motion through a blink.

    Each valid row contains (x, y, radius, local iris luminance) per eye
    followed by the reflection offset, major/minor radii and orientation.
    Use the original rendering path for an unobservable pair. Hold the pupil
    radius and lighting through the shot instead of reacting to lash coverage.
    """
    pair = np.asarray(samples, float)
    closed = np.asarray(closed, bool)
    distance = pair[:,1,0]-pair[:,0,0]
    valid = (~closed & (pair[:,:,3].min(1) >= 12.) & (distance > 144) & (distance < 248)
             & (abs(pair[:,0,1]-pair[:,1,1]) < 15))
    result = [None]*len(pair)
    if not valid.any():
        return result
    sizes = np.median(pair[valid,:,2], axis=0)
    light = np.median(pair[valid,:,4], axis=0)
    # Keep the source light fixed relative to gaze within a cut. A lone
    # specular spike must not reverse the direction of the shared light.
    glints = np.zeros((2,5))
    if pair.shape[2] >= 10:
        for side in (0,1):
            seen = valid & (pair[:,side,7]>0)
            if seen.sum() >= .5*valid.sum():
                glints[side] = np.median(pair[seen,side,5:10],axis=0)
        if glints[0,0]*glints[1,0] <= 0:
            glints[:] = 0
    xy = pair[:,:,:2].copy()
    # A single bad estimate on a held, open drawing must not switch the
    # entire iris back to the bright legacy palette for one sample.
    holes = np.flatnonzero(~valid[1:-1] & ~closed[1:-1] & valid[:-2] & valid[2:])+1
    for i in holes:
        if np.linalg.norm(xy[i-1]-xy[i+1],axis=1).max()<=3.:
            xy[i] = .5*(xy[i-1]+xy[i+1])
            valid[i] = True
    for side, intervals in enumerate(holds):
        for span in intervals:
            take = valid[span]
            if take.any():
                xy[span,side] = np.median(xy[span,side][take],axis=0)

    previous = None
    for i, position in enumerate(xy):
        if not valid[i]:
            previous = None
            continue
        if previous is not None:
            step = position-previous
            # Both eyes moving together is evidence for a quick saccade.
            # Damp contradictory single-eye jumps, not a real change of gaze.
            common = step.mean(0)
            motion = common+np.clip(step-common,-3.,3.)
            # Do not drag a stationary eye after a spurious single-eye
            # jump. Both eyes can still make a large common movement.
            motion = np.clip(motion,np.minimum(step,0.),np.maximum(step,0.))
            position = previous+np.where(abs(motion) < 1.15, 0., motion)
        result[i] = np.column_stack([position,sizes,light,glints])
        previous = position
    return result
