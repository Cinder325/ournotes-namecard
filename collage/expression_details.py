"""R00/R07/R35. Read local expression cues in the head's own coordinate frame."""
import cv2
import numpy as np

from .source_nose import observed_nose


def _patch(rgb,center,axis,w,h):
    y,x = np.mgrid[-h:h+1,-w:w+1]
    xy = center+x[...,None]*axis+y[...,None]*[-axis[1],axis[0]]
    return cv2.remap(rgb,np.float32(xy),None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)


def nose_stroke(rgb,points,gap):
    """Reduce a supported shadow to a short stroke along its principal axis."""
    poly,_ = observed_nose(rgb,points)
    if poly is not None:
        center = poly.mean(0)
        axis = np.linalg.svd(poly-center,full_matrices=False)[2][0]
        length = np.ptp(poly@axis)
        thickness = np.ptp(poly@[-axis[1],axis[0]])
    else:
        # Faint marks can be smaller than the landmark error in a tilted face.
        # Require a compact local minimum isolated from hair and mouth.
        if points[23,2]<.4:
            return None
        at = points[23,:2]
        radius = round(.14*gap)
        patch = _patch(rgb,at,np.array([1.,0.]),radius,radius)
        grey = cv2.cvtColor(patch,cv2.COLOR_RGB2GRAY)
        residual = cv2.GaussianBlur(grey,(0,0),gap*.034)-grey
        n,labels,stats,centers = cv2.connectedComponentsWithStats(np.uint8(residual>.033))
        candidates = []
        for i in range(1,n):
            x,y,w,h,area = stats[i]
            if (not .00014*gap**2<area<.006*gap**2 or max(w,h)>.11*gap
                    or min(x,y)<1 or max(x+w,y+h)>=2*radius):
                continue
            score = residual[labels==i].max()-.22*np.linalg.norm(centers[i]-radius)/gap
            if score>.038:
                candidates.append((score,i))
        if not candidates:
            return None
        i = max(candidates)[1]
        center = at+centers[i]-radius
        pts = np.argwhere(labels==i)[:,::-1]-centers[i]
        axis = np.linalg.svd(pts,full_matrices=False)[2][0]
        length = np.ptp(pts@axis)
        thickness = np.ptp(pts@[-axis[1],axis[0]])
    if not 3<=length<=.135*gap:
        return None
    delta = axis*np.clip(.32*length,2.,gap*.037)
    return center-delta,center+delta,float(np.clip(.38*thickness,1.35,3.5))


def lip_opening(rgb,points,axis,gap):
    """Find the real opening, even if the mouth landmarks collapse into the nose."""
    mouth = points[24:28,:2]
    center = mouth.mean(0)
    down = np.array([-axis[1],axis[0]])
    w = round(max((.46 if points[26,2]<.55 else .34)*gap,.79*np.ptp(mouth@axis)))
    h = round(max(.24*gap,.79*np.ptp(mouth@down)))
    patch = _patch(rgb,center,axis,w,h)
    y,x = np.mgrid[-h:h+1,-w:w+1]
    rim = (abs(x)>.78*w)&(abs(y)<.65*h)
    lab = cv2.cvtColor(patch,cv2.COLOR_RGB2LAB)
    skin = np.median(lab[rim],axis=0)
    dark = skin[0]-lab[:,:,0]
    red = lab[:,:,1]-skin[1]
    support = (dark>8)|((dark>3)&(red>5))
    support = cv2.morphologyEx(np.uint8(support),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n,labels,stats,centers = cv2.connectedComponentsWithStats(support)
    proposals = []
    for i in range(1,n):
        l,t,bw,bh,area = stats[i]
        if (min(l,t)<1 or l+bw>=2*w or t+bh>=2*h or bw<.10*gap
                or bh<.14*bw or bh>1.48*bw or area<max(.006*gap**2,.43*bw*bh)):
            continue
        xy = centers[i]-[w,h]
        if np.linalg.norm(xy)>.24*gap or abs(xy[0])>.22*gap:
            continue
        shape = labels==i
        hull = cv2.convexHull(cv2.findNonZero(np.uint8(shape)))
        if area<.78*cv2.contourArea(hull):
            continue
        # A curved closed lip is thin across individual columns.
        if np.median(shape[:,l+bw//4:l+3*bw//4].sum(0))<max(5,.15*bw):
            continue
        proposals.append((area,i,hull))
    if not proposals:
        return None
    _,i,hull = max(proposals,key=lambda p:p[0])
    l,t,bw,bh,_ = stats[i]
    poly = cv2.approxPolyDP(hull,max(1.,.023*bw),True)[:,0]
    if len(poly)<4:
        return None
    shape = labels==i
    top = shape & (y+h<t+.46*bh)
    bottom = shape & (y+h>t+.55*bh)
    if not top.any() or not bottom.any():
        return None
    upper = float(np.median(dark[top]))
    lower = float(np.median(dark[bottom]))
    # Use a broader shadow for an actual dark cavity than a pale smile.
    shade = float(np.clip(.14+.006*(upper+upper-lower),.12,.61))
    pose = center+(np.array([l+.5*bw,t+.5*bh])-[w,h])@np.array([axis,down])
    polygon = np.float32(center+(poly-[w,h])@np.array([axis,down]))
    if (polygon<1).any() or (polygon>=np.array(rgb.shape[:2][::-1])-1).any():
        return None
    return polygon,pose,float(bh),np.median(patch[bottom],axis=0),shade


def lip_curve(mouth,axis):
    """Interpolate the measured centre and both corners without a triangular kink."""
    mid = mouth[[1,3]].mean(0)
    a,b = mouth[[0,2]]
    bend = abs((mid-(a+b)*.5)@[-axis[1],axis[0]])
    if bend<3 or np.linalg.norm(b-a)<24:
        return np.array([a,mid,b])
    t = np.linspace(0,1,5)[:,None]
    return (1-t)**2*a+2*t*(1-t)*(2*mid-(a+b)*.5)+t*t*b


def chin_band(rgb,chin,axis,gap):
    """Follow an observed dark arc under, or in front of, the jaw."""
    w,h = round(.43*gap),round(.39*gap)
    patch = _patch(rgb,chin,axis,w,h)
    grey = cv2.cvtColor(patch,cv2.COLOR_RGB2GRAY)
    down = np.array([-axis[1],axis[0]])
    for front in (False,True):
        # A neck band dips at the centre. A microphone occludes the chin
        # and rises in the middle, with lighter fingers underneath.
        samples = []
        for dx in np.linspace(-.29,.29,35):
            line = grey[:,w+round(dx*gap)]
            spans = np.flatnonzero(np.diff(np.r_[False,line<(.55 if front else .18),False])).reshape(-1,2)
            for top,bottom in spans:
                if top<4 or bottom>len(line)-4 or not .045*gap<bottom-top<.32*gap:
                    continue
                value = line[top:bottom].mean()
                if min(line[top-4:top].mean(),line[bottom:bottom+4].mean())-value<.072:
                    continue
                depth = ((top if front else (top+bottom)/2)-h)/gap
                if not (-.28<depth<.035 if front else -.04<depth<.32):
                    continue
                samples.append((dx,depth,(bottom-top)/gap))
                break
        if len(samples)<23:
            continue
        x,y,thickness = np.array(samples).T
        if x.min()>-.18 or x.max()<.18:
            continue
        if front:
            # The outermost rays may hit a lock of hair first.
            core = abs(x)<.215
            if core.sum()<15:
                continue
            keep = abs(np.polyval(np.polyfit(x[core],y[core],2),x)-y)<.033
            x,y = x[keep],y[keep]
            if len(x)<22 or np.ptp(x)<.38:
                continue
        coef = np.polyfit(x,y,2)
        if np.max(abs(np.polyval(coef,x)-y))>.046:
            continue
        if front:
            if coef[0]<.75 or coef[2]>-.075:
                continue
        elif coef[0]>-.34 or coef[2]<.075:
            continue
        dx = np.linspace(x.min(),x.max(),6 if front else 5)
        path = chin+gap*(dx[:,None]*axis+np.polyval(coef,dx)[:,None]*down)
        if (path<3).any() or (path>=np.array(rgb.shape[:2][::-1])-3).any():
            continue
        width = gap*(.028 if front else np.clip(.61*np.median(thickness),.035,.08))
        return ('foreground_arc' if front else 'neck_band'),path,width
    return None
