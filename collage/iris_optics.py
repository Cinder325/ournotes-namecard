"""R00/R42. Fit a pupil and an independent corneal catchlight with whole sheets.

Angles and widths below describe the usable margins of the native backgrounds,
not the position of a particular face. Poses use the 816-pixel research canvas.
"""
import numpy as np

from .portrait_geometry import _clip_rect_edge


def _key(index):
    return f'intl:MasterBackground:{index}:zh-Hans'


# Edge treatments (width, quarter-turn in degrees, tangential shift). The
# visible portions of 16 are pavement, 19 is sky, 5 and 6 are warm gradients,
# and 10 has a small pale motif on a muted rose ground.
# The edge order puts broad clean areas over lettering and scenic detail.
# Put the upper diagonal on last so a moving pupil cannot uncover the
# pavement's bright stripe between its two right tangents.
_COOL = ((87,0,-3), (87,0,0), (114,0,15), (129,0,24), (128,0,18), (87,0,3), (87,0,0))
_GLINT_COOL = ((87,0,0),)+((94,0,0),)*4
_WARM = ((87,180,39.5), (87,-90,-12), (87,-90,-9), (87,180,-39.5))
_GLINT_WARM = ((87,90,20), (87,180,39), (87,180,15), (87,180,15), (87,90,-7))
_LIGHT = np.array([np.cos(np.radians(31)), np.sin(np.radians(31))])


def replaceable_underlays(layers, groups, face):
    """Only replace the exact two-eye construction with its original underpaint.

    Four backing pieces are superseded by the new opaque pupil and colour
    stack. Index by original position, never by a global material deletion.
    """
    if len(groups)!=2 or groups[0][1]!=groups[1][1] or face.size!=(816,459):
        return None
    (first, pigment),(second,_) = groups
    keys = [q['asset_key'] for q in layers[:second]]
    stamp = 'intl:MasterStamp:57:zh-Hans'
    if (first<3 or keys[:3]!=[pigment,stamp,pigment] or
            any(k!=face.paper for k in keys[3:first])):
        return None
    rest = [i for i in range(first+14,second) if keys[i]!=face.paper]
    if len(rest)!=1 or keys[rest[0]]!=pigment:
        return None
    needed = (16,19) if pigment==_key(4) else (5,6,10)
    for index in needed:
        key = _key(index)
        if (key not in face.r.assets or face.r.assets[key].capacity is not None
                or face.limits.minimum(key)*face.size[0] > 87):
            return None
    return {0,1,2,rest[0]}


def _limits(masks, anchor, axes, size):
    """Bound the visible iris by the near edges of its existing white covers."""
    centers = np.array([[p['x'],p['y']] for p in masks])*size
    angles = np.radians([p['angle'] for p in masks])
    x = np.column_stack([np.cos(angles),-np.sin(angles)])
    unit = np.stack([x,np.column_stack([-x[:,1],x[:,0]])],axis=1)
    dist = np.einsum('ni,nji->nj',centers-anchor,unit)
    half = np.array([p['width'] for p in masks])[:,None]*size[0]*np.array([.5,.28125])
    overflow = abs(dist)-half
    idx = np.arange(len(masks)),overflow.argmax(axis=1)
    normals = (unit[idx]*np.sign(dist[idx])[:,None])@axes.T
    return normals,overflow[idx]


def _reflection(signal, radius, axes, basis):
    """Return inward direction, distance and ellipse in the iris axes."""
    if len(signal)<9 or signal[6]<=0:
        return _LIGHT, 1.83*radius, radius*np.diag([.85,.62])
    offset = signal[4:6]@basis@axes.T
    distance = np.linalg.norm(offset)
    light = -offset/distance
    a = np.clip(signal[8],-.68,.68)
    unit = np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])@basis@axes.T
    radii = np.clip(signal[6:8],radius*np.array([.75,.43]),radius*np.array([1.28,.83]))
    return light, min(distance,3.45*radius), radii[:,None]*unit


def _extent(ellipse,n):
    return np.linalg.norm(n@ellipse.T,axis=-1)


def fit_optics(normals, distances, top, bottom, target, radius, light, reach, ellipse):
    """Move the highlight inward before scaling it. Prioritise the pupil."""
    n = np.vstack([normals,[0,-1],[0,1]])
    gap = np.r_[distances,-top,bottom]
    pupil = np.hypot(.98*n[:,0],1.16*n[:,1])*radius
    center = target.copy()
    for _ in range(8):
        excess = n@center+pupil-gap
        i = excess.argmax()
        if excess[i] <= .05:
            break
        center -= n[i]*excess[i]
    space = gap-n@center
    if np.max(pupil-space) > .2 or np.linalg.norm(center-target)>2.1:
        return None
    down, up = n[:,1]>.01, n[:,1]<-.01
    lower = np.min(space[down]/n[down,1])
    upper = np.min(-space[up]/n[up,1])
    # Intersect the reflection ray with the inset visible polygon. Solve
    # continuously for the largest glint that fits beside the pupil. Steps
    # in its scale show up as a pulse during a very small change of gaze.
    factor = -(n@light)
    toward = factor>1e-5
    extent = _extent(ellipse,n)
    along = _extent(ellipse,light)
    minimum = .9*radius
    room = space[toward]-2.2-factor[toward]*minimum
    power = min(1.,np.min(room/(extent[toward]+factor[toward]*along)))
    if power<.50:
        return None
    slack = space-extent*power-2.2
    far = np.min(slack[toward]/factor[toward])
    dist = min(max(minimum+along*power,reach),far)
    if np.any(factor*dist>slack+.01):
        return None
    return center,power,lower,upper,dist


def _follow_iris(normals, distances, target):
    """Let the outline travel with the measured pupil, not the lash centroid.

    Intersect the two sides of the paper aperture at pupil height. On
    foreshortened eyes its centre can differ from the original cap centre.
    """
    dx = normals[:,0]
    gap = distances-normals[:,1]*target[1]
    left, right = dx < -.25, dx > .25
    if not left.any() or not right.any():
        return None
    lo = np.max(gap[left]/dx[left])
    hi = np.min(gap[right]/dx[right])
    if not 24 < hi-lo < 105:
        return None
    return float(np.clip(.82*(target[0]-(lo+hi)*.5),-9.,9.))


def _rose_base(center, axes, radius, normals, space, bottom, light, size):
    """Position a motif already printed on the whole sheet as the lower glint."""
    # Keep the reflection inside the remaining opening as the lid moves.
    ray = np.array([np.cos(.79),np.sin(.79)])
    margin = np.min(space/np.maximum(.0001,normals@ray))
    distance = max(1.85*radius,.66*min(margin,bottom/ray[1]))
    a = 3.4
    x,y = np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])@axes
    width = np.clip(119+(light-100)*.12,114,124)
    anchor = center+distance*(ray@axes)
    point = anchor+width*((.5-.292)*x+(.5-.618)*.5625*y)
    return dict(asset_key=_key(10),x=point[0]/size[0],y=point[1]/size[1],
                width=width/size[0],angle=-np.degrees(np.arctan2(x[1],x[0])),
                component_role='iris')


def iris_stack(face, cap, masks, pigment, aperture, basis, origin, signal, pressure, side):
    """Fit the dark pupil, main glint and tonal bands using at most 17 sheets."""
    w,h = face.size
    theta = np.radians(cap['angle'])
    u = np.array([np.cos(theta),-np.sin(theta)])
    v = np.array([-u[1],u[0]])
    axes = np.stack([u,v])
    cut = np.array([cap['x']*w,cap['y']*h])+v*cap['width']*w*.28125
    anchor = origin+basis[0]*((cut-origin)@basis[0])
    normals,distances = _limits(masks,anchor,axes,face.size)
    if len(normals)<6 or distances.min() <= 0:
        return None
    radius = float(np.clip(signal[2],6.4,9.))
    target = np.clip((origin+signal[:2]@basis-anchor)@axes.T,[-13.,-11.],[13.,11.])
    shift = _follow_iris(normals,distances,target)
    if shift is None:
        return None
    distances += normals[:,0]*shift
    light,reach,ellipse = _reflection(signal,radius,axes,basis)
    fit = fit_optics(normals,distances,aperture[0]+2,aperture[1],target,radius,
                     light,reach,ellipse)
    if fit is None:
        return None
    offset,power,lower,upper,dist = fit
    center = anchor+offset@axes
    cool = pigment==_key(4)
    material = _key(16 if cool else 5)
    layers = []

    def ink(key, point, normal, breadth, turn=0, slide=0):
        n = normal/np.linalg.norm(normal)
        angle = np.degrees(np.arctan2(n[0],n[1]))+turn
        xy = point+slide*np.array([n[1],-n[0]])
        p = _clip_rect_edge(face.r.assets,key,xy,breadth/w,angle,n,face.size)
        layers.append(dict(p,component_role='iris'))

    def tangents(point, shape, angles, settings, *, stop_at_pupil=False):
        for phi,(width,turn,slide) in zip(np.radians(angles),settings):
            direction = np.array([np.cos(phi),np.sin(phi)])
            n = direction@axes
            xy = point-n*_extent(shape,direction)
            if stop_at_pupil and direction@light < 0:
                # These two cuts round the end of the reflection facing
                # the pupil. Slide each sheet along the tangent so its
                # short end stops at the projected boundary of the pupil.
                t = np.array([direction[1],-direction[0]])
                reach = dist*(t@light)
                limit = np.clip(abs(reach)-_extent(pupil,t)+(.4 if cool else 0),1,20)
                slide = np.sign(reach)*(limit-width*(9/32 if turn%180 else .5))
            ink(material,xy,n,width,turn,slide)

    def corner(key, apex, x_axis):
        # Align a native 88 x 49.5 sheet by its corner, not its centre.
        y_axis = np.array([-x_axis[1],x_axis[0]])
        point = apex+44*(x_axis+y_axis*9/16)
        layers.append(dict(asset_key=key,x=point[0]/w,y=point[1]/h,width=88/w,
                           angle=-np.degrees(np.arctan2(x_axis[1],x_axis[0])),
                           component_role='iris'))

    pupil = radius*np.diag([.88,1.06])
    if cool:
        ink(face.black,center+v*18,v,94)
        tangents(center,pupil,(15,67,169,235,113,323,271),_COOL)
    else:
        layers.append(_rose_base(center,axes,radius,normals,distances-normals@offset,
                                 aperture[1]-offset[1]-1.4*pressure,signal[3],face.size))
        # A horizontal edge would darken the entire lower iris. Two corners
        # sharing the pupil tip supply both oblique tangents instead. Stop the
        # side shades short to expose the rose ground on either side.
        tip = center+v*(1.08*radius)
        for angle in np.radians([45-18,45+18]):
            corner(face.black,tip,-np.cos(angle)*u-np.sin(angle)*v)
        edge = 87*9/32-.70*radius
        sides = ((87,90,-edge),(87,90,edge))
        tangents(center,pupil,(31,69,111,149,162,18),_WARM+sides)

    # Turn a pale corner or long edge towards the reflection. Inset wide
    # corners slightly to reduce the point where the two edges meet.
    along = np.array([-light[1],light[0]])
    glint = center-dist*(light@axes)
    shape = ellipse*power
    transverse = not cool and abs(light@ellipse[0])<.60*np.linalg.norm(ellipse[0])
    if transverse:
        # A transverse glint (often a narrowed gaze) needs the long edge.
        # A 90-degree corner here would turn an oblique oval into a square.
        normal = light+.18*along
        normal /= np.linalg.norm(normal)
        ink(pigment,glint+(normal@axes)*_extent(shape,normal)*.83,normal@axes,88,180,-3)
        angles = np.array([-114,-58,0,58,114])
        settings = ((87,0,0),)+_GLINT_WARM[1:]
        trim = .96
    else:
        edge = (-light+along)/np.sqrt(2)
        perpendicular = np.array([-edge[1],edge[0]])
        offset_corner = _extent(shape,edge)*edge+_extent(shape,perpendicular)*perpendicular
        apex = glint-(.87 if cool else 1.)*(offset_corner@axes)
        corner(pigment,apex,edge@axes)
        angles = np.array([-104,-55,0,55,104] if cool else [-73,-37,0,37,73])
        settings = _GLINT_COOL if cool else _GLINT_WARM
        trim = .94 if cool else 1.
    direction = np.degrees(np.arctan2(light[1],light[0]))
    tangents(glint,shape*trim,direction+angles,settings,stop_at_pupil=True)

    # Keep the tonal bands relative to the pupil, never the frame.
    dim = np.clip((130-signal[3])/72,0.,1.)
    def shade_depth(slant, desired):
        direction = np.array([slant,1.])
        top = dist*(direction@light)+_extent(shape,direction)
        return max(desired,top-.4)

    if cool:
        extent = np.clip((lower-radius+3)*5.8+6*(dim-.5),91,117)
        ink(material,center+v*radius,-v+.03*u,extent)
        depth = shade_depth(-.065,np.clip(upper-16,1.68*radius,1.84*radius))
        ink(_key(19),center-v*depth,v-.065*u,130,180,-16)
        ink(face.black,center-v*(depth+10.4),v-.065*u,90)
    else:
        sign = 1-2*side
        ink(material,center+u*radius*2.8+v*8,-u+.265*v,97,180,7)
        slant = -.18*pressure*sign
        depth = shade_depth(slant,1.78*radius)
        ink(material,center-v*depth,v+slant*u,87,180,12)
    metrics = dict(side=side, measured=signal[:2].tolist(),center=((center-origin)@basis.T).tolist(),
                   radius=radius,light=float(signal[3]),glint=((glint-origin)@basis.T).tolist(),
                   glint_scale=power,glint_ellipse=shape.tolist())
    delta = u*shift/face.size
    moved = [dict(q,x=q['x']+delta[0],y=q['y']+delta[1]) for q in masks]
    return layers,metrics,moved
