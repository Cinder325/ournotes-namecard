"""R00/R42. Articulate native pupil, catchlight and lid layers in head space."""
import numpy as np

from .eye_strokes import _taper
from .iris_optics import iris_stack, replaceable_underlays
from .portrait_geometry import _clip_rect_edge


def iris_groups(layers, face):
    """Recognize the intact cap, five pupil tips and eight-piece glint.

    Compressed layouts can lose invisible covers. Never infer a split from
    a partial stack, dark hair donor or unknown overlay.
    """
    b, w = face.black, face.paper
    recipe = [b]*6+[w]*3+[b]*5
    groups = []
    pigment = None
    for i, p in enumerate(layers):
        if p['component_role'] != 'iris':
            break
        key = p['asset_key']
        if key not in (b, w) and face.r.assets[key].kind == 'background':
            # Only the sampled margins of these two gradients are known.
            pigment = key if key in _IRIS_EDGES else None
        if key != b or not pigment:
            continue
        block = layers[i:i+len(recipe)]
        if [a['asset_key'] for a in block] != recipe or any(
                a['component_role'] != 'iris' for a in block):
            continue
        if not all(abs(t['angle']-p['angle']+45) < .02 for t in block[1:6]):
            continue
        groups.append((i, pigment))
        pigment = None
    return groups


def aperture_track(points):
    """Measure each lid separately, without interpolating across a blink."""
    tracks = []
    for xy in points:
        a, b = (xy[start:start+6].mean(0) for start in (11,17))
        gap = np.linalg.norm(b-a)
        axis = (b-a)/gap
        down = np.array([-axis[1],axis[0]])
        local = (xy-(a+b)*.5) @ np.stack([axis, down]).T * (202/gap)
        pair = []
        for start in (11,17):
            eye = local[start:start+6]
            top = eye[1,1]
            floor = .6*eye[4,1]+.2*(eye[3,1]+eye[5,1])
            dx = eye[5,0]-eye[3,0]
            slope = (eye[5,1]-eye[3,1])/dx if abs(dx)>18 else 0.
            pair.append([top, floor, np.clip(slope,-.22,.22)])
        tracks.append(pair)
    tracks = np.array(tracks)
    open_eye = tracks[:,:,1]-tracks[:,:,0] > 19
    result = tracks.copy()
    for i, pair in enumerate(tracks):
        for j, eye in enumerate(pair):
            if not open_eye[i,j]:
                continue
            # Ignore minor detector chatter. Stop smoothing at closures.
            if i and open_eye[i-1,j]:
                old = result[i-1,j]
                result[i,j] = np.where(abs(eye-old)<[1.6,1.6,.045],old,eye)
    return result


# Whole gradient sheets, ordered back to front. Each tuple is an inward
# normal (degrees in eye space), plate width, slide along the tangent and
# quarter turn. The two native designs have different dark bands. Fit once
# per design for a descending tone ramp and small RGB jumps across joins,
# then keep the ordering fixed across the cut to avoid texture shimmer.
_IRIS_EDGES = {
    'intl:MasterBackground:4:zh-Hans': (
        (140,87,-24,0), (233,87,-24,0), (90,94,-24,0), (344,94,-24,180),
        (40,94,-18,0), (178,94,-18,0), (290,94,-15,0)),
    'intl:MasterBackground:6:zh-Hans': (
        (90,87,18,180), (48,94,-6,180), (185,87,10,90), (132,87,12,180),
        (304,94,-8,180), (236,94,16,180), (355,94,14,180)),
}


def pupil_layers(face, cap, pigment, opening, offset, width, pressure, inward=0.):
    """Nested tangent planes leave a round glint inside an oval pupil.
    The final black edge can occlude either as the upper lid descends.
    """
    w,h=face.size
    theta=np.radians(cap['angle'])
    u=np.array([np.cos(theta),-np.sin(theta)])
    v=np.array([-u[1],u[0]])
    cut=np.array([cap['x']*w,cap['y']*h])+v*cap['width']*w*.28125
    top,bottom,_=opening
    span=np.clip(bottom-top,28,82)
    radius=np.clip(.13*span,6.2,9.6)+pressure*.55
    center=cut+v*(-offset*.87-.02*span+pressure*1.7)
    spot=center-(.34*u+.34*v)*radius
    group=[]

    def plane(key,xy,normal,breadth=88.,slide=0.,turn=0):
        direction=normal/np.linalg.norm(normal)
        angle=np.degrees(np.arctan2(direction[0],direction[1]))+turn
        tangent=np.array([direction[1],-direction[0]])
        p=_clip_rect_edge(face.r.assets,key,xy+slide*tangent,breadth/w,angle,direction.copy(),face.size)
        group.append(dict(p,component_role='iris'))

    def ring(key,point,rx,ry,n):
        for phi in np.linspace(0,2*np.pi,n,endpoint=False):
            normal=np.cos(phi)*u+np.sin(phi)*v
            xy=point-normal*np.hypot(np.cos(phi)*rx,np.sin(phi)*ry)
            plane(key,xy,normal)

    plane(face.paper,spot+v*16,v)
    cool = pigment == 'intl:MasterBackground:4:zh-Hans'
    ring(face.black,spot,(.46+.06*pressure)*radius,.43*radius,5 if cool else 6)
    for degrees,breadth,slide,turn in _IRIS_EDGES[pigment]:
        phi = np.radians(degrees)
        normal=np.cos(phi)*u+np.sin(phi)*v
        edge=center-normal*radius*np.hypot(.91*np.cos(phi),1.11*np.sin(phi))
        plane(pigment,edge,normal,min(breadth,width),slide,turn)
    # A compressed lid already shades the iris. Keep the pupil distinguishable
    # from the cap instead of merging them into a single black triangle.
    tilt = pressure*inward*np.clip(.18+(55-span)*.003,.12,.23)
    # The burgundy sheet has a dark lower margin. The cool sheet shades
    # from its left margin, avoiding the lettering in its centre.
    edge = cut+v*(np.clip(.27*(50-span),-5.,6.)-1.-pressure*6)
    normal = v-tilt*u
    shade = face.black
    wine = 'intl:MasterBackground:5:zh-Hans'
    if pigment == 'intl:MasterBackground:6:zh-Hans' and wine in face.r.assets:
        if face.r.assets[wine].capacity is None and face.limits.minimum(wine) <= cap['width']:
            shade = wine
    elif cool:
        # Reuse the sixth glint plane for a narrow blue rim under the shadow.
        plane(pigment,edge,normal,cap['width']*w,slide=-12,turn=90)
        edge -= v*np.clip(.10*span,4.,7.)
    plane(shade,edge,normal,cap['width']*w)
    return group


def lower_crease(face, edge, normal, sign, pressure):
    """Join two tapered strokes just below the iris, leaving both corners light."""
    tangent = sign*np.array([normal[1], -normal[0]])
    bend = edge+4*normal+6*tangent
    outer = edge+1.5*normal-29*tangent
    inner = edge+2*normal+29*tangent
    return (_taper(face,bend+tangent,outer,3.6*pressure,normal,'eye_crease')+
            _taper(face,bend-tangent,inner,3.25*pressure,normal,'eye_crease'))


def shape_eyes(layers, face, aperture, basis, origin, width=94., pressure=0., *,
               gaze=None, optics=None):
    """Replace only supported eye subassemblies, keeping the rest in z order."""
    groups = iris_groups(layers,face)
    if len(groups)!=2 or any(face.r.assets[pigment].capacity is not None or
                             face.limits.minimum(pigment)*face.size[0] > min(width,87.)
                             for _,pigment in groups):
        return None
    edited = list(layers)
    if gaze is not None:
        skip = replaceable_underlays(layers, groups, face)
        if skip is None:
            return None
        # Keep the original indices stable until both splices are done.
        for k in skip:
            edited[k] = None
    fitted = []
    floors = {}
    creases = []
    for index,pigment in reversed(groups):
        cap = layers[index]
        point = np.array([cap['x'],cap['y']])*face.size
        t = np.deg2rad(cap['angle'])
        down = np.array([np.sin(t),np.cos(t)])
        cut = point+down*cap['width']*face.size[0]*.28125
        local = (cut-origin)@basis.T
        side = int(local[0]>0)
        if side in floors or aperture[side,1]-aperture[side,0]<19 or not 48<abs(local[0])<155:
            return None
        sign = 1-2*side
        if gaze is None:
            group = pupil_layers(face,cap,pigment,aperture[side],local[1],width,pressure,sign)
        else:
            masks = []
            for p in layers[index+14:]:
                if p['component_role']!='iris' or p['asset_key']!=face.paper:
                    break
                masks.append(p)
            if len(masks)<6:
                return None
            result = iris_stack(face,cap,masks,pigment,aperture[side],basis,origin,
                                gaze[side],pressure,side)
            if result is None:
                return None
            group, measurements, moved = result
            edited[index+14:index+14+len(masks)] = moved
            fitted.append(measurements)
        edited[index:index+14] = group
        _,bottom,slope = aperture[side]
        slope = (1-pressure)*slope - pressure*.12*sign
        normal = basis[1]-slope*basis[0]
        normal /= np.linalg.norm(normal)
        edge = origin+basis[0]*local[0]+basis[1]*(bottom+.6-1.5*pressure)
        sheet = _clip_rect_edge(face.r.assets,face.paper,edge,
            max(.214,face.limits.minimum(face.paper)),
            np.degrees(np.arctan2(normal[0],normal[1])),-normal,face.size)
        floors[side] = dict(sheet,component_role='lid_mask')
        if pressure > .45:
            creases.extend(lower_crease(face,edge,normal,sign,pressure))
    if gaze is not None:
        edited = [p for p in edited if p is not None]
    where = next(i for i,p in enumerate(edited) if p['component_role']!='iris')
    edited[where:where] = list(floors.values())
    edited = [p for p in edited if p['component_role']!='lower_lid']
    if len(creases)==8 and len(edited)+len(creases)<=200:
        edited[where+2:where+2] = creases
    if len(edited)>200 or any(not (0<=p['x']<=1 and 0<=p['y']<=1) for p in edited):
        return None
    if optics is not None:
        optics.extend(sorted(fitted,key=lambda p:p['side']))
    return [dict(p,uid=f'EYE_{i}',z=i) for i,p in enumerate(edited)]


def outside_socket(before, after, basis, origin):
    """Count newly exposed ink beyond the two sockets, including canvas edges."""
    change = np.max(np.abs(before-after),axis=2)>.22
    ink = (np.ptp(after,axis=2)>.16) | (after.mean(2)<.57)
    y,x = np.nonzero(change & ink)
    local = (np.column_stack((x,y))-origin)@basis.T
    return int(np.count_nonzero((abs(abs(local[:,0])-101)>52) | (abs(local[:,1])>52)))


def articulate(layers, image, face, aperture, basis, origin, pressure=0., *,
               gaze=None, optics=None):
    """Check the actual native composite. Never mix a revised and a legacy eye."""
    attempts = [(None,94.),(None,87.)]
    if gaze is not None and np.mean(gaze[:,3]) < 145:
        attempts.insert(0,(gaze,94.))
    for target, width in attempts:
        fitted = []
        candidate = shape_eyes(layers,face,aperture,basis,origin,width,pressure,
                               gaze=target,optics=fitted)
        if candidate is None:
            continue
        rendered = face.r.render(candidate)
        if outside_socket(image,rendered,basis,origin)==0:
            if optics is not None:
                optics.extend(fitted)
            return candidate,rendered,'tracked'
    return layers,image,'original'
