"""R00/R09/R10/R42: nested convex regions compiled to whole native quads.

Region polygons describe the target only. Donors and every restoring cover
are unchanged, counted native objects. No polygon is exported as artwork.
This compiler does not solve interference between sibling assemblies.
"""
import math

import cv2
import numpy as np

from .assets import validate_stock
from .limits import SizeLimits
from .render import Renderer


class ConvexPartInfeasible(ValueError):
    """A valid target cannot be built with the native size or layer limits."""


def _polygon(points):
    points = np.asarray(points, np.float32)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or not np.isfinite(points).all():
        raise ValueError('Finite convex polygon required')
    if not cv2.isContourConvex(points.reshape(-1,1,2)):
        raise ValueError('Region must be convex; do not silently replace it by its hull')
    if cv2.contourArea(points, oriented=True) < 0:
        points = points[::-1].copy()
    return points


def outset_convex(points,distance):
    """Offset analysis edges outwards; exported artwork is still whole assets."""
    polygon=_polygon(points)
    if not math.isfinite(distance) or not 0<=distance<=2:raise ValueError('Bounded contour outset required')
    edges=np.roll(polygon,-1,axis=0)-polygon
    normals=np.column_stack((edges[:,1],-edges[:,0]))
    normals/=np.linalg.norm(normals,axis=1)[:,None]
    offsets=(normals*polygon).sum(1)+distance
    result=[]
    for i in range(len(polygon)):
        matrix=np.array([normals[i-1],normals[i]])
        result.append(np.linalg.solve(matrix,[offsets[i-1],offsets[i]]))
    return np.asarray(result,np.float32)


def _outside(rect, at, outward):
    """Clip an analysis rectangle to the outer half-plane of one target edge."""
    result=[]
    for a,b in zip(rect,np.roll(rect,-1,axis=0)):
        da=float(np.dot(a-at,outward));db=float(np.dot(b-at,outward))
        if da >= 0:
            result.append(a)
        if (da < 0) != (db < 0):
            result.append(a+(b-a)*(da/(da-db)))
    return result


def solid_word_carrier(asset,center,span,minimum,canvas=(816,459),*,donor_anchor=None):
    """Find an original ink rectangle large enough to carry several parts.

    The descriptor aligns an enlarged WHOLE word. It never becomes a cropped
    image: all unused lettering must still be hidden by counted native sheets.
    """
    w,h=canvas;sh,sw=asset.rgba.shape[:2]
    anchor=None if donor_anchor is None else np.asarray(donor_anchor,float)
    if anchor is not None and (anchor.shape!=(2,) or not np.isfinite(anchor).all()):raise ValueError('Finite native donor anchor required')
    rgb=asset.rgba[:,:,:3]
    solid=(asset.rgba[:,:,3]>.99)&(np.linalg.norm(rgb-asset.color,axis=2)<.10)
    solid=cv2.erode(solid.astype(np.uint8),np.ones((3,3),np.uint8))>0
    heights=np.zeros(sw,np.int32);best=None
    for y,row in enumerate(solid):
        heights=np.where(row,heights+1,0)
        stack=[]
        for x in range(sw+1):
            height=int(heights[x]) if x<sw else 0;left=x
            while stack and stack[-1][1]>height:
                start,tall=stack.pop();left=start
                rw=x-start;rh=tall
                scale=max((span[0]+2)/rw,(span[1]+2)/rh,minimum*w/sw)
                native=scale*sw/w
                if native>1:continue
                box=[start,y-tall+1,x,y+1]
                patch_center=np.array([(box[0]+box[2])/2,(box[1]+box[3])/2])
                shift=-scale*(patch_center-[sw/2,sh/2])
                donor_center=np.asarray(center)+shift
                if not 0<=donor_center[0]<=w or not 0<=donor_center[1]<=h:continue
                score=(native,float(np.linalg.norm(shift))) if anchor is None else (
                    native+2*float(np.linalg.norm(donor_center-anchor))/w,native,float(np.linalg.norm(shift)))
                if best is None or score<best[0]:
                    best=score,dict(donor_width=float(native),donor_shift=shift.tolist(),
                        source_solid_bbox_for_alignment_only=box,render_crop_allowed=False)
            if height and (not stack or stack[-1][1]<height):stack.append((left,height))
    if best is None:raise ValueError('No original ink stroke can carry this region under supported width')
    return best[1]


def native_word_quad(layer,asset,canvas):
    """Conservative rotated original-sprite support, matching Renderer.sprite.

    The axis-aligned raster corners are transparent after a word rotates.
    One source-pixel margin covers interpolation; no original alpha is cropped.
    """
    w,h=canvas;sh,sw=asset.rgba.shape[:2];rw=max(1,round(layer['width']*w));rh=max(1,round(sh*rw/sw))
    angle=round(layer['angle'],2);rad=math.radians(angle)
    ow=max(1,math.ceil(abs(rw*math.cos(rad))+abs(rh*math.sin(rad))))
    oh=max(1,math.ceil(abs(rh*math.cos(rad))+abs(rw*math.sin(rad))))
    left=round(layer['x']*w-ow/2);top=round(layer['y']*h-oh/2)
    matrix=cv2.getRotationMatrix2D((rw/2,rh/2),angle,1.)
    matrix[:,2]+=(ow/2-rw/2,oh/2-rh/2)
    corners=np.array([[-1,-1],[rw,-1],[rw,rh],[-1,rh]],float)
    return (corners@matrix[:,:2].T+matrix[:,2]+[left,top]).astype(np.float32)


def compile_convex_part(assets, node, parent_key, sizes, canvas=(816,459), budget=200,*,avoid_regions=None,tight_word_bounds=False,compact_papers=False):
    """Paint children first, then restore the parent's colour outside each node.

    In a black iris with a white highlight, the highlight's black covers are
    clipped by the iris's later white covers. Parent material must really be
    available; arbitrary source recolouring is never used to synthesize it.
    """
    if type(budget) is not int or not 1 <= budget <= 200:
        raise ValueError('Physical cap is 200')
    w,h=canvas
    limits=SizeLimits(assets,sizes)
    renderer=Renderer(assets,w,h)
    avoid=[_polygon(p) for p in (avoid_regions or [])]
    node_count=0

    def emit(part,background,depth,parent_polygon):
        nonlocal node_count
        if depth > 8:
            raise ValueError('Region nesting exceeds the bounded compiler')
        key=part['asset_key']
        if key not in assets or background not in assets or key == background:
            raise ValueError('Distinct observed node/parent materials required')
        if assets[background].kind != 'background':
            raise ValueError('Restoring parent must be an actual background, not a synthesized colour')
        polygon=_polygon(part['polygon'])
        if np.any(polygon < 0) or np.any(polygon > [w,h]):
            raise ValueError('Target region leaves the canvas')
        index=node_count
        node_count+=1
        x0,y0=polygon.min(0);x1,y1=polygon.max(0)
        aspect=assets[key].rgba.shape[0]/assets[key].rgba.shape[1]
        width=max(limits.minimum(key),(x1-x0+2)/w,(y1-y0+2)/(w*aspect))
        width=max(width,float(part.get('donor_width',0.)))
        if width > 1:
            raise ConvexPartInfeasible('Node donor exceeds supported width')
        shift=np.asarray(part.get('donor_shift',[0.,0.]),float)
        if shift.shape!=(2,) or not np.isfinite(shift).all():raise ValueError('Finite donor translation required')
        center=np.array([(x0+x1)/2,(y0+y1)/2])+shift
        donor_angle=float(part.get('donor_angle',0.))
        if donor_angle not in (0.,180.):
            raise ValueError('Region donor orientation must preserve its axis-aligned size')
        if not 0<=center[0]<=w or not 0<=center[1]<=h:raise ConvexPartInfeasible('Donor center leaves canvas')
        layers=[dict(asset_key=key,x=float(center[0]/w),y=float(center[1]/h),
                     width=float(width),angle=donor_angle,region=index,purpose='whole_native_region_donor')]
        for child in part.get('children',[]):
            child_polygon=_polygon(child['polygon'])
            if any(cv2.pointPolygonTest(polygon.reshape(-1,1,2),tuple(map(float,p)),True)<-1e-4 for p in child_polygon):
                raise ValueError('Child region is not contained by its parent')
            layers.extend(emit(child,key,depth+1,polygon))
        # Optional accents remain whole native objects. Ancestor restoring
        # planes must account for their full footprints, including unused text.
        for accent in part.get('native_overlays',[]):
            accent_key=accent['asset_key']
            if accent_key not in assets:raise ValueError('Unknown native accent material')
            values=np.array([accent[k] for k in ('x','y','width','angle')],float)
            if not np.isfinite(values).all() or not 0<=values[0]<=1 or not 0<=values[1]<=1:
                raise ValueError('Native accent transform leaves supported bounds')
            if not limits.minimum(accent_key)<=values[2]<=1:
                raise ValueError('Native accent width leaves measured bounds')
            layers.append(dict(asset_key=accent_key,x=float(values[0]),y=float(values[1]),
                width=float(values[2]),angle=float(values[3]),region=index,
                purpose='whole_native_region_accent'))
        # Bounding boxes are conservative analysis only. Include descendant
        # restoring planes whose colour differs from this node's parent.
        rectangles=[]
        for layer in layers:
            if layer['asset_key']==background:
                continue
            raster=renderer.raster(layer)
            if raster is None:
                continue
            (a,b,c,d),_=raster
            if assets[layer['asset_key']].kind=='background':
                # A rotated opaque native quad is not its axis-aligned box.
                # Counting transparent box corners caused fictitious spill,
                # larger restoring sheets, and erasure of the neighbouring eye.
                fw=layer['width']*w;fh=fw*assets[layer['asset_key']].rgba.shape[0]/assets[layer['asset_key']].rgba.shape[1]
                angle=math.radians(layer['angle'])
                u=np.array([math.cos(angle),-math.sin(angle)])
                v=np.array([math.sin(angle),math.cos(angle)])
                at=np.array([layer['x']*w-.5,layer['y']*h-.5])
                rect=np.array([at+u*du*(fw/2+.75)+v*dv*(fh/2+.75)
                               for du,dv in ((-1,-1),(1,-1),(1,1),(-1,1))],np.float32)
            else:
                rect=native_word_quad(layer,assets[layer['asset_key']],(w,h)) if tight_word_bounds else np.array([[a,b],[c,b],[c,d],[a,d]],np.float32)
            # Outside the parent region, its later restoring planes take over.
            # Bounding this obligation prevents a small child hole from causing
            # ever larger restoring sheets at every level of the hierarchy.
            area,clipped=cv2.intersectConvexConvex(rect,parent_polygon.astype(np.float32))
            if area>0 and clipped is not None:rectangles.append(clipped[:,0].astype(float))
        cover=assets[background]
        aspect=cover.rgba.shape[0]/cover.rgba.shape[1]
        for a,b in zip(polygon,np.roll(polygon,-1,axis=0)):
            tangent=(b-a)/np.linalg.norm(b-a)
            outward=np.array([tangent[1],-tangent[0]])
            outside=[p for rect in rectangles for p in _outside(rect,a,outward)]
            if not outside:
                continue
            points=np.asarray(outside)
            u=(points-a)@tangent
            v=(points-a)@outward
            length=float(np.ptp(u))+2
            reach=float(v.max())+1
            if reach <= 1:
                continue
            angle=-math.degrees(math.atan2(tangent[1],tangent[0]))
            def placement(left,right):
                options=[]
                span=right-left+2
                for turn in (0.,90.):
                    required=max(limits.minimum(background)*w,
                        span if turn==0 else reach,
                        reach/aspect if turn==0 else span/aspect)
                    for factor in ((1.,1.25,1.6,2.) if avoid else (1.,)):
                        native=required*factor
                        along= native if turn==0 else native*aspect
                        normal=native*aspect if turn==0 else native
                        for middle in ((left+right)/2,left+along/2-1,right-along/2+1):
                            center=a+tangent*middle+outward*(normal/2)
                            if native<=w and 0<=center[0]<=w and 0<=center[1]<=h:
                                quad=np.array([center+tangent*du*along/2+outward*dv*normal/2
                                               for du,dv in ((-1,-1),(1,-1),(1,1),(-1,1))],np.float32)
                                overlap=sum(cv2.intersectConvexConvex(quad,p)[0] for p in avoid)
                                options.append((overlap,native,center,turn))
                return min(options,key=lambda r:(r[0],r[1])) if options else None
            selected=None;plans=[]
            for tiles in (1,2,4,8):
                stops=np.linspace(float(u.min()),float(u.max()),tiles+1)
                choices=[placement(left,right) for left,right in zip(stops[:-1],stops[1:])]
                if all(c is not None for c in choices):
                    if not compact_papers:selected=choices;break
                    overlap=sum(overlap for overlap,_,_,_ in choices)
                    area=sum(native*native*aspect for _,native,_,_ in choices)
                    complexity=len(choices)*(limits.minimum(background)*w)**2*aspect*.08
                    plans.append(((overlap,area+complexity),choices))
            if compact_papers and plans:selected=min(plans,key=lambda p:p[0])[1]
            if selected is None:
                raise ConvexPartInfeasible('Restoring cover cannot fit the measured canvas bounds')
            for _,native,center,turn in selected:
                layers.append(dict(asset_key=background,x=float(center[0]/w),y=float(center[1]/h),
                    width=float(native/w),angle=float(angle+turn),region=index,
                    purpose='whole_native_parent_restore_outside_region'))
        return layers

    layers=emit(node,parent_key,0,np.array([[0,0],[w,0],[w,h],[0,h]],np.float32))
    if len(layers)>budget:
        raise ConvexPartInfeasible('Region tree exceeds physical layer cap')
    for i,layer in enumerate(layers):
        layer.update(uid=f'CP{i:03d}',z=i)
    validate_stock(layers,assets)
    return layers,dict(nodes=node_count,layers=len(layers),whole_sources_and_all_covers=True,
                       sibling_interference_verified=False,avoid_regions_requested=len(avoid),
                       rotated_native_word_bounds=tight_word_bounds,compact_native_papers=compact_papers,game_executed=False)
