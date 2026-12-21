"""R00/R42: continuous paths within an observed region, not texture tracing.

Player hair masses motivate coherent text direction. The distance field is
our own analysis descriptor; only complete native words are exported.
"""
import heapq
import math

import cv2
import numpy as np


def crown_geodesic_flow(region):
    """Top-rooted eight-neighbour distance gradient within a supplied mask.

    Outside pixels and unconnected components never provide shortcuts through
    a white face. This is a layout direction proposal, not a hair detector.
    """
    region=np.asarray(region,bool);yy,xx=np.nonzero(region)
    if not len(xx):raise ValueError('A nonempty observed region is required')
    h,w=region.shape;top=int(yy.min());bottom=int(yy.max())
    crown=region&(np.indices(region.shape)[0]<=top+max(2,round((bottom-top)*.025)))
    cy,cx=np.nonzero(crown);middle=float(np.median(cx))
    seed=crown&(abs(np.indices(region.shape)[1]-middle)<=max(2,(xx.max()-xx.min())*.035))
    distance=np.full(region.shape,np.inf,np.float32);queue=[]
    for y,x in zip(*np.nonzero(seed)):
        distance[y,x]=0.;heapq.heappush(queue,(0.,int(y),int(x)))
    steps=[(dy,dx,math.hypot(dx,dy)) for dy,dx in
           ((0,1),(0,-1),(1,0),(-1,0),(1,1),(1,-1),(-1,1),(-1,-1))]
    while queue:
        value,y,x=heapq.heappop(queue)
        if value>float(distance[y,x])+1e-4:continue
        for dy,dx,cost in steps:
            ny,nx=y+dy,x+dx
            if not 0<=ny<h or not 0<=nx<w or not region[ny,nx]:continue
            # A diagonal must not cross the corner of an excluded face pixel.
            if dx and dy and not (region[y,nx] and region[ny,x]):continue
            new=value+cost
            if new<float(distance[ny,nx])-1e-4:
                distance[ny,nx]=new;heapq.heappush(queue,(new,ny,nx))
    valid=region&np.isfinite(distance)
    weight=cv2.GaussianBlur(valid.astype(np.float32),(0,0),4.)
    potential=cv2.GaussianBlur(np.where(valid,distance,0.).astype(np.float32),(0,0),4.)/np.maximum(weight,1e-6)
    gx=cv2.Sobel(potential,cv2.CV_32F,1,0);gy=cv2.Sobel(potential,cv2.CV_32F,0,1)
    stable=valid&(np.hypot(gx,gy)>.1)
    angle=np.arctan2(gy,gx)
    return angle,stable,{'route':'top_rooted_geodesic','root_pixels':int(seed.sum()),
        'root_x':middle,'reachable_region_pixels':int(valid.sum()),'unreachable_region_pixels':int((region&~valid).sum()),
        'face_shortcuts_allowed':False,'not_a_hair_segmenter':True}


def boundary_hair_flow(region):
    """Follow the supplied hair contour locally, retaining interior root flow.

    The two directions blend in doubled-angle space: text orientation is
    axial, so opposite tangents must not cancel. Face holes stay excluded.
    """
    region=np.asarray(region,bool);base,stable,report=crown_geodesic_flow(region)
    inside=cv2.distanceTransform(region.astype(np.uint8),cv2.DIST_L2,5)
    outside=cv2.distanceTransform((~region).astype(np.uint8),cv2.DIST_L2,5)
    signed=cv2.GaussianBlur(inside-outside,(0,0),1.5)
    gx=cv2.Sobel(signed,cv2.CV_32F,1,0);gy=cv2.Sobel(signed,cv2.CV_32F,0,1)
    tangent=np.arctan2(gy,gx)+np.pi/2
    local=stable&(np.hypot(gx,gy)>.5)
    blend=np.where(local,np.clip((16-inside)/12,0,1),0)
    u=(1-blend)*np.cos(2*base)+blend*np.cos(2*tangent)
    v=(1-blend)*np.sin(2*base)+blend*np.sin(2*tangent)
    reliable=np.hypot(u,v)>.15
    angle=np.where(reliable,.5*np.arctan2(v,u),base)
    return angle,stable,dict(report,route='native_region_boundary_and_root_flow',
        contour_guided_pixels=int((blend>.5).sum()),analysis_only=True)


def hair_structure_weights(region,eyes):
    """Reserve importance for visible front hair borders, not source highlights."""
    centers=np.array([e['center'] for e in eyes],float);mid=centers.mean(0)
    gap=float(np.linalg.norm(centers[0]-centers[1]));yy,xx=np.indices(region.shape)
    distance=cv2.distanceTransform(np.asarray(region,np.uint8),cv2.DIST_L2,5)
    near=np.clip(1-distance/10,0,1)
    front=(abs(xx-mid[0])<gap*1.05)&(yy>mid[1]-gap*1.35)&(yy<mid[1]+gap*.35)
    weight=1+near*(1+front*3)
    return weight.astype(np.float32)
