"""Small visible strokes made by actual, full-size background layers (R00/R10).

Two translated light sheets cover a dark rectangle. The light artwork is used
unchanged, including notebook rules; there is no synthetic white erase brush.
"""
import math
import numpy as np


def choose_background_pair(assets):
    dark=[];light=[]
    for key,a in assets.items():
        if not a.auxiliary:continue
        rgb=a.rgba[:,:,:3];alpha=a.rgba[:,:,3]
        mean=(rgb*alpha[:,:,None]).sum(axis=(0,1))/max(float(alpha.sum()),1e-6)
        if float(mean.max())<.15 and float(rgb.std())<.01:dark.append((float(mean.mean()),key))
        if float(mean.min())>.8 and float(np.ptp(mean))<.15:light.append((-float(mean.mean()),key))
    if not dark or not light:return None
    return min(dark)[1],min(light)[1]


def rectangle_layers(assets,dark_key,cover_key,center,length,thickness,angle,width,canvas_size):
    w,h=canvas_size
    dark=assets[dark_key];cover=assets[cover_key]
    aspect=dark.rgba.shape[0]/dark.rgba.shape[1]
    if abs(aspect-cover.rgba.shape[0]/cover.rgba.shape[1])>1e-5:
        raise ValueError('Macro requires matching native aspect ratios; no stretching is allowed')
    full_w=width*w;full_h=full_w*aspect
    if not 0<length<full_w or not 0<thickness<full_h:raise ValueError('Invalid exposed rectangle')
    radians=math.radians(angle);rotation=np.array([[math.cos(radians),math.sin(radians)],[-math.sin(radians),math.cos(radians)]])
    center=np.asarray(center,float);result=[]
    # Larger real cover sheets avoid coincident rotated edges leaking black seams.
    cover_w=full_w*1.07;cover_h=cover_w*aspect
    pad_x=(cover_w-full_w)/2;pad_y=(cover_h-full_h)/2
    configurations=[(dark_key,full_w,full_h,0,0),
                    (cover_key,cover_w,cover_h,-pad_x,thickness),
                    (cover_key,cover_w,cover_h,length,-pad_y)]
    for key,item_w,item_h,left,top in configurations:
        offset=np.array([left+item_w/2-length/2,top+item_h/2-thickness/2])
        position=center+rotation@offset
        result.append({'asset_key':key,'x':float(position[0]/w),'y':float(position[1]/h),
                       'width':float(item_w/w),'angle':float(angle)})
    return result


def composite_bundle(renderer,poses):
    rasters=[renderer.raster(pose) for pose in poses]
    if any(r is None for r in rasters):return None
    x0=min(r[0][0] for r in rasters);y0=min(r[0][1] for r in rasters)
    x1=max(r[0][2] for r in rasters);y1=max(r[0][3] for r in rasters)
    rgba=np.zeros((y1-y0,x1-x0,4),np.float32)
    for (a,b,c,d),sprite in rasters:
        old=rgba[b-y0:d-y0,a-x0:c-x0]
        old[:,:,:3]=sprite[:,:,:3]+old[:,:,:3]*(1-sprite[:,:,3:4])
        old[:,:,3]=sprite[:,:,3]+old[:,:,3]*(1-sprite[:,:,3])
    return (x0,y0,x1,y1),rgba
