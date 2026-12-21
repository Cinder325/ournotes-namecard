"""Observed per-material sizes plus explicitly labeled conservative inference."""


import math

import numpy as np


def selection_fits(pose,asset,canvas,calibration):
    """R00. Measured handle envelope on the 1280 x 720 editor."""
    x,y,w,h=canvas
    ratio=calibration.get('width_ratio',1.)
    if not math.isfinite(ratio) or ratio<=0:raise ValueError('Invalid calibrated selection ratio')
    inner=pose['width']*w/ratio
    original=calibration.get('default_selection',{})
    aspect=((original['outer_height']-36)/(original['outer_width']-36)
            if original.get('outer_width',0)>36 and original.get('outer_height',0)>36
            else asset.rgba.shape[0]/asset.rgba.shape[1])
    ow,oh=inner+36,inner*aspect+36
    angle=math.radians(pose['angle']);c,s=math.cos(angle),math.sin(angle)
    bw,bh=abs(c)*ow+abs(s)*oh,abs(s)*ow+abs(c)*oh
    if pose.get('purpose')=='ink_fill' and abs(angle)>1e-6:
        # A text fill starts unrotated. During rotation the short edge
        # may become the longest vertical extent before the final pose.
        sweep=min(abs(math.remainder(angle,2*math.pi)),math.pi/2)
        ax=min(sweep,math.atan2(oh,ow))
        ay=min(sweep,math.atan2(ow,oh))
        bw=max(bw,math.cos(ax)*ow+math.sin(ax)*oh)
        bh=max(bh,math.sin(ay)*ow+math.cos(ay)*oh)
    offset=np.asarray(calibration.get('offset_per_width',[0.,0.]))*pose['width']*w
    cx=x+pose['x']*w-(c*offset[0]+s*offset[1])
    cy=y+pose['y']*h-(-s*offset[0]+c*offset[1])
    # All four controls are needed during scale/rotation at staging. At
    # the final location only translation remains: two adjacent measured
    # controls can confirm that rigid move without clicking inferred icons.
    # Requiring four at the final corner over-zooms tiny pieces until their
    # body is covered by control hitboxes and cannot be dragged at all.
    sx,sy=x+w/2,y+h/2
    if sx-bw/2<100 or sx+bw/2>1180 or sy-bh/2<105 or sy+bh/2>620:return False
    points=[(cx+c*dx+s*dy,cy-s*dx+c*dy) for dx,dy in
            ((-ow/2,-oh/2),(ow/2,-oh/2),(ow/2,oh/2),(-ow/2,oh/2))]
    visible=[100<=px<=1180 and 105<=py<=620 for px,py in points]
    return any(visible[i] and visible[(i+1)%4] for i in range(4))


class SizeLimits:
    def __init__(self,assets,profile=None,fallback=.06):
        self.assets=assets;self.profile=profile or {};self.fallback=fallback

    def minimum(self,key):
        measured=self.profile.get('asset_limits',{}).get(key)
        if measured:return float(measured['minimum_visible_width'])
        a=self.assets[key]
        coefficient=self.profile.get('stamp_normalized_scale_per_source_pixel')
        if a.kind=='stamp' and coefficient:
            return max(.001,float(coefficient)*a.rgba.shape[1])
        return float(self.profile.get('unknown_asset_minimum_width',self.fallback))

    def describe(self,keys):
        measured=self.profile.get('asset_limits',{})
        return {'source':self.profile.get('source_image'),'source_sha256':self.profile.get('source_sha256'),
            'status':'observed reference sizes and conservative working sizes; not verified absolute game minima',
            'limits':{k:{'minimum_visible_width':self.minimum(k),
                         'basis':measured[k].get('basis','observed reference') if k in measured else
                         ('inferred same stamp scale' if self.assets[k].kind=='stamp' and self.profile.get('stamp_normalized_scale_per_source_pixel') else 'conservative fallback; unverified')}
                      for k in keys}}
