from functools import lru_cache
import math
from pathlib import Path
import cv2
import numpy as np


class Renderer:
    def __init__(self,assets,width,height,background=(1.,1.,1.),reference_width=816):
        self.assets=assets;self.width=width;self.height=height
        self.background=np.array(background,np.float32)
        self.reference_width=reference_width

    @lru_cache(maxsize=512)
    def sprite(self,key,width_px,angle):
        original=self.assets[key].rgba
        h,w=original.shape[:2]
        premult=original.copy();premult[:,:,:3]*=premult[:,:,3:4]
        h=max(1,round(h*width_px/w));w=max(1,width_px)
        image=cv2.resize(premult,(w,h),interpolation=cv2.INTER_AREA)
        rad=math.radians(angle)
        ow=max(1,math.ceil(abs(w*math.cos(rad))+abs(h*math.sin(rad))))
        oh=max(1,math.ceil(abs(h*math.cos(rad))+abs(w*math.sin(rad))))
        matrix=cv2.getRotationMatrix2D((w/2,h/2),angle,1)
        matrix[:,2]+=(ow/2-w/2,oh/2-h/2)
        return cv2.warpAffine(image,matrix,(ow,oh),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)

    def raster(self,layer):
        if self.assets[layer['asset_key']].kind=='background':return self.background_raster(layer)
        image=self.sprite(layer['asset_key'],max(1,round(layer['width']*self.width)),round(layer['angle'],2))
        h,w=image.shape[:2]
        left=round(layer['x']*self.width-w/2);top=round(layer['y']*self.height-h/2)
        x0,y0=max(0,left),max(0,top);x1,y1=min(self.width,left+w),min(self.height,top+h)
        if x0>=x1 or y0>=y1:return None
        return (x0,y0,x1,y1),image[y0-top:y1-top,x0-left:x1-left]

    def background_raster(self,layer):
        """Observed-calibrated native affine model for fine ruled textures.

        Integer intermediate resize/area sampling loses the game's thin rules.
        Render unchanged source RGBA at the measured 816-pixel reference view,
        then scale that observed appearance for an offline preview. This is a
        fitted rendering model, not a claim to know the game's shader source.
        """
        asset=self.assets[layer['asset_key']];a=asset.rgba;sh,sw=a.shape[:2]
        rw=self.reference_width;rh=rw*self.height/self.width
        cx=layer['x']*rw;cy=layer['y']*rh;scale=layer['width']*rw/sw
        rad=math.radians(layer['angle']);c=math.cos(rad)*scale;s=math.sin(rad)*scale
        ew=abs(c)*sw+abs(s)*sh;eh=abs(s)*sw+abs(c)*sh
        gx0=max(0,math.floor(cx-ew/2)-1);gy0=max(0,math.floor(cy-eh/2)-1)
        gx1=min(rw,math.ceil(cx+ew/2)+1);gy1=min(round(rh),math.ceil(cy+eh/2)+1)
        if gx1<=gx0 or gy1<=gy0:return None
        matrix=np.array([[c,s,cx-gx0-.5-c*(sw-1)/2-s*(sh-1)/2],
                         [-s,c,cy-gy0-.5+s*(sw-1)/2-c*(sh-1)/2]],float)
        if asset.premult_cache is None:
            asset.premult_cache=a.copy();asset.premult_cache[:,:,:3]*=a[:,:,3:4]
        premult=asset.premult_cache
        sprite=cv2.warpAffine(premult,matrix,(gx1-gx0,gy1-gy0),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        # Clamp texture samples at the quad edge, rather than interpolating
        # transparent pixels across one *source* texel (wrong on upscaling).
        yy,xx=np.indices(sprite.shape[:2]);dx=xx-matrix[0,2];dy=yy-matrix[1,2]
        determinant=c*c+s*s
        u=(c*dx-s*dy)/determinant;v=(s*dx+c*dy)/determinant
        inside=(u>=-.5)&(u<sw-.5)&(v>=-.5)&(v<sh-.5)
        sprite*=inside[:,:,None]
        factor=self.width/rw
        x0=max(0,math.floor(gx0*factor));y0=max(0,math.floor(gy0*factor))
        x1=min(self.width,math.ceil(gx1*factor));y1=min(self.height,math.ceil(gy1*factor))
        if factor!=1:
            sprite=cv2.resize(sprite,(x1-x0,y1-y0),interpolation=cv2.INTER_AREA if factor<1 else cv2.INTER_LINEAR)
        return (x0,y0,x1,y1),sprite

    def blank(self):return np.broadcast_to(self.background,(self.height,self.width,3)).copy()

    def paint(self,canvas,layer,inplace=True):
        raster=self.raster(layer)
        result=canvas if inplace else canvas.copy()
        if raster:
            (x0,y0,x1,y1),rgba=raster
            result[y0:y1,x0:x1]=rgba[:,:,:3]+result[y0:y1,x0:x1]*(1-rgba[:,:,3:4])
        return result

    def render(self,layers):
        canvas=self.blank()
        for layer in layers:self.paint(canvas,layer)
        return canvas

    def visibility(self,layers):
        remaining=np.ones((self.height,self.width),np.float32)
        rows=[]
        for layer in reversed(layers):
            raster=self.raster(layer)
            if not raster:
                rows.append({'uid':layer['uid'],'visible_fraction':0.});continue
            (x0,y0,x1,y1),rgba=raster;alpha=rgba[:,:,3]
            visible=float((alpha*remaining[y0:y1,x0:x1]).sum())
            total=float(alpha.sum())
            rows.append({'uid':layer['uid'],'visible_fraction':visible/max(total,1e-6)})
            remaining[y0:y1,x0:x1]*=1-alpha
        return list(reversed(rows))


def save_rgb(path,image):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    ok,raw=cv2.imencode('.png',cv2.cvtColor(np.clip(image*255,0,255).astype(np.uint8),cv2.COLOR_RGB2BGR))
    if not ok:raise RuntimeError('Cannot encode preview')
    path.write_bytes(raw.tobytes())
