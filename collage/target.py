"""Shared target and mask loading for offline layout preparation."""
import cv2
import numpy as np


def read_target(path,width,height):
    from pathlib import Path
    raw=cv2.imdecode(np.frombuffer(Path(path).read_bytes(),np.uint8),cv2.IMREAD_UNCHANGED)
    return fit_target(raw,width,height)


def fit_target(raw,width,height):
    """Fit a decoded grayscale, BGR or BGRA image onto the white card."""
    if raw is None:raise ValueError('Cannot decode target image')
    if raw.ndim==2:raw=cv2.cvtColor(raw,cv2.COLOR_GRAY2BGR)
    if raw.shape[2]==4:
        alpha=raw[:,:,3:4].astype(np.float32)/255
        raw=raw[:,:,:3]*alpha+255*(1-alpha)
    raw=cv2.cvtColor(raw.astype(np.uint8),cv2.COLOR_BGR2RGB).astype(np.float32)/255
    h,w=raw.shape[:2];ratio=min(width/w,height/h)
    resized=cv2.resize(raw,(round(w*ratio),round(h*ratio)),interpolation=cv2.INTER_AREA)
    image=np.ones((height,width,3),np.float32)
    y=(height-resized.shape[0])//2;x=(width-resized.shape[1])//2
    image[y:y+resized.shape[0],x:x+resized.shape[1]]=resized
    return image,{'original_size':[w,h],'fit':'contain','offset':[x,y],'scale':ratio}


def read_map(path,fit,width,height):
    from pathlib import Path
    raw=cv2.imdecode(np.frombuffer(Path(path).read_bytes(),np.uint8),cv2.IMREAD_GRAYSCALE)
    return fit_map(raw,fit,width,height)


def fit_map(raw,fit,width,height):
    if raw is None or list(raw.shape[::-1])!=fit['original_size']:
        raise ValueError('Map dimensions must equal the target dimensions')
    w,h=fit['original_size'];x,y=fit['offset'];ratio=fit['scale']
    scaled=cv2.resize(raw.astype(np.float32)/255,(round(w*ratio),round(h*ratio)),interpolation=cv2.INTER_AREA)
    result=np.zeros((height,width),np.float32);result[y:y+scaled.shape[0],x:x+scaled.shape[1]]=scaled
    return result
