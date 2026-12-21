"""Reusable foreground extraction, optional hints, and feature-weight maps.

R07: cv2.grabCut API (OpenCV implementation, not copied).
R08: U2NETP weights via rembg; input contract/normalization referenced, inference
wrapper independently implemented with cv2.dnn. See technology source ledger.
"""
import cv2
import numpy as np


def largest(mask):
    count,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if count<=1:return np.zeros_like(mask,dtype=bool)
    return labels==(1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA])))


def fill_holes(mask):
    padded=np.pad(mask.astype(np.uint8),1)
    inverse=(1-padded).astype(np.uint8)
    flood=inverse.copy();cv2.floodFill(flood,None,(0,0),2)
    return (padded.astype(bool)|(flood==1))[1:-1,1:-1]


def background_distance(rgb):
    """Deterministic border-color prototypes; a baseline, not semantic AI."""
    h,w=rgb.shape[:2];b=max(1,round(min(h,w)*.025))
    lab=cv2.cvtColor(rgb.astype(np.float32)/255,cv2.COLOR_RGB2LAB)
    samples=np.concatenate((lab[:b].reshape(-1,3),lab[-b:].reshape(-1,3),
                            lab[:,:b].reshape(-1,3),lab[:,-b:].reshape(-1,3)))[::3]
    centers=[np.median(samples,axis=0)]
    for _ in range(5):
        d=np.min([np.sum((samples-c)**2,axis=1) for c in centers],axis=0)
        centers.append(samples[int(np.argmax(d))])
    centers=np.array(centers)
    for _ in range(8):
        labels=np.argmin(((samples[:,None]-centers[None])**2).sum(axis=2),axis=1)
        for k in range(len(centers)):
            if (labels==k).any():centers[k]=np.mean(samples[labels==k],axis=0)
    return np.sqrt(np.min([np.sum((lab-c)**2,axis=2) for c in centers],axis=0))


def apply_hints(labels,hints):
    if not hints:return labels
    h,w=labels.shape
    def point(p):
        if len(p)!=2 or not all(0<=v<=1 for v in p):raise ValueError('Hint coordinates must be normalized to 0..1')
        return [min(w-1,round(p[0]*w)),min(h-1,round(p[1]*h))]
    if hints.get('roi'):
        x0,y0,x1,y1=hints['roi'];left,top=point((x0,y0));right,bottom=point((x1,y1))
        if left>=right or top>=bottom:raise ValueError('Invalid hint ROI')
        outside=np.ones((h,w),bool);outside[top:bottom+1,left:right+1]=False
        labels[outside]=cv2.GC_BGD
    for field,value in [('foreground_strokes',cv2.GC_FGD),('background_strokes',cv2.GC_BGD)]:
        for stroke in hints.get(field,[]):
            radius=float(stroke.get('radius',.012))
            if not 0<radius<=.25:raise ValueError('Invalid stroke radius')
            points=np.array([point(p) for p in stroke['points']],np.int32)
            if not len(points):continue
            thickness=max(1,round(radius*min(h,w)*2))
            cv2.polylines(labels,[points],False,value,thickness)
            for p in points:cv2.circle(labels,tuple(p),max(1,thickness//2),value,-1)
    return labels


def graphcut(rgb,labels,hints=None,seed=7):
    labels=apply_hints(labels.copy(),hints)
    if not np.isin(labels,[0,1,2,3]).all():raise ValueError('Invalid GrabCut labels')
    if not np.isin(labels,[1,3]).any() or not np.isin(labels,[0,2]).any():
        raise ValueError('Need foreground and background evidence')
    cv2.setRNGSeed(seed)
    background=np.zeros((1,65),np.float64);foreground=background.copy()
    cv2.grabCut(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),labels,None,background,foreground,5,cv2.GC_INIT_WITH_MASK)
    mask=np.isin(labels,[cv2.GC_FGD,cv2.GC_PR_FGD])
    return fill_holes(largest(mask))


def neural_mask(rgb,model):
    """U2NETP preprocessing from public model interface; fixed weights, CPU."""
    image=cv2.resize(rgb,(320,320),interpolation=cv2.INTER_LINEAR).astype(np.float32)
    image/=max(float(image.max()),1)
    image=(image-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
    net=cv2.dnn.readNetFromONNX(str(model))
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    net.setInput(image.transpose(2,0,1)[None])
    names=net.getUnconnectedOutLayersNames();outputs=net.forward(names)
    prediction=outputs[0][0,0]
    prediction=(prediction-prediction.min())/max(float(np.ptp(prediction)),1e-8)
    return cv2.resize(prediction,(rgb.shape[1],rgb.shape[0]),interpolation=cv2.INTER_LINEAR),names


def _paired_subjects(rgb,model,seed):
    # A whole-frame saliency map often collapses a two-shot to the darker
    # figure. Require two independent tall responses with separated tops
    # before accepting either half; crossed hands below them can stay joined.
    h,w=rgb.shape[:2]
    if w<1.35*h or h<96:return None
    halves=np.split(rgb,[w//2],axis=1)
    masks=[]
    for i,part in enumerate(halves):
        probability,_=neural_mask(part,model)
        upper=probability[round(h*.05):round(h*.37)]
        edge=max(2,int(w*.038))
        inside=upper[:,-edge:] if i==0 else upper[:,:edge]
        if (np.mean(inside>.5)>.13 or not .065<np.mean(upper>.68)<.67
                or np.mean(probability>.9)<.06 or np.mean(probability<.06)<.08):
            return None
        labels=np.full(probability.shape,cv2.GC_PR_BGD,np.uint8)
        labels[probability>.4]=cv2.GC_PR_FGD;labels[probability>.87]=cv2.GC_FGD
        labels[probability<.05]=cv2.GC_BGD
        part_mask=graphcut(part,labels,seed=seed)
        ys,xs=np.nonzero(part_mask)
        if not len(ys) or np.ptp(ys)<.68*h or not .09<part_mask.mean()<.7:return None
        head=part_mask[:round(h*.38)]
        if not .06<head.mean()<.64 or np.mean((head[:,-edge:] if i==0 else head[:,:edge]))>.14:return None
        masks.append(part_mask)
    return np.hstack(masks)


def extract_subject(rgb,method='grabcut',model=None,hints=None,seed=7,*,paired=False):
    h,w=rgb.shape[:2]
    if method in ('color','grabcut'):
        distance=background_distance(rgb)
        proposal=largest(cv2.morphologyEx((distance>28).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8)))
    metadata={'method':method,'seed':seed,'hints_used':bool(hints),'semantic_identity_verified':False}
    metadata['technical_references']=(["R07"] if 'grabcut' in method else [])+(["R08"] if 'u2netp' in method else [])
    if method=='color':mask=proposal
    elif method=='grabcut':
        yy,xx=np.nonzero(proposal)
        if not len(xx):raise ValueError('No color proposal; use a model or subject hints')
        dx=max(15,round((xx.max()-xx.min())*.3));dy=max(15,round((yy.max()-yy.min())*.3))
        inside=np.zeros((h,w),bool)
        inside[max(0,yy.min()-dy):min(h,yy.max()+dy+1),max(0,xx.min()-dx):min(w,xx.max()+dx+1)]=True
        labels=np.full((h,w),cv2.GC_BGD,np.uint8);labels[inside]=cv2.GC_PR_FGD
        labels[inside&(distance<7)]=cv2.GC_PR_BGD
        core=cv2.erode(proposal.astype(np.uint8),np.ones((5,5),np.uint8))>0
        labels[core]=cv2.GC_FGD
        mask=graphcut(rgb,labels,hints,seed)
    elif method in ('u2netp','u2netp_grabcut'):
        if model is None:raise ValueError('Explicit local model path required')
        pair=_paired_subjects(rgb,model,seed) if paired and not hints else None
        if pair is not None:
            metadata['paired_subjects']=True
            mask=pair
        else:
            probability,names=neural_mask(rgb,model);metadata['output_names']=list(names)
            if method=='u2netp':mask=fill_holes(largest(probability>.5))
            else:
                labels=np.full((h,w),cv2.GC_PR_BGD,np.uint8)
                labels[probability>.4]=cv2.GC_PR_FGD
                labels[probability>.92]=cv2.GC_FGD;labels[probability<.04]=cv2.GC_BGD
                mask=graphcut(rgb,labels,hints,seed)
    else:raise ValueError('Unknown extraction method')
    if not mask.any():raise ValueError('No subject mask')
    yy,xx=np.nonzero(mask)
    metadata.update({'area_fraction':float(mask.mean()),'bbox_xyxy':[int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)],
                     'image_size':[w,h],'touches_border':bool(mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any()),
                     'source_rgb_modified':False})
    rgba=np.concatenate((rgb,(mask.astype(np.uint8)*255)[:,:,None]),axis=2)
    return rgba,metadata


def feature_map(rgb,mask):
    """Generic local contrast/rare-color importance, not an eye/face detector."""
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)/255
    contrast=np.abs(gray-cv2.GaussianBlur(gray,(0,0),max(1,min(mask.shape)/90)))
    distance=cv2.distanceTransform(mask.astype(np.uint8),cv2.DIST_L2,3)
    confidence=np.clip(distance/max(2,min(mask.shape)*.007),0,1)
    importance=np.clip(contrast*4,0,1)*mask*confidence
    # Interior dark details (e.g. a mouth) need more weight than broad body fill.
    interior=cv2.distanceTransform(mask.astype(np.uint8),cv2.DIST_L2,3)>max(2,min(mask.shape)*.008)
    detail=interior&(gray<.32)
    importance=np.maximum(importance,detail.astype(np.float32)*.9)
    hsv=cv2.cvtColor(rgb.astype(np.float32)/255,cv2.COLOR_RGB2HSV)
    neutral=mask&(hsv[:,:,1]<.25)&(hsv[:,:,2]>.42)
    neutral=largest(cv2.morphologyEx(neutral.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8)))
    if neutral.sum()>mask.sum()*.03:
        contour=cv2.morphologyEx(neutral.astype(np.uint8),cv2.MORPH_GRADIENT,np.ones((5,5),np.uint8))>0
        importance=np.maximum(importance,(contour&mask).astype(np.float32)*.95)
        importance=np.maximum(importance,neutral.astype(np.float32)*.2)
    return importance
