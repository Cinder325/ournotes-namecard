"""Opaque-pixel matching against actual inventory thumbnails, no device input."""
import json
from pathlib import Path
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parent


class UiMatcher:
    def __init__(self, kind,root=ROOT):
        root=Path(root)
        catalog=json.loads((root/'data'/'catalog.json').read_text(encoding='utf-8'))
        self.assets={a['asset_key']:a for a in catalog['assets'] if a['kind']==kind}
        self.variants=[];self.unavailable=[]
        for key,a in self.assets.items():
            path=root/'data'/'images'/f'{a["master_table"]}_{a["master_id"]}.webp'
            try:
                payload=path.read_bytes()
            except OSError as exc:
                self.unavailable.append({'asset_key':key,'file':path.relative_to(root).as_posix(),
                    'reason':'missing_artwork' if isinstance(exc,FileNotFoundError) else 'unreadable_artwork'})
                continue
            try:raw=cv2.imdecode(np.frombuffer(payload,np.uint8),cv2.IMREAD_UNCHANGED) if payload else None
            except cv2.error:raw=None
            if raw is None or raw.ndim!=3 or raw.shape[2] not in (3,4):
                self.unavailable.append({'asset_key':key,'file':path.relative_to(root).as_posix(),'reason':'invalid_image'})
                continue
            native=max(raw.shape[:2])*.2
            sizes={100,102,104}
            if kind=='sticker':sizes.update((101,103))
            if kind=='stamp':
                sizes.update(round(native)+d for d in (-1,0,1))
                sizes.update(round(max(raw.shape[:2])/3)+d for d in (-1,0,1) if 10<=round(max(raw.shape[:2])/3)+d<=106)
                sizes.update(round(max(raw.shape[:2])*.36)+d for d in (-1,0,1) if 10<=round(max(raw.shape[:2])*.36)+d<=106)
            for size in sorted(sizes):
                if kind=='background':
                    small=cv2.resize(raw,(104,58),interpolation=cv2.INTER_AREA)
                else:
                    h,w=raw.shape[:2]
                    ratio=size/max(h,w)
                    small=cv2.resize(raw,(max(1,round(w*ratio)),max(1,round(h*ratio))),interpolation=cv2.INTER_AREA)
                h,w=small.shape[:2]
                alpha=small[:,:,3] if small.shape[2]==4 else np.full((h,w),255,np.uint8)
                # Ignore alpha edges and inventory count overlays.
                mask=(alpha>245).astype(np.uint8)
                mask=cv2.erode(mask,np.ones((3,3),np.uint8))
                if kind=='sticker':
                    yy,xx=np.indices((h,w))
                    mask[(xx+(110-w)//2>=75)&(yy+(110-h)//2>=80)]=0
                if mask.sum()<15:
                    continue
                rgb=cv2.GaussianBlur(small[:,:,:3].astype(np.float32),(3,3),.7)
                self.variants.append((key,rgb,mask))

    def identify(self,frame,cx,cy,category=None,dimmed=False):
        scores={}
        left,top=max(0,round(cx-64)),max(0,round(cy-60))
        right,bottom=min(frame.shape[1],round(cx+64)),min(frame.shape[0],round(cy+60))
        search=cv2.GaussianBlur(frame[top:bottom,left:right].astype(np.float32),(3,3),.7)
        background=np.median(search.reshape(-1,3),axis=0)
        for key,template,mask in self.variants:
            if category is not None and self.assets[key]['category']!=category:
                continue
            h,w=template.shape[:2]
            if h>search.shape[0] or w>search.shape[1]:
                continue
            appearances=[template]
            if dimmed:
                appearances.extend((template*.5,template*.5+background*.5,template*.4+background*.6))
            for appearance in appearances:
                diff=cv2.matchTemplate(search,appearance.astype(np.float32),cv2.TM_SQDIFF,mask=mask)
                minimum,_,where,_=cv2.minMaxLoc(diff)
                error=float(np.sqrt(max(0,minimum)/(int(mask.sum())*3)))
                if key not in scores or error<scores[key]['rmse']:
                    scores[key]={'asset_key':key,'rmse':error,'box':[left+where[0],top+where[1],w,h]}
        ranked=sorted(scores.values(),key=lambda r:r['rmse'])
        best=ranked[0] if ranked else None
        accepted=bool(len(ranked)>1 and best['rmse']<=22 and ranked[1]['rmse']-best['rmse']>=8)
        return {'asset_key':best['asset_key'] if accepted else None,
                'candidates':ranked[:3], 'status':'matched' if accepted else 'review',
                'name':self.assets[best['asset_key']]['names']['simplifiedChinese'] if accepted else None}
