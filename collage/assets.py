from dataclasses import dataclass
import json
from pathlib import Path
import cv2
import numpy as np


@dataclass
class Asset:
    key: str
    name: str
    kind: str
    capacity: int | None
    rgba: np.ndarray
    color: np.ndarray
    text: bool
    original_size: tuple
    crop: tuple
    source: str
    auxiliary: bool = False
    premult_cache: np.ndarray | None = None


def load_library(root,inventory_path,usage_rules,background_objects=None,*,keys=None):
    root=Path(root)
    catalog=json.loads((root/'data/catalog.json').read_text(encoding='utf-8'))
    inventory=json.loads(Path(inventory_path).read_text(encoding='utf-8'))
    known={a['asset_key']:a for a in catalog['assets']}
    assets={}; excluded=[];background_objects=background_objects or {}
    for item in inventory['assets']:
        key=item['asset_key']; meta=known.get(key)
        if not meta or (keys is not None and key not in keys):continue
        auxiliary=meta['kind']=='background' and key in background_objects and background_objects[key].get('enabled') is True
        if meta['kind']=='background' and not auxiliary:continue
        reason=None
        policy=usage_rules.get(meta['master_table'],'finite')
        if auxiliary:policy=background_objects[key].get('usage_policy','finite')
        count=item.get('available_count')
        if item.get('ownership')!='owned':reason='ownership_not_confirmed'
        elif item.get('count_conflict'):reason='count_conflict'
        elif item.get('selectable_now') is False:reason='currently_unavailable'
        elif policy=='unlimited':capacity=None
        elif isinstance(count,int) and not isinstance(count,bool) and count>0:capacity=count
        else:reason='finite_count_unknown_or_zero'
        if reason:
            excluded.append({'asset_key':key,'reason':reason});continue
        path=root/'data/images'/f'{meta["master_table"]}_{meta["master_id"]}.webp'
        if not path.is_file():
            excluded.append({'asset_key':key,'reason':'artwork_missing'});continue
        image=cv2.imdecode(np.frombuffer(path.read_bytes(),np.uint8),cv2.IMREAD_UNCHANGED)
        if image is None:raise ValueError(f'Invalid image: {path}')
        if image.ndim==2:image=cv2.cvtColor(image,cv2.COLOR_GRAY2BGRA)
        elif image.shape[2]==3:image=cv2.cvtColor(image,cv2.COLOR_BGR2BGRA)
        image=cv2.cvtColor(image,cv2.COLOR_BGRA2RGBA)
        yy,xx=np.nonzero(image[:,:,3]>8)
        if not len(xx):continue
        box=(int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1))
        x0,y0,x1,y1=box
        rgba=image[y0:y1,x0:x1].astype(np.float32)/255
        solid=rgba[:,:,3]>.8
        chroma=np.ptp(rgba[:,:,:3],axis=2)>.2
        selected=solid&chroma
        if selected.sum()<10:selected=solid
        color=np.median(rgba[:,:,:3][selected],axis=0) if selected.any() else np.array([.5]*3)
        assets[key]=Asset(key,meta['names'].get('simplifiedChinese',key),meta['kind'],capacity,rgba,color,
                          meta['kind']=='stamp' and meta.get('category')==2,
                          (image.shape[1],image.shape[0]),box,str(path.relative_to(root)),auxiliary)
    return assets,{'account_label':inventory['account_label'],'catalog_commit':catalog['source_commit'],
                   'usage_rules':usage_rules,'finite_types':sum(a.capacity is not None for a in assets.values()),
                   'finite_available_uses':sum(a.capacity or 0 for a in assets.values()),
                   'unlimited_types':sum(a.capacity is None for a in assets.values()),
                   'independent_background_objects':[k for k,a in assets.items() if a.auxiliary],
                   'excluded':excluded}


def validate_stock(layers,assets):
    counts={}
    for layer in layers:
        key=layer['asset_key']
        if key not in assets:raise ValueError(f'Asset outside usable inventory: {key}')
        counts[key]=counts.get(key,0)+1
        if assets[key].capacity is not None and counts[key]>assets[key].capacity:
            raise ValueError(f'Finite stock exceeded: {key}')
    return counts
