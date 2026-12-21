"""R00/R09/R10/R35/R42. Compile a portrait into actual editor materials.

The rich render is a design reference only. Each output operation names a
whole owned, measured asset. No masks, source pixels or borrowed RGB are
accepted by the placement interface.
"""
import cv2
import numpy as np

from .assets import validate_stock
from .limits import SizeLimits, selection_fits
from .portrait_ribbons import background


def representatives(frames, count):
    """Sample actual poses by presentation time, keeping cuts distinct."""
    if not frames or type(count) is not int or count < 1:
        raise ValueError('请至少选择一张名片')
    # Blink transitions can use the same input frame but have different
    # exposures. Do not turn a one-tick interpolated blink into a still.
    poses = {}
    for f in frames:
        old = poses.get(f['source'])
        if old is None or f['stop']-f['start'] > old['stop']-old['start']:
            poses[f['source']] = f
    pool = list(poses.values())
    if len(pool) <= count:
        return pool
    if count == 1:
        return pool[:1]
    chosen = []
    for f in pool:
        if not chosen or f['shot'] != chosen[-1]['shot']:
            chosen.append(f)
    if len(chosen) > count:
        chosen = [chosen[i] for i in np.rint(np.linspace(0, len(chosen)-1, count)).astype(int)]
    # Use a representative pose from the middle of each cut rather than
    # its first transitional drawing.
    for i, f in enumerate(chosen):
        cut = [p for p in pool if p['shot'] == f['shot']]
        chosen[i] = cut[len(cut)//2]
    while len(chosen) < count:
        def score(f):
            return min(abs(f['start']-p['start']) for p in chosen)
        chosen.append(max(pool, key=score))
    return sorted(chosen, key=lambda f:f['start'])


def key_poses(performance, count, selected=None):
    """Select after tracking. Keep one pose per linked cut for hair fitting."""
    from itertools import groupby
    frames = performance['frames']
    if selected is None:
        selected = {f['source'] for f in representatives(frames, count)}
    elif len(selected)!=count or not selected.issubset({f['source'] for f in frames}):
        raise ValueError('指定的时间点没有对应原帧')
    kept = []
    for _, group in groupby(frames, key=lambda f:f['shot']):
        cut = list(group)
        poses = [f for f in cut if f['source'] in selected]
        if not poses:
            poses = [cut[len(cut)//2]]
        for j, f in enumerate(poses):
            a = poses[j]['start'] if j else cut[0]['start']
            b = poses[j+1]['start'] if j+1 < len(poses) else cut[-1]['stop']
            kept.append(dict(f, start=a, stop=b))
    return dict(performance, frames=kept), selected


def _surface(renderer, layers):
    top = np.full((renderer.height,renderer.width), -1, np.int16)
    image = renderer.blank()
    for i, p in enumerate(layers):
        rec = renderer.raster(p)
        if not rec:
            continue
        (x,y,a,b), rgba = rec
        top[y:b,x:a][rgba[:,:,3] > .5] = i
        image[y:b,x:a] *= 1 - rgba[:,:,3:4]
        image[y:b,x:a] += rgba[:,:,:3]
    return top, image


def _ink(renderer, key, width, angle):
    sprite = renderer.sprite(key, width, angle)
    distance = np.linalg.norm(sprite[:,:,:3]-renderer.assets[key].color, axis=2)
    return sprite[:,:,3]*np.clip(1.-2.*distance, 0, 1)


def _fits_editor(candidate, renderer, limits):
    # Use the second measured zoom stop when searching. Reserve the
    # last stop for actual view drift, not for choosing a larger letter.
    view = limits.profile.get('card_view')
    if not view:
        return True
    key = candidate['asset_key']
    return selection_fits(dict(candidate, purpose='ink_fill'), renderer.assets[key],
                          view['canvas'], view['calibrations'][key])


def _oblique_fill(renderer,top,index,mask,keys,limits,guard):
    """Try slanted lettering when a rectangular guard makes both eyes lose colour."""
    height,width=mask.shape
    y,x=np.where(mask)
    n=len(x)
    # Invisible parts of the real glyph may extend under upper sheets. Use
    # its alpha footprint instead of the much larger rotated bounding box.
    scale=4
    weight=np.where(mask,1.,np.where(top<=index,-2.5,0.)).astype(np.float32)
    field=cv2.resize(weight,(width//scale,round(height/scale)),interpolation=cv2.INTER_AREA)
    best,solution=.36,None
    for k in keys[:2]:
        for span in (510,384,330,276,235,189):
            if span < limits.minimum(k)*width:
                continue
            for angle in (14,166,-14,194,71,109,251,289,39,141):
                stamp=renderer.sprite(k,span,angle)
                h,w=stamp.shape[:2]
                hg,wg=max(1,round(h/scale)),max(1,round(w/scale))
                part=cv2.resize(stamp,(wg,hg),interpolation=cv2.INTER_AREA)
                ink=part[:,:,3]*np.clip(1.-2.*np.linalg.norm(part[:,:,:3]-renderer.assets[k].color,axis=2),0.,1.)
                sx,sy=wg//2,hg//2
                canvas=cv2.copyMakeBorder(field,sy,hg-sy,sx,wg-sx,cv2.BORDER_CONSTANT,value=0.)
                scores=cv2.matchTemplate(canvas,ink.astype(np.float32),cv2.TM_CCORR)
                for _ in range(3):
                    _,value,_,(u,v)=cv2.minMaxLoc(scores)
                    if value*scale*scale < n*.26:
                        break
                    scores[max(0,v-1):v+2,max(0,u-1):u+2]=-1e8
                    candidate=dict(asset_key=k,width=span/width,angle=angle,
                                   x=min(1.,(u+(wg*.5-sx))*scale/width),
                                   y=min(1.,(v+(hg*.5-sy))*scale/height))
                    if not _fits_editor(candidate, renderer, limits):
                        continue
                    (l,t,r,b),rgba=renderer.raster(candidate)
                    area=mask[t:b,l:r]
                    free=(top[t:b,l:r]<=index) & (rgba[:,:,3]>.12)
                    if np.count_nonzero(free & (guard[t:b,l:r]==0))>2:
                        continue
                    fill=np.linalg.norm(rgba[:,:,:3][area]-renderer.assets[k].color,axis=1)<.26
                    score=(fill.sum()-.86*np.count_nonzero(free&~area))/n
                    if score>best:
                        best,solution=score,candidate
                        if best>.9:
                            return solution
    return solution


def _fit_stamp(renderer, top, index, mask, keys, limits, *, lip=False):
    """Match a visible patch against whole letters behind existing covers."""
    y, x = np.where(mask)
    height, width = mask.shape
    left, upper = int(x.min()), int(y.min())
    w, h = int(np.ptp(x))+1, int(np.ptp(y))+1
    # Count all exposed pixels in the candidate's rectangle, including
    # transparent margins. The final raster check bounds any actual spill.
    cost = cv2.integral(np.uint8((top <= index) & ~mask))
    sample = cv2.resize(np.float32(mask[upper:upper+h,left:left+w]),
                        (max(1,round(w/3)),max(1,round(h/3))),interpolation=cv2.INTER_AREA)
    ph, pw = sample.shape
    best, solution = (.73 if lip else .19), None
    guard = cv2.dilate(np.uint8(mask), np.ones((13,13),np.uint8))
    for key in keys:
        for span in (816,765,720,663,606,565,510,470,417,384,342,300,267,237,195,155,135,100):
            if span < limits.minimum(key)*width or (lip and span < 300):
                continue
            # Thin strokes should appear as shapes, never as a short readable word.
            for angle in (0,90,180,270):
                sprite = renderer.sprite(key,span,angle)
                sh, sw = sprite.shape[:2]
                hh, ww = round(sh/3), round(sw/3)
                if hh < ph or ww < pw:
                    continue
                dy, dx = np.ogrid[:hh-ph+1,:ww-pw+1]
                x0 = left-np.int32(np.rint(dx*sw/ww))
                y0 = upper-np.int32(np.rint(dy*sh/hh))
                cx, cy = x0+sw*.5, y0+sh*.5
                l, t = np.clip(x0,0,width), np.clip(y0,0,height)
                r, b = np.clip(x0+sw,0,width), np.clip(y0+sh,0,height)
                spill = cost[b,r]-cost[t,r]-cost[b,l]+cost[t,l]
                ok = (spill<=len(x)*.45)&(cx>=0)&(cy>=0)&(cx<=width)&(cy<=height)
                if not ok.any():
                    continue
                ink = _ink(renderer,key,span,angle)
                reduced = cv2.resize(ink,(ww,hh),interpolation=cv2.INTER_AREA)
                scores = cv2.matchTemplate(reduced,sample,cv2.TM_CCORR)
                scores -= spill*.68/9
                scores[~ok] = -99999
                for _ in range(3):
                    _, value, _, (a,b) = cv2.minMaxLoc(scores)
                    if value/max(.1,sample.sum())+.18 < best:
                        break
                    scores[max(b-1,0):b+2,max(a-1,0):a+2] = -99999
                    candidate = dict(asset_key=key, width=span/width,
                                     x=float(cx[0,a])/width, y=float(cy[b,0])/height, angle=angle)
                    if not _fits_editor(candidate, renderer, limits):
                        continue
                    (u,v,z,q), rgba = renderer.raster(candidate)
                    block = mask[v:q,u:z]
                    free = (top[v:q,u:z]<=index) & (rgba[:,:,3]>.14)
                    if np.count_nonzero(free & (guard[v:q,u:z]==0))>2:
                        continue
                    painted = np.linalg.norm(rgba[:,:,:3][block]-renderer.assets[key].color,axis=1)<.26
                    share = np.count_nonzero(painted)/len(x)
                    leak = np.count_nonzero(free & ~block)/len(x)
                    # Penalize recognisable upright glyphs on the eyes.
                    letters = (span < 340 and angle in (0,180))
                    score = share+.00018*span-leak*.72 - (.46 if letters else 0.)
                    if score > best and (not lip or share>.83):
                        best, solution = score, candidate
                    if best>1.04:
                        return solution
    if not lip and best<.62:
        solution = _oblique_fill(renderer,top,index,mask,keys,limits,guard) or solution
    return solution


def _pupil(top, image, index, mask, renderer, limits):
    """Leave a tapered pupil under the original eyelid, using real black corners."""
    from .expression_card import _pupil_corner
    y, x = np.where(mask)
    cy, cx = np.mean(y), np.mean(x)
    w, h = np.ptp(x)+1, np.ptp(y)+1
    if min(w,h) < 9:
        return []
    x0, y0 = max(0,x.min()-5), max(0,y.min()-round(h*.70))
    x1, y1 = min(renderer.width,x.max()+6), min(renderer.height,y.max()+6)
    area = np.s_[y0:y1,x0:x1]
    dark = image[area].max(2) < .43
    near = cv2.dilate(np.uint8(mask[area]),np.ones((9,9),np.uint8)) > 0
    xx, yy = np.meshgrid(np.arange(x0,x1),np.arange(y0,y1))
    middle = dark & near & (np.abs(xx-cx)<w*.32) & (yy<cy+h*.19)
    if middle.sum() >= 8:
        end = np.percentile(yy[middle],95)
        center = float(xx[middle & (yy>end-.28*h)].mean())
        bottom = np.clip(end+1,y.min()+h*.32,y.min()+h*.5)
    else:
        center, bottom = cx, y.min()+h*.27
    key = background(1)
    tight = cv2.dilate(np.uint8(mask),np.ones((5,5),np.uint8)) > 0
    forbidden = (top<=index) & ~tight
    forbidden[area] &= ~dark
    result = []
    for offset in (0.,.06,.115,.16,-.045):
        tip = np.array([center,bottom-offset*h])
        p = _pupil_corner(renderer.assets[key],key,limits.minimum(key),tip,
                          np.array([1.,0.]),np.array([renderer.width,renderer.height]))
        if not (0<=p['x']<=1 and 0<=p['y']<=1):
            continue
        (l,t,r,b), rgba = renderer.raster(p)
        footprint = rgba[:,:,3]>.5
        if np.count_nonzero(forbidden[t:b,l:r]&footprint) > max(5,w*h*.05):
            continue
        if np.count_nonzero((top[t:b,l:r]<=index)&footprint) <= len(x)*.21:
            result.append(p)
            break
    return result


def _colours(rgb, mouth):
    r,g,b = rgb
    if mouth:
        return (64,66,58)
    if g>r and g>b:
        return (54,62,56)
    if r>.18 and g<.12 and b<r:
        return (1000000002,66,64)
    if b>r:
        return (65,67)
    if g > b*1.2:
        return (53,60,51)
    return (64,66,55,1000000002)


def _compact(layers, renderer):
    # All generated layers enter the ordinary execution gate. A fully
    # hidden letter cannot be used to pad the count or force a budget pass.
    for i,p in enumerate(layers):
        p['uid'] = f'C{i:03d}'
    visible = renderer.visibility(layers)
    return [p for p,v in zip(layers,visible,strict=True) if v['visible_fraction']>1.e-8]


def fit_card(design, source_renderer, renderer, sizes):
    """Return only stock-checked card layers. Re-render before approval."""
    materials = renderer.assets
    limits = SizeLimits(materials, sizes)
    if any(background(i) not in materials for i in (1,3)):
        raise ValueError('需要已校准的黑底和笔记纸')
    top, image = _surface(source_renderer, design)
    parts = np.zeros(top.shape,np.uint8)
    # In dark scenes the full iris may use the wine sheet, leaving only
    # small specular flecks in pink. Identify the pair before remapping.
    deep_iris = np.zeros(top.shape, bool)
    base = []
    for i, p in enumerate(design):
        key = p['asset_key']
        if key in materials:
            # Older designs used one estimated minimum for all backgrounds.
            base.append(dict(p, width=max(p['width'], limits.minimum(key))))
            continue
        if source_renderer.assets[key].kind != 'background':
            # Decorative donor hair is optional. The pupil is rebuilt below.
            if p.get('component_role') != 'iris':
                raise ValueError('没有可实装的同类素材')
            base.append(None)
            continue
        visible = top==i
        if not visible.any():
            base.append(None)
            continue
        rgb = image[visible].mean(0)
        luminance = float(rgb @ [.25,.55,.20])
        substitute = 1 if luminance<.40 else 3
        role = p.get('component_role')
        if role=='iris' and key==background(5):
            deep_iris |= visible
        if ((role=='iris' and (.30<luminance<.90 or key==background(10)))
                or (role=='open_lip' and .30<luminance<.90)) and np.ptp(rgb)>.075:
            parts[visible] = 1 if role=='iris' else 2
            substitute = 1 if role == 'open_lip' else 3
        stock = background(substitute)
        base.append(dict(p,asset_key=stock,width=max(p['width'],limits.minimum(stock))))
    if deep_iris.sum()>1.15*np.count_nonzero(parts==1):
        parts[deep_iris] = 1
    inserts = {}
    for feature in (1,2):
        plane = parts==feature
        if not plane.any():
            continue
        n, label = cv2.connectedComponents(cv2.dilate(np.uint8(plane), np.ones((9,9),np.uint8)))
        poses = []
        for j in range(1,n):
            region = (label==j) & plane
            if region.sum() < 48:
                continue
            colour = np.median(image[region],axis=0)
            index = int(top[region].max())
            keys = ['intl:MasterStamp:%s:zh-Hans'%k for k in _colours(colour,feature==2)]
            stamp = _fit_stamp(renderer,top,index,region,[k for k in keys if k in materials],limits,lip=feature==2)
            pupil = _pupil(top,image,index,region,renderer,limits) if feature==1 else []
            poses.append((index,stamp,pupil))
        # Keep the pupils in the same colour family and preserve ink on
        # both sides. If the gap would swallow the pupil, shorten the tip.
        paired = all(stamp for _,stamp,_ in poses)
        for index,stamp,pupil in poses:
            group = inserts.setdefault(index,[])
            if paired:
                group.append(dict(stamp,component_role='ink_fill', accent=feature==2))
                group.extend(dict(piece,component_role='pupil') for piece in pupil)
    layers = []
    for i, p in enumerate(base):
        if p:
            layers.append(p)
        layers.extend(inserts.get(i,()))
    kept = _compact(layers, renderer)
    # Preserve the face and any gesture before optional decorative hair.
    if len(kept)>200:
        layers = [p for p in layers if p.get('component_role')!='pupil']
        kept = _compact(layers,renderer)
    if len(kept)>200:
        layers = [p for p in layers if not p.get('accent')]
        kept = _compact(layers,renderer)
    if len(kept)>200:
        removable = [p['uid'] for p in reversed(kept) if p.get('component_role')=='hair_tone']
        trim = set(removable[:len(kept)-200])
        kept = _compact([p for p in layers if p['uid'] not in trim],renderer)
    if not 1<=len(kept)<=200:
        raise ValueError('可实装版本超出图层预算，请换一个时刻')
    result = [dict(uid=f'N{i:03d}', z=i, asset_key=p['asset_key'], purpose=p.get('component_role','portrait'),
                   x=float(p['x']),y=float(p['y']),width=float(p['width']),angle=float(p['angle']))
              for i,p in enumerate(kept)]
    validate_stock(result,materials)
    return result
