"""Replay captured pages into per-account inventory observations. No device access."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from ui_inventory_matcher import UiMatcher
from device import load_settings
from offline_ocr import CountOcr
from tools.collect_inventory_pages import overlap_shift


def listing_availability(kind,count):
    value=count['value'] if count else None
    return {'ownership':'owned','available_count':value,
            'selectable_now':value>0 if value is not None else (None if kind=='sticker' else True),
            'fully_allocated':value==0 if value is not None else None,
            'quantity_label':f'×{value}' if value is not None else None,
            'total_owned_count':None,'allocated_count':None}


def foreground(frame,cx,cy):
    x0,x1=max(0,round(cx-52)),min(frame.shape[1],round(cx+52))
    y0,y1=max(0,round(cy-51)),min(frame.shape[0],round(cy+51))
    edge=cv2.Canny(frame[y0:y1,x0:x1],60,150)
    # Remove the static long canvas borders, not the thumbnail graphics.
    horizontal=cv2.morphologyEx(edge,cv2.MORPH_OPEN,np.ones((1,75),np.uint8))
    vertical=cv2.morphologyEx(edge,cv2.MORPH_OPEN,np.ones((75,1),np.uint8))
    edge[cv2.dilate(horizontal|vertical,np.ones((3,3),np.uint8))>0]=0
    yy,xx=np.indices(edge.shape);xx+=x0;yy+=y0
    edge[(xx>=1080)&(yy>=558)&(yy<=620)]=0
    return int(np.count_nonzero(edge))


def estimate_grid(folder,manifest):
    """Calibrate from static rectangular backgrounds, independent of account IDs."""
    points=[]
    matcher=None
    for group in manifest['categories']:
        if group['kind']!='background' or not group['pages']:continue
        if matcher is None:matcher=UiMatcher('background')
        frame=cv2.imdecode(np.frombuffer((folder/group['pages'][0]['file']).read_bytes(),np.uint8),1)
        for cy in (516,636):
            for column in range(10):
                cx=100+120*column
                if foreground(frame,cx,cy)<25:continue
                result=matcher.identify(frame,cx,cy)
                if result['asset_key']:
                    x,y,w,h=result['candidates'][0]['box']
                    points.append((column,x+w/2))
    if len({p[0] for p in points})>=3:
        pitch,origin=np.polyfit([p[0] for p in points],[p[1] for p in points],1)
        residual=float(np.median(np.abs(np.asarray([p[1] for p in points])-(pitch*np.asarray([p[0] for p in points])+origin))))
        if 118.5<=pitch<=120.5 and residual<1.5:
            return {'pitch':float(pitch),'origin':float(origin),'method':'matched_background_rectangles','samples':len(points),'median_residual':residual}
    return {'pitch':119.4,'origin':100.,'method':'verified_1280x720_layout_fallback','samples':len(points)}


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path);p.add_argument('--config',required=True,type=Path)
    p.add_argument('--without-counts',action='store_true')
    args=p.parse_args(argv);settings=load_settings(args.config,require_device=False)
    manifest=json.loads((args.folder/'manifest.json').read_text(encoding='utf-8'))
    label=manifest.get('account_label',settings['account_label'])
    if label!=settings['account_label']:raise ValueError('Scan account label and requested output profile differ')
    from maa.toolkit import Toolkit
    Toolkit.init_option(ROOT/'outputs/logs/maa-offline-inventory')
    bundle=Path(settings.get('ocr_bundle','resource'))
    if not bundle.is_absolute():bundle=ROOT/bundle
    ocr=None if args.without_counts else CountOcr(bundle)
    catalog=json.loads((ROOT/'data/catalog.json').read_text(encoding='utf-8'))
    known={a['asset_key']:a for a in catalog['assets']}
    grid=estimate_grid(args.folder,manifest)
    observations=[];review=[];coverage=[]
    matchers={}
    for group in manifest['categories']:
        kind,name=group['kind'],group['name']
        if kind not in matchers:matchers[kind]=UiMatcher(kind)
        matcher=matchers[kind]
        enum={'basic':1,'text':2,'rare':3}.get(name) if kind=='stamp' else None
        seen_frames=set();offset=0;hits=0;previous_frame=None
        for page_number,page in enumerate(group['pages'],1):
            print(f'{kind}/{name}: analyzing page {page_number}/{len(group["pages"])}',flush=True)
            file=args.folder/page['file'];raw=file.read_bytes();digest=hashlib.sha256(raw).hexdigest()
            frame=cv2.imdecode(np.frombuffer(raw,np.uint8),1)
            delta=overlap_shift(previous_frame,frame) if previous_frame is not None else None
            previous_frame=frame
            if delta and abs(delta['dx'])>3:
                if delta['score']<.60:
                    review.append({'screenshot':str(file),'reason':'uncertain_page_alignment','overlap':delta});continue
                offset+=delta['dx']
            if digest in seen_frames:continue
            seen_frames.add(digest)
            origin=(grid['origin']-offset)%grid['pitch']
            centers=[round(origin+grid['pitch']*i,2) for i in range(11) if 54<=origin+grid['pitch']*i<=1226]
            for cy in (516,636):
                for cx in centers:
                    amount=foreground(frame,cx,cy)
                    if amount<25:continue
                    # Short text-only empty-list messages sit at the very bottom,
                    # unlike artwork. They are handled as empty UI, not assets.
                    if name.startswith('favorite') and amount<100:continue
                    count=ocr.read_count(frame,cx,cy) if kind=='sticker' and ocr else None
                    result=matcher.identify(frame,cx,cy,enum,dimmed=bool(count and count['value']==0))
                    entry={'kind':kind,'subcategory':name,'screenshot':str(file),'center':[cx,cy],
                           'count':count,'foreground_edges':amount,'ownership':'owned',
                           'ownership_basis':'visible_inventory_listing; UI evidence',**result}
                    entry.update(listing_availability(kind,count))
                    if result['asset_key']:
                        key=result['asset_key'];a=known[key]
                        entry.update(initial_ownership_flag=a['initial_ownership_flag'])
                        observations.append(entry);hits+=1
                    else:review.append(entry)
        coverage.append({'kind':kind,'subcategory':name,'capture_status':group['status'],
                         'accepted_observations':hits,'pages':len(group['pages'])})
        print(f'{kind}/{name}: {hits} accepted observations',flush=True)
    merged={}
    for entry in observations:
        key=entry['asset_key']
        item=merged.setdefault(key,{'asset_key':key,'name':entry['name'],'kind':entry['kind'],
                                   'ownership':entry['ownership'],'selectable_now':entry['selectable_now'],
                                   'available_count':entry['count']['value'] if entry['count'] else None,
                                   'total_owned_count':None,'allocated_count':None,
                                   'fully_allocated':entry['fully_allocated'],
                                   'quantity_label':entry['quantity_label'],
                                   'evidence':[]})
        item['evidence'].append(entry)
        # A contradictory count is a review item, never guessed by taking max.
        value=entry['count']['value'] if entry['count'] else None
        if value is not None and item['available_count'] is not None and value!=item['available_count']:
            item.update(available_count=None,selectable_now=None,ownership='unknown')
            item['count_conflict']=True
        if not item.get('count_conflict') and value is not None:
            item.update(available_count=value,selectable_now=value>0,fully_allocated=value==0,quantity_label=f'×{value}')
    unavailable=[item for matcher in matchers.values() for item in matcher.unavailable]
    output={'schema':'ournotes.inventory-observations/1','account_label':label,'source_pages':str(args.folder.resolve()),
            'catalog_commit':catalog['source_commit'],'capture_status':manifest['status'],
            'filter_scope':'current editor filters; not modified or independently verified',
            'grid_calibration':grid,
            'identification_status':'partial' if review or unavailable else 'matched_observed_cells',
            'unavailable_artwork':unavailable,
            'coverage':coverage,'assets':list(merged.values()),'review':review,
            'unobserved_assets':[{ 'asset_key':key,'ownership':'unknown'} for key in known if key not in merged],
            'summary':{'distinct_observed_assets':len(merged),'by_kind':dict(Counter(i['kind'] for i in merged.values())),
                       'review_regions':len(review),'unavailable_artwork':len(unavailable),'not_owned_inference':False}}
    out=ROOT/'data/inventories';out.mkdir(exist_ok=True)
    snapshot=args.folder/'inventory.json';snapshot.write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/(label+'.json')).write_text(snapshot.read_text(encoding='utf-8'),encoding='utf-8')
    print(json.dumps({'output':str(snapshot),**output['summary']},ensure_ascii=False))
    return snapshot


if __name__=='__main__':main()
