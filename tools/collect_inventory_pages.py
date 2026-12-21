"""Collect inventory headings/list pages only. Does not select artwork or save cards."""
import argparse
import json
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from editor.images import save, stable_frame
from device import MaaInventoryDevice, load_settings, drawer_open

GROUPS={
 'background':{'title':(450,375),'tabs':[('general',250,50),('story',650,450)]},
 'sticker':{'title':(640,375),'tabs':[('character',120,50),('bond',290,209),('achievement',450,370),('event',610,530),('hidden',770,690)]},
 'stamp':{'title':(830,375),'tabs':[('basic',120,50),('rare',265,194),('text',412,340),('favorite1',555,486),('favorite2',700,631),('favorite3',850,777)]},
}


def thumb(frame):
    white=(frame[692:699,30:1250].min(axis=2)>220).any(axis=0)
    spans=[]
    start=None
    for i,value in enumerate(np.r_[white,False]):
        if value and start is None:start=i
        elif not value and start is not None:
            if i-start>=35:spans.append([int(start+30),int(i-1+30)])
            start=None
    return max(spans,key=lambda s:s[1]-s[0]) if spans else None


def overlap_shift(previous,current):
    # Use several overlap widths: an ADB swipe may travel farther than an IPC drag.
    a,b=[cv2.Canny(cv2.cvtColor(f[465:683,20:1260],cv2.COLOR_BGR2GRAY),60,160) for f in (previous,current)]
    old_bar,new_bar=thumb(previous),thumb(current)
    approximate=None
    if old_bar and new_bar:
        approximate=(new_bar[0]-old_bar[0])*1206/max(1,old_bar[1]-old_bar[0]+1)
    candidates=[]
    for left,width in ((30,180),(70,260),(100,400)):
        template=b[:,left:left+width]
        if not np.any(template):continue
        result=cv2.matchTemplate(a,template,cv2.TM_CCOEFF_NORMED)[0]
        shifts=np.arange(len(result))-left
        valid=(shifts>=-3)&(shifts<=1050)
        if approximate is not None and abs(approximate)>100:
            valid&=(shifts>=approximate*.6)&(shifts<=approximate*1.4)
        if not valid.any():continue
        restricted=np.where(valid,result,-2)
        index=int(np.argmax(restricted))
        candidates.append({'dx':int(shifts[index]),'score':float(result[index]),'overlap_width':width})
    return max(candidates,key=lambda c:c['score']) if candidates else None


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('--kind',choices=list(GROUPS)+['all'],default='all')
    p.add_argument('--max-pages',type=int,default=12)
    p.add_argument('--config',required=True,type=Path)
    args=p.parse_args(argv)
    settings=load_settings(args.config)
    if not 1<=args.max_pages<=30:p.error('max-pages must be 1..30')
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    folder=ROOT/'outputs'/'screenshots'/('inventory_'+settings['account_label']+'_'+stamp)
    folder.mkdir(parents=True,exist_ok=False)
    manifest={'schema':'ournotes.inventory-pages/1','device':settings['address'],'account_label':settings['account_label'],'transport':'MaaFramework ADB','size':[1280,720],
              'input_scope':'open drawer headings and horizontal gap only; no artwork selection',
              'status':'running','categories':[],'actions':[]}
    def checkpoint():
        (folder/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    with MaaInventoryDevice(settings) as ipc:
        if (ipc.width,ipc.height)!=(1280,720):raise RuntimeError('Unsupported resolution; no input sent')
        def checked_frame():
            f,stable=stable_frame(ipc)
            if not drawer_open(f):raise RuntimeError('Open inventory drawer is not recognized; stopping')
            if not stable:
                f,stable=stable_frame(ipc)  # Wait only; never repeat an uncertain input.
            if not stable or not drawer_open(f):raise RuntimeError('Inventory still moving after bounded settling; stopping')
            return f
        def act(kind,points):
            checked_frame()
            manifest['actions'].append({'kind':kind,'coordinates':points})
            ipc.perform(kind,points,duration=1.2)
            return checked_frame()
        try:
            initial=checked_frame();save(folder/'initial.png',initial)
            kinds=list(GROUPS) if args.kind=='all' else [args.kind]
            for kind in kinds:
                group=GROUPS[kind]
                act('tap',list(group['title']))
                for name,x,left in group['tabs']:
                    frame=act('tap',[x,427])
                    hsv=cv2.cvtColor(frame[420:434,left+8:left+40],cv2.COLOR_BGR2HSV)
                    if np.mean((hsv[:,:,0]>70)&(hsv[:,:,0]<105)&(hsv[:,:,1]>60)&(hsv[:,:,2]>130))<.25:
                        raise RuntimeError(f'Subcategory highlight not confirmed: {kind}/{name}')
                    category={'kind':kind,'name':name,'pages':[],'status':'scanning'}
                    manifest['categories'].append(category)
                    # Return to the left edge if the game remembers this category's scroll.
                    for _ in range(6):
                        position=thumb(frame)
                        if position is None or position[0]<=40:break
                        frame=act('drag',[300,580,1100,580])
                    position=thumb(frame)
                    if position and position[0]>40:raise RuntimeError('Could not confirm left edge')
                    previous=None
                    quiet=0
                    for page in range(args.max_pages):
                        file=f'{kind}_{name}_{page:02}.png';save(folder/file,frame)
                        position=thumb(frame)
                        delta=overlap_shift(previous,frame) if previous is not None else None
                        category['pages'].append({'file':file,'scrollbar':position,'overlap':delta})
                        checkpoint()
                        if previous is not None:
                            change=float(np.mean(np.abs(frame[465:683].astype(np.float32)-previous[465:683].astype(np.float32))))
                            quiet=quiet+1 if change<.2 else 0
                        if position and position[1]>=1238:
                            category['status']='right_edge';break
                        if quiet>=2:
                            category['status']='stationary_twice';break
                        previous=frame
                        frame=act('drag',[1000,580,700,580])
                    else:category['status']='page_limit_incomplete'
                    checkpoint()
                    print(f'{kind}/{name}: {len(category["pages"])} pages, {category["status"]}',flush=True)
            manifest['status']='captured' if all(c['status']!='page_limit_incomplete' for c in manifest['categories']) else 'partial'
            # Restore the starting top-level section without editing the card.
            act('tap',[830,375]);act('tap',[120,427])
            save(folder/'final.png',checked_frame())
        except Exception as exc:
            manifest['status']='stopped';manifest['error']=str(exc)
            save(folder/'stopped.png',ipc.screenshot())
            raise
        finally:checkpoint()
    print(json.dumps({'folder':str(folder),'status':manifest['status']},ensure_ascii=False))
    return folder


if __name__=='__main__':main()
