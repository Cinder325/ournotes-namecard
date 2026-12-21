"""Create local UI templates without distributing game screenshots.

Reads the explicitly configured device only. All game navigation and selection
for calibration are performed by the user; this tool never sends an input.
Existing different templates/profiles are preserved.
"""
import argparse,json,sys
from pathlib import Path
import cv2,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from device import MaaInventoryDevice,load_settings
from editor.session import empty_slot_plus
from editor.ocr import EditorOcr


def write_new(path,data):
    if path.exists():
        if path.read_bytes()!=data:raise ValueError('已有不同的本地文件，未覆盖：'+str(path))
        return
    path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)


def image(path,frame,box):
    x,y,w,h=map(int,box)
    if not (0<=x<x+w<=1280 and 0<=y<y+h<=720):raise ValueError('模板区域超出标准画面')
    ok,encoded=cv2.imencode('.png',frame[y:y+h,x:x+w])
    if not ok:raise ValueError('无法生成本地模板')
    write_new(path,encoded.tobytes())


def main():
    ap=argparse.ArgumentParser(description='只读采集自己的界面模板，不点击、不改名片')
    ap.add_argument('--init',action='store_true')
    ap.add_argument('--config',type=Path)
    ap.add_argument('--stage',choices=('home','editor','handles','layer-panel'))
    ap.add_argument('--centres',nargs=8,type=int,metavar='N',help='duplicate/delete/scale/rotate 四个图标中心，标准1280x720坐标')
    args=ap.parse_args()
    for src,dst in (('editor-reference.example.json','editor-execution-profile.json'),
                    ('card-page.example.json','card-session-profile.json'),
                    ('material-capabilities.example.json','material-capabilities.json')):
        if args.init:write_new(ROOT/'data'/dst,(ROOT/'profiles'/src).read_bytes())
    if not args.stage:
        if not args.init:ap.error('请选择 --init 或 --stage')
        print('本地参考参数已初始化；尚未操作或验证游戏。');return
    if args.config is None:ap.error('读取模拟器需要明确的 --config')
    profile=json.loads((ROOT/'data/editor-execution-profile.json').read_text('utf-8'))
    page=json.loads((ROOT/'data/card-session-profile.json').read_text('utf-8'))
    settings=load_settings(args.config)
    with MaaInventoryDevice(settings) as device:frame=device.screenshot()
    if args.stage=='home':
        number=EditorOcr(ROOT/settings.get('ocr_bundle','resource')).set_number(frame,page.get('set_number_roi',[410,98,75,30]))
        if number!=page.get('expected_set',1):raise ValueError('当前 Set 编号与配置不符或无法可靠读取，未采集模板')
        matches=[p for s in page['slots'] if (p:=empty_slot_plus(frame,s))]
        if len(matches)!=1:raise ValueError('请停在 Set1 名片主页，并保留唯一的蓝色加号空位')
        for anchor in page['home_anchors']:image(ROOT/anchor['file'],frame,anchor['roi'])
        cx,cy=matches[0]['point'];image(ROOT/page['plus_template'],frame,[cx-13,cy-13,27,27])
    elif args.stage=='editor':
        x,y,w,h=profile['canvas']
        if np.mean(frame[y+10:y+h-10,x+10:x+w-10].min(2)>247)<.999:
            raise ValueError('请自行新建空白名片，不要在已有作品中采集')
        for anchor in profile['anchors']:image(ROOT/anchor['file'],frame,anchor['roi'])
        if profile.get('zoom_out_anchor'):image(ROOT/profile['zoom_out_anchor']['file'],frame,profile['zoom_out_anchor']['roi'])
    elif args.stage=='handles':
        if args.centres is None:ap.error('--stage handles 需要 --centres 的八个坐标数')
        points=np.array(args.centres,float).reshape(4,2);tl,tr,bl,br=points
        u,v=tr-tl,bl-tl
        if min(np.linalg.norm(u),np.linalg.norm(v))<40 or np.linalg.norm(tl+br-tr-bl)>5 or abs(u@v)/np.linalg.norm(u)/np.linalg.norm(v)>.05:
            raise ValueError('四个中心不组成可靠的素材选框')
        for name,point in zip(('duplicate','delete','scale','rotate'),points):
            image(ROOT/profile['handles'][name]['file'],frame,[point[0]-20,point[1]-20,40,40])
        image(ROOT/page['save_anchor']['file'],frame,page['save_anchor']['roi'])
    else:
        image(ROOT/profile['panel_anchor']['file'],frame,profile['panel_anchor']['roi'])
        anchor=profile['anchors'][1];file='data/editor-anchors/layers_active.png'
        image(ROOT/file,frame,anchor['roi'])
        if file not in anchor.setdefault('alternatives',[]):anchor['alternatives'].append(file)
        (ROOT/'data/editor-execution-profile.json').write_text(json.dumps(profile,ensure_ascii=False,indent=2),'utf-8')
    print('模板已保存在本地 data/；未发送任何游戏输入。请先验证一张小规模新名片，再执行长批次。')


if __name__=='__main__':main()
