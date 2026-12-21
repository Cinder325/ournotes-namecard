"""MaaFramework-only inventory transport, configured independently of autoplay."""
import json
import re
from pathlib import Path

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parent


def load_settings(path,require_device=True):
    settings=json.loads(Path(path).read_text(encoding='utf-8'))
    for field in (('adb_path','address','account_label') if require_device else ('account_label',)):
        if not settings.get(field):raise ValueError(f'Missing configuration: {field}')
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,48}',settings['account_label']):
        raise ValueError('account_label must contain 1..48 letters, digits, underscores or hyphens')
    if require_device and not Path(settings['adb_path']).is_file():raise ValueError('Configured ADB executable does not exist')
    return settings


def drawer_open(frame):
    if frame.shape[:2]!=(720,1280):return False
    white=(frame[352:393,1231:1262].min(axis=2)>230).astype(np.uint8)
    n,labels,stats,_=cv2.connectedComponentsWithStats(white,8)
    if n<=1:return False
    x,y,w,h,area=max(stats[1:],key=lambda row:row[4])
    if not (13<=w<=28 and 13<=h<=28 and area>=60):return False
    crop=white[y:y+h,x:x+w]
    yy,xx=np.indices(crop.shape)
    diagonal=np.abs(yy/(h-1)-xx/(w-1))<.12
    other=np.abs(yy/(h-1)+xx/(w-1)-1)<.12
    return min(float(crop[diagonal].mean()),float(crop[other].mean()))>.65


def validate_inventory_input(kind,points):
    if kind=='tap' and len(points)==2:
        x,y=points
        if (358<=x<=921 and 351<=y<=395) or (49<=x<=922 and 409<=y<=445):return
    if kind=='drag' and len(points)==4:
        x0,y0,x1,y1=points
        if 50<=x0<=1220 and 50<=x1<=1220 and 577<=y0<=590 and 577<=y1<=590:return
    raise ValueError('Inventory mode only permits category headings and horizontal list-gap drags')


class MaaInventoryDevice:
    def __init__(self,settings):
        self.settings=settings
        self.width,self.height=1280,720
        self.controller=None

    def __enter__(self):
        from maa.controller import AdbController
        from maa.define import MaaAdbInputMethodEnum as Input, MaaAdbScreencapMethodEnum as Screen
        from maa.toolkit import Toolkit
        if not Toolkit.init_option(ROOT/'outputs/logs/maa-inventory'):
            raise RuntimeError('MaaFramework initialization failed')
        self.controller=AdbController(adb_path=self.settings['adb_path'],address=self.settings['address'],
                                      screencap_methods=Screen.Encode|Screen.RawWithGzip,input_methods=Input.AdbShell)
        if not self.controller.set_screenshot_target_long_side(1280):raise RuntimeError('Cannot normalize screenshot coordinates')
        if not self.controller.post_connection().wait().succeeded:raise RuntimeError('Cannot connect to the explicitly configured device')
        self.screenshot()
        return self

    def screenshot(self):
        if not self.controller.post_screencap().wait().succeeded:raise RuntimeError('MaaFramework screenshot failed')
        frame=self.controller.cached_image
        if frame is None or frame.shape[:2]!=(720,1280):raise RuntimeError('Inventory requires landscape 16:9 at normalized 1280x720')
        return frame.copy()

    def perform(self,kind,points,duration=.8):
        validate_inventory_input(kind,points)
        if not drawer_open(self.screenshot()):raise RuntimeError('Inventory drawer not recognized; no input sent')
        if kind=='tap':job=self.controller.post_click(*points)
        else:job=self.controller.post_swipe(*points,round(duration*1000))
        if not job.wait().succeeded:raise RuntimeError('MaaFramework inventory input failed')

    def __exit__(self,*exc):
        self.controller=None
