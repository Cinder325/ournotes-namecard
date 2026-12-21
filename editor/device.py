"""Bounded MaaFramework editor transport. Does not launch games or save cards."""
from pathlib import Path
import time
import cv2
import numpy as np
from device import ROOT,MaaInventoryDevice,drawer_open


class EditorDevice(MaaInventoryDevice):
    def __init__(self,settings,anchors):
        super().__init__(settings);self.anchors=settings.get('editor_transport',{}).get('anchors',anchors)

    def __enter__(self):
        from maa.controller import AdbController
        from maa.define import MaaAdbInputMethodEnum as Input,MaaAdbScreencapMethodEnum as Screen
        from maa.toolkit import Toolkit
        if not Toolkit.init_option(ROOT/'outputs/logs/maa-editor'):raise RuntimeError('Cannot initialize MaaFramework')
        options=self.settings.get('editor_transport',{})
        screen=Screen.EmulatorExtras if options.get('screencap')=='mumu' else Screen.Encode|Screen.RawWithGzip
        method={'maatouch':Input.Maatouch,'minitouch':Input.MinitouchAndAdbKey,'mumu':Input.EmulatorExtras}.get(options.get('input','maatouch'))
        if method is None:raise ValueError('Unknown editor input method')
        config={'extras':{'mumu':{'enable':True,'path':options['mumu_path'],'index':options['mumu_index']}}} if options.get('screencap')=='mumu' or options.get('input')=='mumu' else {}
        self.controller=AdbController(adb_path=self.settings['adb_path'],address=self.settings['address'],
            screencap_methods=screen,input_methods=method,config=config)
        if not self.controller.set_screenshot_target_long_side(1280):raise RuntimeError('Cannot normalize editor screenshot')
        if not self.controller.post_connection().wait().succeeded:raise RuntimeError('Cannot connect the configured MaaTouch editor device')
        self.screenshot();return self

    def recognized(self,frame):
        if frame.shape[:2]!=(720,1280):return False
        matched=0
        for item in self.anchors:
            x,y,w,h=item['roi'];scores=[]
            for file in [item['file'],*item.get('alternatives',[])]:
                template=cv2.imdecode(np.frombuffer((ROOT/file).read_bytes(),np.uint8),1)
                if template is not None:scores.append(float(cv2.matchTemplate(frame[y:y+h,x:x+w],template,cv2.TM_CCOEFF_NORMED)[0,0]))
            accepted=bool(scores and max(scores)>=item.get('threshold',.9))
            if not accepted and item.get('required',True):return False
            matched+=accepted
        return matched>=2

    def perform(self,kind,points,duration=.6):
        frame=self.screenshot()
        if not self.recognized(frame):frame=self.settled()
        if not self.recognized(frame):raise RuntimeError('Editor toolbar not recognized; no input sent')
        if kind not in ('tap','drag') or len(points)!=(2 if kind=='tap' else 4):raise ValueError('Unsupported editor input')
        if any(not 0<=n<(1280 if i%2==0 else 720) for i,n in enumerate(points)):raise ValueError('Input out of screen')
        if kind=='tap':
            x,y=points
            if (y<90 and not (1120<=x<=1240 and 15<=y<=65)) or (1080<x and 550<y<640 and not drawer_open(frame)):
                raise ValueError('Back/reset/save buttons are excluded from placement transport')
            job=self.controller.post_click(*map(round,points))
        else:
            if not .1<=duration<=2:raise ValueError('Invalid drag duration')
            x0,y0,x1,y1=points
            options=self.settings.get('editor_transport',{})
            if options.get('mode')=='fast' and options.get('native_gestures',False):
                if not 90<=y0<640:raise ValueError('Gesture cannot start on toolbar or bottom tabs')
                self.path([(x0,y0),(x1,y1)],duration)
                return
            self.path([(x0+(x1-x0)*t,y0+(y1-y0)*t) for t in np.linspace(0,1,17)],duration)
            return
        if not job.wait().succeeded:raise RuntimeError('Editor input failed; operation not automatically repeated')

    def path(self,points,duration=.8):
        if not self.recognized(self.screenshot()):self.settled()
        if len(points)<2 or not .1<=duration<=2:raise ValueError('Invalid gesture')
        if any(not (0<=x<1280 and 0<=y<720) for x,y in points):raise ValueError('Gesture leaves screen')
        if not 90<=points[0][1]<640:raise ValueError('Gesture cannot start on toolbar or bottom tabs')
        fast=self.settings.get('editor_transport',{}).get('mode')=='fast'
        if fast:
            duration=min(duration,.18)
            if self.settings.get('editor_transport',{}).get('lean_paths',False):
                # Preserve corners/priming, remove collinear intermediate RPCs.
                points=cv2.approxPolyDP(np.array(points,np.float32).reshape(-1,1,2),3.,False)[:,0,:].tolist()
                duration=min(duration,.12)
            else:points=[points[i] for i in np.unique(np.linspace(0,len(points)-1,min(7,len(points))).round().astype(int))]
        if fast and self.settings.get('editor_transport',{}).get('native_gestures',False):
            # R11 official JSwipe accepts multiple end points in one action.
            # Execute one bounded polyline, then let the executor read geometry.
            from maa.resource import Resource
            from maa.tasker import Tasker
            from maa.pipeline import JSwipe
            import dataclasses
            if not hasattr(self,'gesture_tasker'):
                self.gesture_resource=Resource()
                if not self.gesture_resource.post_bundle(ROOT/self.settings.get('ocr_bundle','resource')).wait().succeeded:
                    raise RuntimeError('Cannot bind native gesture resource')
                self.gesture_tasker=Tasker()
                if not self.gesture_tasker.bind(self.gesture_resource,self.controller):raise RuntimeError('Cannot bind native gesture tasker')
            # Zero-sized pipeline rectangles mean 'to screen edge', which
            # randomizes the hit point. A one-pixel rect is deterministic.
            rect=lambda p:(round(p[0]),round(p[1]),1,1)
            milliseconds=max(16,round(duration*1000/(len(points)-1)))
            action=JSwipe(begin=rect(points[0]),end=[rect(p) for p in points[1:]],
                          duration=[milliseconds]*(len(points)-1),end_hold=[0]*(len(points)-2)+[65])
            node={'recognition':{'type':'DirectHit'},'action':{'type':'Swipe','param':dataclasses.asdict(action)},
                  'pre_delay':0,'post_delay':0}
            if not self.gesture_tasker.post_task('NamecardBoundedGesture',{'NamecardBoundedGesture':node}).wait().succeeded:
                raise RuntimeError('Native polyline failed; input not repeated')
            return
        def wait(job):
            if not job.wait().succeeded:raise RuntimeError('MaaTouch gesture failed')
        try:
            wait(self.controller.post_touch_down(*map(round,points[0])));time.sleep(.016 if fast else .12)
            for point in points[1:]:
                wait(self.controller.post_touch_move(*map(round,point)));time.sleep(duration/(len(points)-1))
        finally:wait(self.controller.post_touch_up())

    def settled(self,timeout=8):
        fast=self.settings.get('editor_transport',{}).get('mode')=='fast'
        if fast:
            # Input geometry is read back by the executor. The game's decorative
            # touch sparkle can last seconds and is not an artwork animation.
            time.sleep(.06);deadline=time.monotonic()+timeout
            while time.monotonic()<deadline:
                frame=self.screenshot()
                if self.recognized(frame):return frame
                time.sleep(.02)
            raise RuntimeError('Editor not recognized after fast input')
        interval=.016 if fast else .2
        previous=None;stable=0;deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            frame=self.screenshot()
            if not self.recognized(frame):
                # The game's click sparkle briefly covers toolbar text. Wait
                # without sending input; a persistent mismatch still stops.
                previous=None;stable=0;time.sleep(interval);continue
            # Blink handles and scene background outside canvas/list are excluded.
            sample=cv2.resize(frame[110:700,235:1045],(405,295)).astype(np.float32)
            stable=stable+1 if previous is not None and np.mean(np.abs(sample-previous))<.55 else 0
            if stable>=2:return frame
            previous=sample;time.sleep(interval)
        raise RuntimeError('Editor did not settle; input not repeated')
