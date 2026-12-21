"""Local MaaFramework OCR. All controller input callbacks are disabled."""
import re
from pathlib import Path
import cv2
import numpy as np


def parse_count(text):
    match=re.fullmatch(r'(?:[xX×]\s*)?([0-9]{1,4})',text.strip())
    return int(match.group(1)) if match else None


class CountOcr:
    def __init__(self,bundle):
        from maa.controller import CustomController
        from maa.resource import Resource
        from maa.tasker import Tasker
        bundle=Path(bundle)
        if not all((bundle/'model/ocr'/n).is_file() for n in ('det.onnx','rec.onnx','keys.txt')):
            raise RuntimeError('OCR model missing; run tools/fetch_ocr_models.py')
        # CustomController's public callbacks are the only possible input path.
        # Every callback except connect/UUID/screenshot returns False.
        blocked=lambda self,*args:False
        callbacks={name:blocked for name in ('start_app','stop_app','click','swipe','touch_down','touch_move','touch_up','click_key','input_text','key_down','key_up')}
        callbacks.update(connect=lambda self:True,request_uuid=lambda self:'namecard-offline-ocr',screencap=lambda self:np.zeros((720,1280,3),np.uint8))
        controller_type=type('OfflineOnlyController',(CustomController,),callbacks)
        self.controller=controller_type()
        if not self.controller.post_connection().wait().succeeded:raise RuntimeError('Cannot initialize offline controller')
        self.resource=Resource()
        if not self.resource.post_bundle(bundle).wait().succeeded:raise RuntimeError('Cannot load OCR models')
        self.tasker=Tasker()
        if not self.tasker.bind(self.resource,self.controller) or not self.tasker.inited:raise RuntimeError('Cannot initialize OCR tasker')

    def read_count(self,frame,cx,cy):
        from maa.pipeline import JOCR,JRecognitionType
        x,y=round(cx+23),round(cy+30)
        def read(rx,rw):
            crop=frame[max(0,y):min(frame.shape[0],y+31),max(0,rx):min(frame.shape[1],rx+rw)]
            crop=cv2.resize(crop,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)
            result=self.tasker.post_recognition(JRecognitionType.OCR,JOCR(threshold=0.,only_rec=True),crop).wait().get()
            reco=result.nodes[0].recognition if result and result.nodes else None
            item=reco.all_results[0] if reco and reco.all_results else None
            return (item.text.strip(),float(item.score)) if item else ('',0.)
        text,score=read(x,41)
        value=parse_count(text)
        answer={'raw':text,'score':score,'value':value,'roi':[x,y,41,31]}
        if value is None:
            digits,digit_score=read(round(cx+39),26)
            parsed=parse_count(digits)
            suffix=re.search(r'([0-9]+)$',text)
            if parsed is not None and digit_score>=.9 and suffix and int(suffix.group(1))==parsed:
                answer['value']=parsed
            answer['numeric_retry']={'raw':digits,'score':digit_score}
        return answer
