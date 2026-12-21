"""Local OCR for the editor's explicit n/200 layer counter."""
import re
from pathlib import Path
import cv2
from offline_ocr import CountOcr


def parse_layer_count(text):
    match=re.fullmatch(r'\s*(\d{1,3})\s*[/／]\s*(\d{1,3})\s*',text)
    if not match:return None
    used,maximum=map(int,match.groups())
    return (used,maximum) if 0<=used<=maximum<=1000 and maximum>0 else None


def parse_set_number(text):
    match=re.fullmatch(r'\s*Set\s*(\d{1,2})\s*',text,re.IGNORECASE)
    return int(match[1]) if match and 1<=int(match[1])<=10 else None


class EditorOcr(CountOcr):
    def set_number(self,frame,roi):
        from maa.pipeline import JOCR,JRecognitionType
        x,y,w,h=roi
        image=cv2.resize(frame[y:y+h,x:x+w],None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC)
        result=self.tasker.post_recognition(JRecognitionType.OCR,JOCR(threshold=0.,only_rec=True),image).wait().get()
        reco=result.nodes[0].recognition if result and result.nodes else None
        item=reco.all_results[0] if reco and reco.all_results else None
        return parse_set_number(item.text) if item and item.score>=.85 else None

    def layer_count(self,frame,roi):
        from maa.pipeline import JOCR,JRecognitionType
        # Historical 2-digit crop cuts the leading '1' at 100/200, producing a
        # confident '00/200'. Preserve old frozen jobs but read the verified full
        # three-digit field; never infer the desired count from the plan.
        if list(roi)==[1165,94,77,25]:roi=[1152,94,90,25]
        x,y,w,h=roi;image=cv2.resize(frame[y:y+h,x:x+w],None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC)
        result=self.tasker.post_recognition(JRecognitionType.OCR,JOCR(threshold=0.,only_rec=True),image).wait().get()
        reco=result.nodes[0].recognition if result and result.nodes else None
        item=reco.all_results[0] if reco and reco.all_results else None
        parsed=parse_layer_count(item.text) if item else None
        if parsed is None or float(item.score)<.90:raise RuntimeError(f'Cannot read layer count confidently: {item.text if item else None}')
        return {'used':parsed[0],'maximum':parsed[1],'text':item.text,'confidence':float(item.score),'roi':list(roi)}
