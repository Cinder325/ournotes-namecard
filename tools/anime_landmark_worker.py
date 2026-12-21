"""R35: isolated CPU inference with pinned hysts YOLOv3 + HRNetV2.

All checkpoints are explicit local safetensors. No download API is called.
This worker requires an existing compatible PyTorch runtime, separate from
the Maa SDK interpreter; it never installs packages or connects to a device.
"""
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'third_party/hysts_anime_face_detector'))

def main():
    import cv2,numpy as np,torch
    from anime_face_detector import LandmarkDetector
    ap=argparse.ArgumentParser();ap.add_argument('--images',nargs='+',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();torch.set_num_threads(4)
    detector=LandmarkDetector(ROOT/'models/anime-face-28/hrnetv2.safetensors',face_detector_name='yolov3',
        face_detector_checkpoint_path=ROOT/'models/anime-face-28/yolov3.safetensors',device='cpu',flip_test=True)
    rows=[]
    for image in args.images:
        start=time.monotonic();im=cv2.imdecode(np.frombuffer(image.read_bytes(),np.uint8),1)
        if im is None:raise ValueError('Invalid local input image')
        results=detector(im);faces=[]
        for result in results:
            if result['bbox'][4]<.70:continue
            faces.append({'bbox':result['bbox'].tolist(),'keypoints':result['keypoints'].tolist()})
        rows.append({'image':str(image),'shape':[im.shape[1],im.shape[0]],'seconds':time.monotonic()-start,'faces':faces})
        print(json.dumps({'image':image.name,'faces':len(faces),'seconds':time.monotonic()-start}),flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(rows,indent=2),encoding='utf8')

if __name__=='__main__':main()
