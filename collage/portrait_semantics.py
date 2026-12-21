"""R35: local, hash-bound anime face and landmark inference adapter.

Only user-selected source pixels enter a local subprocess. No API key,
network inference, training, account access or automatic package installation.
Missing/uncertain predictions abstain rather than invent a face.
"""
import hashlib,json,subprocess,sys
from functools import lru_cache
from pathlib import Path
import cv2,numpy as np

ROOT=Path(__file__).resolve().parents[1]

def abstained(mask,reason):
    return {'face':np.zeros(mask.shape,bool),'features':[],'face_box':None,'status':'abstained',
        'reason':reason,'provider':'R35 local anime landmarks','is_general_face_detector':False}


def structure_from_faces(source,mask,faces):
    h,w=mask.shape;qualified=[]
    for face in faces:
        box=np.asarray(face.get('bbox',[]),np.float32);points=np.asarray(face.get('keypoints',[]),np.float32)
        if box.shape!=(5,) or points.shape!=(28,3) or not np.isfinite(box).all() or not np.isfinite(points).all():continue
        if box[4]<.75 or min(box[2]-box[0],box[3]-box[1])<12:continue
        x0,y0=max(0,int(box[0])),max(0,int(box[1]));x1,y1=min(w,int(box[2])+1),min(h,int(box[3])+1)
        if x1<=x0 or y1<=y0 or mask[y0:y1,x0:x1].mean()<.45:continue
        qualified.append((float((x1-x0)*(y1-y0)*box[4]),box,points))
    if not qualified:return abstained(mask,'no qualified source face detection')
    _,box,points=max(qualified,key=lambda q:q[0]);face_mask=np.zeros(mask.shape,np.uint8)
    head=np.rint(points[:11,:2]).astype(np.int32);cv2.fillConvexPoly(face_mask,cv2.convexHull(head),1)
    face_mask=(face_mask>0)&mask;features=[]
    for role,start,end,threshold in (('eye',11,17,.35),('eye',17,23,.35),('mouth',24,28,.25)):
        group=points[start:end];confidence=float(np.median(group[:,2]))
        if confidence<threshold:continue
        xy=group[:,:2]
        if ((xy[:,0]<-w*.1)|(xy[:,0]>w*1.1)|(xy[:,1]<-h*.1)|(xy[:,1]>h*1.1)).any():continue
        x0,y0=np.floor(xy.min(0)-2).astype(int);x1,y1=np.ceil(xy.max(0)+3).astype(int)
        x0,y0=max(0,x0),max(0,y0);x1,y1=min(w,x1),min(h,y1)
        if min(x1-x0,y1-y0)<2:continue
        patch=source[y0:y1,x0:x1]
        if float(np.ptp(patch.mean(2)))<.035:continue
        support=np.zeros(mask.shape,np.uint8);cv2.fillConvexPoly(support,cv2.convexHull(np.rint(xy).astype(np.int32)),1)
        support=cv2.dilate(support,np.ones((5,5),np.uint8))>0;support&=mask
        if support.sum()<2:continue
        features.append({'role':role,'support':support,'center':xy.mean(0),'bbox':list(map(int,[x0,y0,x1-x0,y1-y0])),
            'confidence':confidence,'evidence':'R35 local 28-point prediction plus original-source contrast'})
    if not any(f['role']=='eye' for f in features):return abstained(mask,'landmarks lacked supported eye evidence')
    return {'face':face_mask,'features':features,'face_box':[float(box[0]),float(box[1]),float(box[2]-box[0]),float(box[3]-box[1])],
        'status':'source_supported','provider':'R35 YOLOv3 + HRNetV2, CPU','face_score':float(box[4]),
        'keypoints':points,'qualified_face_count':len(qualified),
        'face_detections':[{'bbox':candidate_box,'keypoints':candidate_points}
            for _,candidate_box,candidate_points in sorted(qualified,key=lambda q:-q[0])],
        'is_general_face_detector':False,'is_identity_recognition':False}


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

@lru_cache(maxsize=4)
def verify_runtime(config_text):
    config=json.loads(config_text);model=ROOT/'models/anime-face-28'
    record=json.loads((model/'source.json').read_text('utf8'))
    for name,item in record['weights'].items():
        if digest(model/(name+'.safetensors'))!=item['info']['lfs']['sha256']:raise ValueError('Local model fingerprint changed')
    base=ROOT/'third_party/hysts_anime_face_detector'
    for file,sha in record['files'].items():
        if digest(base/file)!=sha:raise ValueError('Vendored model source changed')
    runtime=Path(config['python'])
    if not runtime.is_file():raise ValueError('Configured portrait runtime unavailable')
    return runtime,record


def detect_structure(source,mask):
    config_file=ROOT/'models/anime-face-28/runtime.json'
    if not config_file.is_file():return abstained(mask,'local portrait model runtime not configured')
    try:
        config_text=config_file.read_text('utf8');runtime,record=verify_runtime(config_text)
        image=np.uint8(np.clip(source[:,:,::-1]*255,0,255));payload=cv2.imencode('.png',image)[1].tobytes()
        key=hashlib.sha256(payload+record['commit'].encode()+digest(ROOT/'tools/anime_landmark_worker.py').encode()).hexdigest()
        folder=ROOT/'outputs/portrait-feature-cache'/key;folder.mkdir(parents=True,exist_ok=True)
        result=folder/'prediction.json'
        if not result.is_file():
            source_file=folder/'source.png';source_file.write_bytes(payload)
            completed=subprocess.run([str(runtime),'-u','-B',str(ROOT/'tools/anime_landmark_worker.py'),
                '--images',str(source_file),'--output',str(result)],cwd=ROOT,capture_output=True,timeout=120,
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform=='win32' else 0)
            (folder/'worker.log').write_bytes(completed.stdout+completed.stderr)
            if completed.returncode:raise RuntimeError('Local landmark worker failed; see private feature-cache log')
        rows=json.loads(result.read_text('utf8'))
        if len(rows)!=1 or rows[0].get('shape')!=[source.shape[1],source.shape[0]]:raise ValueError('Cached landmark shape differs')
        structure=structure_from_faces(source,mask,rows[0].get('faces',[]));structure['cache_key']=key
        return structure
    except (OSError,ValueError,KeyError,RuntimeError,subprocess.SubprocessError) as error:
        return abstained(mask,str(error))
