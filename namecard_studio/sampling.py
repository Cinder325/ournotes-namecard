"""Local, source-frame based video sampling. No FPS interpolation or image files."""
import base64
from contextlib import contextmanager
import math

import cv2
import numpy as np


@contextmanager
def video(path):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError('无法读取视频，请用常见的恒定帧率 MP4。')
        yield cap
    finally:
        cap.release()


def dimensions(cap):
    rate = cap.get(cv2.CAP_PROP_FPS)
    length = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    if not 0 < rate <= 1000 or not math.isfinite(length) or length < 1:
        raise ValueError('无法读取原视频帧率与时长')
    return float(rate), int(length)


def source_info(path):
    with video(path) as cap:
        rate, length = dimensions(cap)
        w, h = [int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT)]
        if w*h > 32_000_000 or max(w,h) > 8192:
            raise ValueError('画面过大，请缩小到 8192 像素以内')
        # Edit lists sometimes advertise one or two non-decodable tail frames.
        start = max(0, length - 12)
        if not start or cap.set(cv2.CAP_PROP_POS_FRAMES, start):
            end = start
            while end < length and cap.grab():
                end += 1
            if end > start:
                length = end
    return dict(fps=rate, frames=length, duration=length/rate, width=w, height=h)


def frame_indices(cap, times):
    rate, length = dimensions(cap)
    if not times or any(not 0 <= at < length/rate for at in times):
        raise ValueError('取帧时间越界，请选择原片时长内的时间点')
    ids = [min(length-1, math.floor(t*rate+.5)) for t in times]
    if any(a >= b for a,b in zip(ids, ids[1:])):
        raise ValueError('两个时间点落在同一帧，请删掉重复帧或调整间隔')
    return ids


def read_frames(cap, ids, check=lambda: None):
    """Sequential decode for neighbours. Only seek for long gaps."""
    pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
    for idx in ids:
        check()
        if idx < pos or idx-pos > 40:
            if not cap.set(cv2.CAP_PROP_POS_FRAMES,idx):
                raise ValueError(f'原帧 #{idx} 无法定位')
            pos = round(cap.get(cv2.CAP_PROP_POS_FRAMES))
            if pos > idx:
                raise ValueError(f'定位结果越过原帧 #{idx}')
        while pos < idx:
            if not cap.grab():
                raise ValueError(f'原片在第 {pos} 帧意外结束')
            pos += 1
        ok, frame = cap.read()
        if not ok or frame is None:
            raise ValueError(f'无法解码原帧 #{idx}，请核对原片')
        pos += 1
        yield idx, frame


def thumbnail_page(path, start, count, step=1, large=False):
    # Limit one response, not the number of pages or selected frames.
    if (any(type(v) is not int for v in (start,count,step)) or start < 0
            or not 1 <= count <= 16 or step < 1 or (large and count != 1)):
        raise ValueError('原帧浏览参数无效')
    rows=[]
    with video(path) as cap:
        rate,length=dimensions(cap)
        if start >= length:raise ValueError('帧号超出原片')
        for idx,frame in read_frames(cap,range(start,min(start+count*step,length),step)):
            h,w=frame.shape[:2]
            ratio=min(1,(900 if large else 240)/max(w,h))
            if ratio < 1:
                frame=cv2.resize(frame,(max(1,round(w*ratio)),max(1,round(h*ratio))),interpolation=cv2.INTER_AREA)
            ok,img=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,90 if large else 80])
            if not ok:raise ValueError('原帧缩略图编码失败')
            rows.append(dict(index=idx,time=idx/rate,image=base64.b64encode(img).decode('ascii')))
    return rows


def signature(frame):
    # Keep chroma changes; a mouth or blink can be much smaller than the frame.
    return cv2.resize(frame,(128,72),interpolation=cv2.INTER_AREA)


def different(a,b):
    delta=cv2.absdiff(a,b)
    # Subtitle or HUD changes alone should rarely split an otherwise held pose.
    # Still keep large movements near the edges. No pixels are removed from output.
    core=delta[4:-9]
    return (sum(cv2.mean(delta)[:3])>9 or np.count_nonzero(core>16)>54
            or np.count_nonzero(core>8)>520)


def blended(a,b,c):
    """Penalize only a convincing linear mixture between two *different* images."""
    if not (different(a,b) and different(b,c)):return False
    dx=c.astype(np.float32)-a
    mask=np.abs(dx)>15
    if np.count_nonzero(mask)<64:return False
    diff=dx[mask]
    mid=(b.astype(np.float32)-a)[mask]
    energy=float(diff@diff)
    ratio=float(mid@diff)/energy
    if not .18<ratio<.82:return False
    residual=mid-diff*ratio
    return float(residual@residual)<energy*.015


def holds(frames):
    """One representative near the middle of each held pose. Keep hard cuts."""
    it=iter(frames)
    first=next(it,None)
    if first is None:return
    start,anchor=first
    last=start
    before=None
    for idx,image in it:
        if different(anchor,image):
            if last>start or before is None or not blended(before,anchor,image):
                yield start,last+1
            before=anchor
            start,anchor=idx,image
        last=idx
    yield start,last+1


def recommendation(path,info,*,first=0,stop=None,quick=False,check=lambda:None):
    total=info['frames']
    if stop is None:stop=total
    if not 0<=first<stop<=total:raise ValueError('取帧范围超出原片')
    partial=quick and stop-first>480
    spans=([(int(a),int(a)+64) for a in np.linspace(first,stop-64,4)] if partial else [(first,stop)])
    widths=[];ids=[];starts=[]
    with video(path) as cap:
        for left,right in spans:
            source=((i,signature(im)) for i,im in read_frames(cap,range(left,right),check))
            for a,b in holds(source):
                widths.append(b-a)
                ids.append((a+b-1)//2);starts.append(a)
    if not widths:raise ValueError('没有可采样的原帧')
    # Highly variable holds should not suppress the faster passages.
    step=max(1,int(np.median(widths)))
    return dict(stride=step,rate=info['fps']/step,studied=sum(b-a for a,b in spans),
                partial=partial,ids=None if partial else ids,starts=None if partial else starts)


def interval(info,opt):
    fps,n=info['fps'],info['frames']
    at=opt.get('start_seconds',0)
    if at>=n/fps:raise ValueError('起始时间超出原视频')
    first=min(math.floor(at*fps+.5),n-1)
    length=opt.get('duration')
    stop=n if length is None else min(n,first+max(1,math.floor(length*fps+.5)))
    return first,stop


def select_frames(path,info,opt,check=lambda:None,*,starts=None):
    """Return a strictly increasing sequence of real, zero-based source indices."""
    rate=info['fps']
    first,stop=interval(info,opt)
    mode=opt.get('sampling','fixed')
    limit=opt.get('max_frames')
    if 'frame_ids' in opt or 'times' in opt:
        if 'frame_ids' in opt:ids=opt['frame_ids']
        else:
            with video(path) as cap:ids=frame_indices(cap,opt['times'])
        if (not ids or any(type(i) is not int or not 0<=i<info['frames'] for i in ids)
                or any(a>=b for a,b in zip(ids,ids[1:]))):
            raise ValueError('请选择原片内递增、不重复的帧号')
        if ids[0] < first or ids[-1] >= stop:
            raise ValueError(f'手选原帧超出片段 #{first}～#{stop-1}，请重新选帧或调整起点和时长')
        return ids
    if mode=='all':
        ids=range(first,stop)
    elif mode=='smart':
        rec=recommendation(path,info,first=first,stop=stop,check=check)
        ids=rec['ids']
        if starts is not None:starts.update(zip(ids,rec['starts']))
        if limit and len(ids)>limit:
            ids=[ids[round(i)] for i in np.linspace(0,len(ids)-1,limit)]
    elif mode=='fixed':
        fps=opt['fps']
        if not 0 < fps <= rate+1e-7:
            raise ValueError(f'采样率不能高于原片 {rate:.6g} fps，请选择逐帧模式')
        step=max(1.,rate/fps)
        count=min(math.ceil((stop-first)/step),limit or stop-first)
        ids=[idx for i in range(count) if (idx:=first+math.floor(i*step+.5))<stop]
    else:raise ValueError('未知取帧方式')
    if limit:ids=ids[:limit]
    return ids
