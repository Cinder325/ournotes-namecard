"""R00/R35/R42. Optional, local-only photo/clip preview for the desktop studio.

Keep the studio interpreter free of Torch and the research-only modules.
Only the configured model interpreter imports them, inside the worker.
"""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
EVENT = 'NAMECARD_PREVIEW '
STYLES = ('portrait_words', 'portrait_color', 'portrait_bust', 'portrait_card')


class PortraitIssue(ValueError):
    """Only explicitly authored messages may be returned to the studio."""
    def __init__(self,message):
        super().__init__(message)
        self.portrait_message=message


def preview(source, work, *, style, inventory, start_seconds, duration, progress, max_frames=3, times=None):
    if style not in STYLES:
        raise ValueError('请选择可用的离线人像风格')
    cfg = json.loads((ROOT/'models/anime-face-28/runtime.json').read_text('utf8'))
    python = Path(cfg['python'])
    if not python.is_file():
        raise PortraitIssue('本机的人像模型环境不可用，请检查人像模型设置')
    work = Path(work).resolve()
    cmd = [str(python), '-B', '-X', 'utf8', '-u', str(Path(__file__).resolve()),
           str(Path(source).resolve()), str(work), style, str(Path(inventory).resolve()),
           str(start_seconds), str(duration), str(max_frames), json.dumps(times)]
    progress(.005, '正在启动本地人像模型')
    from namecard_studio import worker_env
    result = error = None
    with subprocess.Popen(cmd, cwd=ROOT, env=worker_env(), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True, encoding='utf8',
                          errors='replace', creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)) as proc:
        try:
            for line in proc.stdout:
                if not line.startswith(EVENT):
                    continue
                event = json.loads(line[len(EVENT):])
                if 'progress' in event:
                    progress(event['progress'], event['message'])
                elif 'result' in event:
                    result = event['result']
                else:
                    error = event['error']
        except BaseException:
            # Cooperative stop. Never kill the encoder or the studio, and
            # never mark files from an interrupted run as completed previews.
            (work/'STOP').touch()
            for _ in proc.stdout:
                pass
            raise
    if error or proc.returncode or not result:
        raise PortraitIssue(error or '离线人像未完成，请检查本地人像模型、库存及视频编码环境')
    return result


def inputs(source, start, duration, times=None):
    import cv2
    import numpy as np
    from collage.temporal_portrait import aligned_frame
    from tools.portrait_media import sample

    if source.suffix.lower() in ('.jpg','.jpeg','.png','.bmp','.webp'):
        raw = cv2.imdecode(np.frombuffer(source.read_bytes(),np.uint8),cv2.IMREAD_UNCHANGED)
        if raw is None or raw.dtype!=np.uint8 or max(raw.shape)>8192 or raw.shape[0]*raw.shape[1]>32_000_000:
            raise PortraitIssue('请选择可读的常规 8 位人像图片')
        if raw.ndim==2:
            raw=cv2.cvtColor(raw,cv2.COLOR_GRAY2BGR)
        elif raw.shape[2]==4:
            alpha=raw[:,:,3:4].astype(np.float32)/255.
            raw=np.uint8(raw[:,:,:3]*alpha+255*(1.-alpha))
        return [(0,None,aligned_frame(raw))], 1., 1, raw

    if not (0<=start<=86400 and .2<=duration<=20):
        raise PortraitIssue('人像视频请选择 0.2 到 20 秒的片段')
    cap=cv2.VideoCapture(str(source))
    try:
        rate=cap.get(cv2.CAP_PROP_FPS)
        length=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or not 10<=rate<=120:
            raise PortraitIssue('人像预览需要可读的恒定帧率视频，帧率为每秒 10 至 120 帧')
        if times is not None:
            from tools.portrait_media import frame_indices
            try:indices=frame_indices(cap,times)
            except ValueError as exc:raise PortraitIssue(str(exc)) from exc
            if times[0]<start-1e-6 or times[-1]>=start+duration+1e-6:
                raise PortraitIssue('请将所有手动取帧时间设在所选片段内')
        # Some MP4s report trailing edit-list frames the decoder never emits.
        if round((start+duration)*rate)>=length-2:
            pos=max(0,length-12)
            if cap.set(cv2.CAP_PROP_POS_FRAMES,pos):
                while pos<length and cap.grab():
                    pos+=1
                length=pos
    finally:
        cap.release()
    first=round(start*rate)
    stop=min(length,first+round(duration*rate))
    if stop<=first:
        raise PortraitIssue('视频起点超出可用时长，请调整起始秒数。')
    n=max(1,round((stop-first)*10/rate))
    entries=list(sample(source,first/rate,n/10,10.))
    if len(entries)!=n:
        raise PortraitIssue('没有读完所选片段，请缩短时长或检查原视频。')
    if times is not None:
        if indices[-1]>=length:raise PortraitIssue('末尾选帧超出可解码范围，请提前一帧。')
        # Preserve the automatic track and its anchors when the user edits
        # the final selection. Insert only non-grid source frames.
        seen={e[0] for e in entries}
        extra=sorted(set(indices)-seen)
        if extra:
            cap=cv2.VideoCapture(str(source))
            try:
                from namecard_studio.sampling import read_frames
                for index,raw in read_frames(cap,extra):
                    entries.append((index,'manual',aligned_frame(raw)))
            finally:cap.release()
            entries.sort(key=lambda e:e[0])
            stop=max(stop,extra[-1]+1)
    return entries,rate,stop,None


def basis(entries, rows, renderer, sizes, rate, pts, progress):
    """Plan the cut anchors directly from this upload. Do not reuse another account."""
    from tools import plan_dialogue_video as d
    from collage.limits import SizeLimits
    sections=list(d.shots(entries,rows))
    keys,prior=[],[]
    for j,(a,b,order) in enumerate(sections):
        progress(.23+.19*j/len(sections), f'正在规划镜头 {j+1}/{len(sections)} 的五官和发型')
        key=d.plan_key(entries,rows,order,renderer.assets,sizes,prior)
        k=next(i for i in range(a,b) if entries[i][0]==key['frame'])
        prior.append((d.appearance(entries[k],rows[k]),key['lit']))
        keys.append(key)
    cuts=d.plan(entries,rows,keys,renderer,sizes)
    limits=SizeLimits(renderer.assets,sizes)
    frames=[dict(start=t) for t in pts[:-1]]
    for j,shot in enumerate(cuts):
        progress(.42+.09*j/len(cuts), f'正在检查镜头 {j+1}/{len(cuts)} 的动作范围')
        # project_dialogue solves one offset and strength for the entire cut.
        first=d.project_dialogue(shot,renderer,limits)[0][1]
        frames[shot['start']].update(strength=first['strength'],correction=first['correction'])
    return dict(schema='ournotes.dialogue/1',executable=False,frame_rate=rate,first=pts[0],
                stop=pts[-1],uncalibrated_background_experiment=True,shots=cuts,frames=frames)


def performance_id(source,inventory,entries,rate,stop,assets,sizes):
    """A change to the upload, frame range, local stock, or tools starts a new pass."""
    import hashlib
    digest=hashlib.sha256(b'portrait-acting/1')
    digest.update(json.dumps([rate,stop,[e[0] for e in entries],inventory.name,sizes],
                             sort_keys=True).encode())
    for file in (source,inventory):
        with file.open('rb') as stream:
            for chunk in iter(lambda:stream.read(1024*1024),b''):
                digest.update(chunk)
    for key,asset in sorted(assets.items()):
        digest.update(key.encode())
        digest.update(str(asset.capacity).encode())
        digest.update(memoryview(asset.rgba).cast('B') if asset.rgba.flags.c_contiguous
                      else asset.rgba.tobytes())
    for path in (Path(__file__),ROOT/'tools/plan_dialogue_video.py',ROOT/'tools/refine_dialogue.py',
                 ROOT/'collage/temporal_portrait.py',ROOT/'collage/expression_card.py',
                 *sorted((ROOT/'collage').glob('eye_*.py')),ROOT/'collage/iris_optics.py',
                 ROOT/'models/anime-face-28/runtime.json'):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def last_acting(work,signature):
    """Only the preceding private portrait revision of this upload is eligible."""
    import gzip
    import re
    match=re.fullmatch(r'portrait_(\d+)', work.name)
    if not match or int(match[1])<2:
        return None
    path=work.parent/f'portrait_{int(match[1])-1:03d}'/'sequence.json.gz'
    if not path.is_file() or path.resolve()!=path:
        return None
    try:
        with gzip.open(path,'rt',encoding='utf8') as stream:
            data=json.load(stream)
    except (gzip.BadGzipFile,EOFError,json.JSONDecodeError):
        # An interrupted render may have stopped partway through the file.
        return None
    acting=data.pop('acting',{})
    if acting.get('signature')!=signature:
        return None
    return acting.get('words',data),acting['basis'],acting['anchors']


def anchors_for_color(ref,rows):
    """Retain only cut boundaries and the detected geometry of each key pose."""
    keys={s['key'] for s in ref['shots']}
    cuts=[{k:s[k] for k in ('key','hair_reference','scale') if k in s} for s in ref['shots']]
    points=[dict(start=ref['frames'][s['start']]['start']) for s in ref['shots']]
    for i,cut in enumerate(cuts):
        cut['start']=i
    short=dict(first=ref['first'],stop=ref['stop'],frame_rate=ref['frame_rate'],
               uncalibrated_background_experiment=True,shots=cuts,frames=points)
    return short,[r for r in rows if r['index'] in keys]


def solve_acting(source,entries,rate,stop,still,renderer,sizes,progress,*,detected=None):
    from tools import refine_dialogue as d
    rows=detected or d.landmarks(entries,progress=lambda i,n:progress(.04+.18*i/n,f'识别面部 {i}/{n}'))
    for row in rows:
        if not row['faces']:
            if still is not None:
                raise PortraitIssue('没有识别到人脸，请选用双眼清晰的单人近景。')
            raise PortraitIssue(f"原片 {row['index']/rate:.2f} 秒附近没有识别到人脸，请调整起点或缩短片段。")
    if still is None:
        rate,pts=d.timing(source,entries,stop/rate)
        pupils=d.read_pupils(source,entries,rows)
        # Retain the old 5 Hz anchors with 10 Hz acting. Changing the anchor
        # grid changes the neutral pose, eyes and donor cut for the hair.
        pairs=[(e,r) for e,r in zip(entries,rows,strict=True) if e[1]!='manual'][::2]
        anchors=[e for e,r in pairs]
        _,anchor_pts=d.timing(source,anchors,stop/rate)
        ref=basis(anchors,[r for e,r in pairs],renderer,sizes,rate,anchor_pts,progress)
    else:
        pts=[0,1]
        pupils=[d.source_pupils(still,entries[0][2],rows[0])]
        ref=basis(entries,rows,renderer,sizes,rate,pts,progress)
    data=d.perform(ref,entries,rows,renderer,sizes,pts,pupils,
                   progress=lambda i,n:progress(.51+.23*i/n,f'追踪眉眼和口型 {i}/{n}'))
    return data,*anchors_for_color(ref,rows)


def compact_head(image, row, renderer, sizes):
    """Frame a still from the outset. Never shrink a finished sticker stack.

    The original expression solver places many sheets at their minimum size.
    Change its input field of view while reserving room for a torso, leaving
    the face solver, original close-up modes and their cached acting intact.
    """
    import numpy as np
    from tools import plan_dialogue_video as planner

    for width in (58., 69., 81.):
        src, keep, hints, matrix = planner.portrait(image, row, width)
        if sum(f['role'] == 'eye' for f in hints['features']) != 2:
            continue
        layers, _ = planner.plan_expression(renderer.assets, src, keep, hints, sizes, 164,
                                            fringe_anchors=False)
        if not layers:
            continue
        # Move the entire stack by an integer number of rows. No clipping,
        # per-part edits or changes to the source art are involved.
        lift = min(26, int(min(p['y'] for p in layers) * renderer.height))
        layers = [dict(p, y=p['y']-lift/renderer.height) for p in layers]
        motion = np.eye(3)
        motion[1, 2] = -lift
        return dict(layers=layers, scale=float(matrix[0, 0]*planner.SCALE),
                    matrix=motion.tolist(), hair=[0., 0.])
    return None


def small_face_crop(still, row):
    """Give a single distant face enough sampling density for gaze and shoulders."""
    if len(row['faces']) != 1:
        return None
    x1,y1,x2,y2,score = row['faces'][0]['bbox'][:5]
    if score < .7 or not 0 < x2-x1 < 36:
        return None
    h,w = still.shape[:2]
    scale = min(384/w,216/h)
    sw,sh = max(1,round(w*scale)),max(1,round(h*scale))
    cx = ((x1+x2)/2-(384-sw)//2)*w/sw
    cy = ((y1+y2)/2-(216-sh)//2)*h/sh
    side = min(w,h,round(3.45*(x2-x1)*w/sw))
    if side < 96:
        return None
    left = min(w-side,max(0,round(cx-side*.5)))
    top = min(h-side,max(0,round(cy-side*.34)))
    return still[top:top+side,left:left+side]


def plan_bust(image, row, renderer, sizes, *, native=False):
    """Return an independent one-frame performance, or defer to the close-up."""
    from tools import plan_dialogue_video as planner
    from collage.upper_body import measure_garment
    from collage.bust_hair import still_bust

    geometry = planner.face_axes(row)
    garment = measure_garment(image, geometry)
    if garment is None:
        return
    head = compact_head(image, row, renderer, sizes)
    if not head:
        return
    frame = still_bust(image, head, geometry, garment, planner.PIVOT, renderer, sizes)
    if native and frame and _light_hair(frame):
        from collage.upper_body import still_bust as word_bust
        words = word_bust(head, geometry, garment, planner.PIVOT, renderer, sizes)
        if words:
            frame = dict(words, hair_mode='words')
    if frame:
        return dict(schema='ournotes.dialogue/2', style='portrait_bust', executable=False,
                    frame_rate=1., first=0, stop=1, uncalibrated_background_experiment=True,
                    fallback_shots=[], word_hair_shots=[1] if frame['hair_mode'] == 'words' else [],
                    frames=[dict(frame, source=0, shot=0, start=0, stop=1)])


def _light_hair(frame):
    from collage.portrait_ribbons import background
    return any(p['asset_key'] == background(6) and p.get('component_role') in ('fringe','side_hair')
               for p in frame['layers'])


def _card_frames(data, entries, rate, renderer, stock, max_frames, progress):
    """Only an internal list of validated poses crosses the worker boundary."""
    from collage.portrait_card import fit_card, representatives
    from collage.render import Renderer
    from collage.dialogue_identity import validate_layers
    from collage.limits import SizeLimits

    assets, sizes = stock
    native = Renderer(assets,816,459)
    limits = SizeLimits(assets,sizes)
    selected = representatives(data['frames'], max_frames)
    sources = {t for t,_,_ in entries}
    frames = []
    for j, f in enumerate(selected):
        progress(.87+.12*j/len(selected), f'匹配已校准的文字和背景 {j+1}/{len(selected)}')
        if f['source'] not in sources:
            raise PortraitIssue('找不到对应的视频原帧，请重新生成')
        try:
            layers = fit_card(f['layers'], renderer, native, sizes)
            validate_layers(layers, native, limits)
        except ValueError as e:
            raise PortraitIssue(f"第 {j+1} 张无法在当前已校准的素材和 200 层内完成，请换一个画面。") from e
        frames.append(dict(index=f['source'], time=f['source']/rate, layers=layers))
    return dict(style='portrait_card', frames=frames)


def _card_hair(neutral, ref, entries, rows, renderer, sizes, data, progress):
    """Bright paper would vanish against the white card. Use whole words there."""
    from tools import refine_dialogue as d
    from collage.upper_body import restyle_bust
    from collage.dialogue_identity import linked_shots

    light = {f['shot'] for f in data['frames'] if _light_hair(f)}
    use_words = {i for group in linked_shots(ref).values() if light.intersection(group) for i in group}
    if not use_words:
        return data
    words = d.style_performance('portrait_words',neutral,ref,entries,rows,renderer,sizes,
                                progress=lambda *_:progress(.85,'将浅发换成实装可用的文字发束'))
    keys = {s['key'] for s in ref['shots']}
    images = {t:image for t,_,image in entries if t in keys}
    axes = {row['index']:d.face_axes(row) for row in rows if row['index'] in keys}
    backup = restyle_bust(words,ref,images,axes,d.PIVOT,renderer,sizes,
                          progress=lambda *_:progress(.86,'核对衣领和发束的交叠'))
    d.check_alignment(data,backup)
    return dict(data,frames=[b if a['shot'] in use_words else a
                             for a,b in zip(data['frames'],backup['frames'],strict=True)])



def generate(source, work, style, inventory, start, duration, progress, max_frames=3, times=None):
    import cv2
    import gzip
    import numpy as np
    from tools import refine_dialogue as d
    from collage.dialogue_identity import validate_layers
    from collage.temporal_portrait import aligned_frame
    from collage.portrait_ribbons import background
    cv2.setNumThreads(1)
    if style not in STYLES:
        raise ValueError('未知人像风格')
    progress(.01,'正在读取画面和已持有的拼贴素材')
    entries,rate,stop,still=inputs(source,start,duration,times)
    native = style == 'portrait_card'
    if native:
        from collage.portrait_stock import card_assets
        stock = card_assets(inventory, ROOT/'data/editor-execution-profile.json')
        if not all(background(i) in stock[0] for i in (1,3)) or not any(a.text for a in stock[0].values()):
            raise PortraitIssue('增强人像需要已持有且校准的黑底、笔记纸和文字贴纸。请先检查库存及校准。')
        style = 'portrait_bust'
    assets,sizes=d.library(True,inventory)
    if not all(background(i) in assets for i in (1,3)):
        raise PortraitIssue('当前本地库存缺少可用的黑色背景或笔记纸。')
    renderer=d.Renderer(assets,816,459)
    limits=d.SizeLimits(assets,sizes)
    bust = style == 'portrait_bust' and still is not None
    data = prior = acting = None
    if bust:
        progress(.04, '正在识别肩颈、衣领和胸前手势')
        row = d.landmarks(entries)[0]
        crop = small_face_crop(still, row) if native else None
        if crop is not None:
            progress(.16, '人脸较小，正在重新取景至上半身')
            candidate = [(0,None,aligned_frame(crop))]
            closer = d.landmarks(candidate)[0]
            if len(closer['faces']) == 1:
                still, entries, row = crop, candidate, closer
        if not row['faces']:
            raise PortraitIssue('没有识别到人脸，请选用双眼和肩颈清楚的单人图片。')
        progress(.25, '正在给肩线和衣服留出空间')
        data = plan_bust(entries[0][2], row, renderer, sizes, native=native and background(6) not in stock[0])
    if data is None:
        signature = None if native else performance_id(source,inventory,entries,rate,stop,assets,sizes)
        prior = last_acting(work,signature) if not native else None
        if prior:
            progress(.73,'沿用同片段的视线、眨眼和口型')
            neutral, ref, rows = prior
        else:
            neutral, ref, rows = solve_acting(source,entries,rate,stop,still,renderer,sizes,progress,
                                              detected=[row] if bust else None)
        # Only the neutral close-up belongs in the shared acting cache.
        if native and still is None:
            from collage.portrait_card import key_poses
            chosen={round(at*rate) for at in times} if times else None
            if chosen and max(chosen)>=stop:
                chosen.remove(max(chosen))
                chosen.add(stop-1)
            neutral, selected_sources = key_poses(neutral, max_frames, chosen)
        elif not native:
            acting = dict(signature=signature,basis=ref,anchors=rows,words=neutral)
        title = {'portrait_color':'铺设发束和衣领', 'portrait_words':'按发束排列文字',
                 'portrait_bust':'核对发束、肩线和衣领'}[style]
        def display_step(j, n):
            stage = f'{j/n:.0%}' if style == 'portrait_bust' and not bust else f'{min(j+1,n)}/{n}'
            progress(.74+(.10 if native else .13)*j/n, f'{title} {stage}')
        data = d.style_performance('portrait_words' if bust else style,neutral,ref,entries,rows,renderer,sizes,
                                   progress=display_step)
        if bust:
            data = dict(data, style=style, fallback_shots=[1])
    for f in data['frames']:
        validate_layers(f['layers'],renderer,limits)
    if native:
        if still is None:
            if background(6) not in stock[0]:
                data = _card_hair(neutral, ref, entries, rows, renderer, sizes, data, progress)
            data = dict(data, frames=[f for f in data['frames'] if f['source'] in selected_sources])
        return _card_frames(data, entries, rate, renderer, stock, max_frames, progress)
    d.save_sequence(work,dict(data,acting=acting) if acting else data)
    with gzip.open(work/'sequence.json.gz','rt',encoding='utf8') as stream:
        data=json.load(stream)
    if still is None:
        d.encode(source,data,renderer,work,save_review=False,
                 progress=lambda i,n:progress(.87+.12*i/n,f'逐帧重放和编码 {i}/{n}'))
        media,comparison='collage.mp4','compare.mp4'
    else:
        progress(.91,'正在核对整张名片的图层重放')
        im=d.checked_replay(renderer,data['frames'][0])[:459]
        media,comparison='preview.png','review.jpg'
        (work/media).write_bytes(cv2.imencode('.png',im)[1].tobytes())
        original=aligned_frame(still)
        panel=np.hstack((cv2.resize(original,(816,459)),im))
        (work/comparison).write_bytes(cv2.imencode('.jpg',panel)[1].tobytes())
    counts=[len(f['layers']) for f in data['frames']]
    return dict(preview=media,comparison=comparison,count=len(counts),max_layers=max(counts),
                min_layers=min(counts),fallback_shots=data.get('fallback_shots',[]),
                word_hair_shots=data.get('word_hair_shots',[]),
                duration=(stop-data['first'])/rate if still is None else 0.,style=style,
                reused=prior is not None)


def worker(source,work,style,inventory,start,duration,max_frames=3,times=None):
    import time
    def send(**info):
        print(EVENT+json.dumps(info,ensure_ascii=False),flush=True)

    last=-1.
    def progress(fraction,message):
        nonlocal last
        if (work/'STOP').exists():
            raise InterruptedError('离线人像已停止')
        now=time.monotonic()
        if now-last>=.25:
            send(progress=fraction,message=message)
            last=now

    try:
        info=generate(source,work,style,inventory,start,duration,progress,max_frames,times)
    except PortraitIssue as exc:
        send(error=exc.portrait_message)
    except ImportError:
        send(error='独立人像环境缺少所需模块，请检查人像模型配置。')
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        print('Preview failed:',type(exc).__name__,file=sys.stderr)
        send(error='无法完成该人像片段，请检查素材或选择双眼清楚的近景。')
    else:
        send(result=info)
        return 0
    return 1


if __name__=='__main__':
    sys.path.insert(0,str(ROOT))
    src,out,mode,stock,at,seconds,*count=sys.argv[1:]
    sys.exit(worker(Path(src),Path(out),mode,Path(stock),float(at),float(seconds),int(count[0]) if count else 3,json.loads(count[1]) if len(count)>1 else None))
