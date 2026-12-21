"""R00. Source sampling and silent preview encoding shared with the portrait worker."""
import subprocess

import cv2
import numpy as np

from collage.temporal_portrait import aligned_frame


from namecard_studio.sampling import frame_indices


def sample(source,start,duration,fps):
    """CFR sampling by presentation time. Keep original indices for auditing."""
    if source.is_dir():
        paths = sorted(source.glob('*.png'))
        paths = paths[round(start*fps):round((start+duration)*fps)]
        for j,path in enumerate(paths):
            image = cv2.imdecode(np.frombuffer(path.read_bytes(),np.uint8),cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f'Cannot decode {path.name}')
            yield round(start*fps)+j,path,aligned_frame(image)
        return
    cap = cv2.VideoCapture(str(source))
    try:
        rate = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or rate<=0:
            raise ValueError('Need a readable local constant frame rate video')
        if rate<fps:
            raise ValueError('Sample rate exceeds input frame rate')
        index = int(start*rate+1e-6)
        if index and not cap.set(cv2.CAP_PROP_POS_FRAMES,index):
            raise ValueError('Video seek failed')
        for i in range(round(duration*fps)):
            wanted = int((start+i/fps)*rate+1e-6)
            while index<=wanted:
                if not cap.grab():
                    raise ValueError(f'Video ended before requested sample {i}')
                index += 1
            ok,frame = cap.retrieve()
            if not ok:
                raise ValueError(f'Failed decoding frame {wanted}')
            yield wanted,None,aligned_frame(frame)
    finally:
        cap.release()


def video_writer(path,fps,*,width=1632):
    import imageio_ffmpeg
    return subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-nostdin',
        '-f','rawvideo','-pixel_format','bgr24','-video_size',f'{width}x460',
        '-framerate',str(fps),'-i','pipe:0','-an','-pix_fmt','yuv420p',
        '-c:v','libx264','-crf','15','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)
