"""Local MP4 export. Only rendered previews and the source's first audio track."""
from fractions import Fraction
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from . import sampling, worker_env
from editor.plan import digest

HIDDEN = getattr(subprocess, 'CREATE_NO_WINDOW', 0)


def ffmpeg(root):
    """Use the standard runtime, or the already installed local portrait encoder."""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        pass
    path = shutil.which('ffmpeg')
    if path:
        return path
    cfg = root/'models/anime-face-28/runtime.json'
    if cfg.is_file():
        python = Path(json.loads(cfg.read_text('utf8'))['python'])
        if python.is_file():
            try:
                probe = subprocess.run([str(python), '-B', '-X', 'utf8', '-c',
                                        'import imageio_ffmpeg as f;print(f.get_ffmpeg_exe())'],
                                       stdin=subprocess.DEVNULL, capture_output=True, encoding='utf8',
                                       creationflags=HIDDEN, timeout=20, env=worker_env())
            except subprocess.TimeoutExpired as exc:
                raise ValueError('本地编码器启动超时。请在工作台主环境中安装 requirements.txt 指定的 imageio-ffmpeg。') from exc
            path = probe.stdout.strip()
            if not probe.returncode and path and Path(path).is_file():
                return path
    raise ValueError('缺少本地视频编码器，请按安装说明更新 requirements.txt 中的 imageio-ffmpeg。')


def held_frames(rows, rate, first, stop):
    """Fill the approved clip interval. Don't move later poses when a frame is unchecked."""
    ids = [row.get('hold_start', row.get('source_index', round(row['time'] * rate))) for row in rows]
    if (not ids or any(type(i) is not int or not first <= i < stop for i in ids)
            or any(a >= b for a, b in zip(ids, ids[1:]))):
        raise ValueError('选中画面的原始时间点无效，请重新生成。')
    # Backfill the initial hold to preserve the clip's original audio start.
    for row, begin, end in zip(rows, [first] + ids[1:], ids[1:] + [stop]):
        yield row, end - begin


def encode(root, source, info, span, output, *, previews=None, movie=None):
    """Write one constant-rate MP4 into a caller-owned temporary directory."""
    rate = info['fps']
    first, stop = span
    if not 0 <= first < stop <= info['frames']:
        raise ValueError('视频时间范围无效，未导出')
    start, length = first / rate, (stop - first) / rate
    args = [ffmpeg(root), '-hide_banner', '-nostats', '-nostdin', '-n']
    if movie is None:
        args += ['-f', 'image2pipe', '-framerate', str(Fraction(rate).limit_denominator(100000)),
                 '-c:v', 'png', '-i', 'pipe:0']
    else:
        args += ['-protocol_whitelist', 'file,pipe', '-i', str(movie)]
    # Never map the original video, cover image, subtitles, extra tracks, tags or chapters.
    args += ['-protocol_whitelist', 'file,pipe', '-ss', f'{start:.9f}', '-t', f'{length:.9f}',
             '-i', str(source), '-map', '0:v:0', '-map', '1:a:0?', '-map_metadata', '-1',
             '-map_chapters', '-1', '-sn', '-dn', '-t', f'{length:.9f}']
    if movie is None:
        args += ['-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2:0:0:white', '-pix_fmt', 'yuv420p',
                 '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '16']
    else:
        args += ['-c:v', 'copy']
    args += ['-af', 'astats=reset=0:measure_perchannel=none:measure_overall=Peak_level',
             '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', str(output)]
    with tempfile.TemporaryFile(dir=output.parent) as log:
        with subprocess.Popen(args, stdin=subprocess.PIPE if movie is None else subprocess.DEVNULL,
                              stdout=subprocess.DEVNULL, stderr=log, creationflags=HIDDEN) as proc:
            if movie is None:
                try:
                    with proc.stdin:
                        for path, sha, count in previews:
                            if digest(path) != sha:
                                raise ValueError('所选预览已变化，请重新检查成品。')
                            frame = path.read_bytes()
                            for _ in range(count):
                                proc.stdin.write(frame)
                except BrokenPipeError as exc:
                    raise ValueError('视频编码中断，请检查磁盘空间和本机 FFmpeg。') from exc
        if proc.returncode or not output.is_file() or not output.stat().st_size:
            raise ValueError('导出失败，请检查视频音轨、磁盘空间和 FFmpeg 的 H.264 / AAC 支持。')
        log.seek(0)
        # Inspect output stream declarations only, never expose source metadata to the UI.
        header = False
        audio = 'none'
        for line in log:
            if b'Output #0,' in line:
                header = True
            elif header and b'Stream #0:' in line and b'Audio:' in line:
                audio = 'source'
            elif audio == 'source' and b'Peak level dB: -inf' in line:
                audio = 'silent'
        return audio


def export_movie(manager, job, revision, indices, sha, output):
    from .engine import confined, is_portrait
    s = manager.state(job)
    if s.get('revision') != revision or type(revision) is not int:
        raise ValueError('生成版本已变化，请重新检查预览')
    source = manager.video_source(job)
    if digest(source) != s['source_sha256']:
        raise ValueError('原片已变化，请重新导入')
    folder = manager.folder(job)
    info = sampling.source_info(source)
    if is_portrait(s):
        if s['status'] != 'offline_ready' or indices is not None:
            raise ValueError('请先完成离线人像视频')
        movie = manager.media(job, s['work']+'/collage.mp4')
        first = round(s['options']['start_seconds'] * info['fps'])
        stop = min(info['frames'], first + round(s['offline']['duration'] * info['fps']))
        return encode(manager.root, source, info, (first, stop), output, movie=movie)
    if (s['status'] in ('planning', 'uploaded', 'executing') or not sha or not s.get('manifest')
            or sha != s.get('manifest_sha256')):
        raise ValueError('请先完成拼贴并检查成品')
    manifest = confined(folder, s['manifest'])
    if digest(manifest) != sha:
        raise ValueError('预览清单已变化，请重新检查')
    m = json.loads(manifest.read_text('utf8'))
    if m.get('source_sha256') != s['source_sha256']:
        raise ValueError('原片与所选预览不一致')
    frames = m['frames']
    if (not isinstance(indices, list) or not indices
            or any(type(i) is not int or not 0 <= i < len(frames) for i in indices)
            or len(set(indices)) != len(indices)):
        raise ValueError('请选择要导出的视频画面')
    rows = [frames[i] for i in sorted(indices)]
    span = m.get('source_span') or sampling.interval(info, m['options'])
    counts = held_frames(rows, info['fps'], *span)
    previews = ((confined(folder, row['preview']), row['preview_sha256'], n) for row, n in counts)
    return encode(manager.root, source, info, span, output, previews=previews)
