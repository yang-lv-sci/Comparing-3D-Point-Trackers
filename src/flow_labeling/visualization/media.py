"""CPU renderer and a streaming local H.264 encoder for inspection clips."""
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .review import trail_segments

INK = '#f0efec'
SURFACE = '#1a1a19'
MARK = '#3987e5'  # same point-trail treatment on both sides; point ID identifies each trace


def _panel(rgb, xy, mask, point_ids, index, trail, font):
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    start = max(0, index-trail+1)
    for k, point_id in enumerate(point_ids):
        for segment in trail_segments(xy[:, k], mask[:, k], start, index+1):
            draw.line(segment, fill=SURFACE, width=4)
            draw.line(segment, fill=MARK, width=2)
        if mask[index, k]:
            x, y = xy[index, k]
            draw.ellipse((x-4,y-4,x+4,y+4), fill=MARK, outline=SURFACE, width=2)
            label = str(point_id)
            size = draw.textlength(label,font=font)
            label_x = min(max(0,x+6),max(0,image.width-size-3))
            label_y = min(max(0,y-11),max(0,image.height-12))
            draw.text((label_x,label_y), label, fill=INK,font=font,stroke_fill=SURFACE,stroke_width=2)
    return image


def _frame(sample, view, index, *, title, scale, trail, font, font_small):
    t, h, w, _ = sample.video.shape
    gutter = 4
    header, footer = 84, 32
    width = 2*w+gutter
    height = h+header+footer
    canvas = Image.new('RGB',(width+(width%2),height+(height%2)),SURFACE)
    rgb = sample.video[index]
    canvas.paste(_panel(rgb,view.pred_xy,view.pred_visible,view.point_ids,index,trail,font_small),(0,header))
    canvas.paste(_panel(rgb,view.gt_xy,view.gt_visible,view.point_ids,index,trail,font_small),(w+gutter,header))
    draw = ImageDraw.Draw(canvas)
    draw.text((10,6),title,fill=INK,font=font)
    camera_label = 'Native prediction K / GT camera' if view.native_camera else 'Frozen GT camera'
    draw.text((10,31),f'EVALUATION REVIEW | {camera_label} | saved scale {scale:.6g}',fill=INK,font=font_small)
    draw.text((10,58),'PREDICTION (aligned)',fill=INK,font=font)
    draw.text((w+gutter+10,58),'GROUND TRUTH',fill=INK,font=font)
    visibility = '' if view.has_pred_visibility else ' | prediction visibility unavailable'
    draw.text((10,header+h+7),f'Frame {index+1}/{t} (source {sample.frame_ids[index]}) | {len(view.point_ids)} display points | labels = point IDs{visibility}',fill=INK,font=font_small)
    return canvas


def encode_comparison(ffmpeg, sample, view, out, poster, *, fps, trail, title, scale):
    """Write original frame order. fps controls review playback, not recorded timestamps."""
    out, poster = Path(out), Path(poster)
    if out.exists() or poster.exists():raise FileExistsError('review video or poster already exists')
    if fps <= 0 or trail <= 0:raise ValueError('fps and trail must be positive')
    font=ImageFont.load_default(size=18); small=ImageFont.load_default(size=14)
    visible = (view.pred_visible & view.gt_visible).sum(-1)
    choices = np.flatnonzero(visible == visible.max())
    poster_index = min(choices,key=lambda i: abs(i-(len(sample.video)-1)/2))
    def image(i):return _frame(sample,view,i,title=title,scale=scale,trail=trail,font=font,font_small=small)
    first = image(0)
    width, height = first.size
    with tempfile.TemporaryDirectory(prefix='encode-',dir=out.parent) as temp:
        temp = Path(temp)
        movie = temp/'review.mp4'
        png = temp/'poster.png'
        with tempfile.TemporaryFile() as err:
            process = subprocess.Popen([str(ffmpeg),'-nostdin','-v','error','-f','rawvideo','-pix_fmt','rgb24',
                '-s',f'{width}x{height}','-r',str(fps),'-i','pipe:0','-an','-c:v','libx264','-preset','fast',
                '-crf','18','-pix_fmt','yuv420p','-threads','2','-movflags','+faststart',str(movie)],
                stdin=subprocess.PIPE,stderr=err)
            try:
                with process.stdin as pipe:
                    for frame in range(len(sample.video)):
                        canvas = first if frame == 0 else image(frame)
                        pipe.write(canvas.tobytes())
                        if frame == poster_index: canvas.save(png)
            except BrokenPipeError:
                pass
            finally:
                code = process.wait()
            if code or not png.is_file() or not movie.is_file():
                err.seek(0)
                raise RuntimeError('local MP4 encoding failed: '+err.read().decode('utf8','replace')[-2000:])
        movie.rename(out); png.rename(poster)
    return width, height
