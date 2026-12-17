"""Native Pi4 dense 3D tracks sampled at our original sparse queries."""
from pathlib import Path

import numpy as np

from ...contracts import Prediction
from .base import Adapter, Blocked, cpu_numpy, parameters


_MAX_SIDE = 512  # pi4/io.py, also the official example's default
_VISIBILITY_THRESHOLD = 0.5  # pi4 visualization export threshold, not tracking confidence


def _prepare_video(video):
    from PIL import Image

    h, w = video.shape[1:3]
    scale = _MAX_SIDE / max(h, w)
    new_h, new_w = (max(16, 16 * round(scale * size / 16)) for size in (h, w))
    if (new_h, new_w) != (h, w):
        video = np.stack([
            np.asarray(Image.fromarray(frame).resize((new_w, new_h), Image.Resampling.LANCZOS))
            for frame in video
        ])
    rgb = video.transpose(0, 3, 1, 2)[None].astype(np.float32, order='C')
    rgb /= 255
    return rgb


def _field(result, key, shape):
    value = result.get(key)
    actual = getattr(value, 'shape', None)
    if actual != shape:
        raise Blocked('invalid_prediction', f'Pi4 {key}: expected shape {shape}, got {actual}')
    return value


def _sample_positive_weights(dense, xy):
    """Sample native [T,H,W,...] without reading zero-weight neighbors of NaNs."""
    frames, h, w, *channels = dense.shape
    # The input contract admits the outer half-pixel; sampling extends the edge pixel there.
    x, y = np.clip(xy, 0, [w - 1, h - 1]).T
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    dx, dy = x - x0, y - y0
    sampled = np.zeros((frames, len(x), *channels), dtype=np.float64)
    for ix, iy, weight in ((x0, y0, (1 - dx) * (1 - dy)), (x1, y0, dx * (1 - dy)),
                           (x0, y1, (1 - dx) * dy), (x1, y1, dx * dy)):
        used = weight > 0
        if used.any():
            # Gather first on the native device; do not copy the dense field to the host.
            data = cpu_numpy(dense[:, iy[used].tolist(), ix[used].tolist()])
            sampled[:, used] += data * weight[used].reshape((1, -1) + (1,) * len(channels))
    return sampled


class Pi4Adapter(Adapter):
    def load(self):
        checkpoint = self.context.weight('Pi4/model.safetensors')
        if not checkpoint.is_file():
            raise Blocked('missing_weights', f'Pi4 local checkpoint is not a file: {checkpoint}')
        import pi4

        origin = getattr(pi4, '__file__', None)
        if origin is None or Path(origin).resolve() != (self.context.source / 'pi4/__init__.py').resolve():
            raise Blocked('environment_missing', 'Pi4 package must come from the configured source checkout')
        self.model = pi4.Pi4.from_pretrained(str(checkpoint)).to(self.context.device).eval()
        self.parameter_count = parameters(self.model)

    def _to_model_input(self, rgb):
        import torch

        return torch.from_numpy(rgb).to(self.context.device)

    def predict(self, sample):
        frames, h, w, _ = sample.video.shape
        if frames < 2:
            raise Blocked('protocol_unsupported', 'Pi4 tracking requires at least two frames')
        rgb = _prepare_video(sample.video)
        new_h, new_w = rgb.shape[-2:]
        images = self._to_model_input(rgb)
        query_times = sample.queries[:, 0].astype(int)
        xy = (sample.queries[:, 1:] + 0.5) * np.array([new_w / w, new_h / h]) - 0.5
        tracks = np.empty((frames, len(xy), 3), dtype=np.float64)
        visibility = np.empty((frames, len(xy)), dtype=bool)
        anchors = np.unique(query_times)
        reference_poses = None
        reference_scale = None
        extension = self.context.options.get('finite_extension')
        if extension not in (None, 'edge-depth-ray-v1'):
            raise Blocked('protocol_unsupported', 'unknown Pi4 finite_extension: ' + str(extension))
        if extension is not None:
            from ..pi4_finite_extension import sample_tracks
        audit = []
        for anchor in anchors.tolist():
            indices = np.flatnonzero(query_times == anchor)
            result = self.model(images, query_frame=anchor)
            if not isinstance(result, dict):
                raise Blocked('invalid_prediction', 'Pi4 expected a dict of native tracking outputs')
            if cpu_numpy(_field(result, 'query_frame', (1,)))[0] != anchor:
                raise Blocked('invalid_prediction', f'Pi4 query_frame does not match requested anchor {anchor}')
            dense = _field(result, 'tracks_3d', (1, frames, new_h, new_w, 3))[0]
            visible = _field(result, 'visibility', (1, frames, new_h, new_w))[0]
            poses = cpu_numpy(_field(result, 'camera_poses', (1, frames, 4, 4)))[0].astype(np.float64)
            scale = float(cpu_numpy(_field(result, 'metric_scale', (1,)))[0])
            if not np.isfinite(scale) or scale <= 0:
                raise Blocked('invalid_prediction', 'Pi4 metric_scale must be finite and positive')
            if (not np.isfinite(poses).all() or not np.allclose(poses[:, 3], [0, 0, 0, 1])
                    or np.any(np.linalg.det(poses[:, :3, :3]) <= 0)):
                raise Blocked('invalid_prediction', 'Pi4 camera_poses must be finite camera-to-world transforms')
            if reference_poses is None:
                reference_poses, reference_scale = poses, scale
            elif not np.allclose(poses, reference_poses, rtol=1e-4, atol=1e-5):
                raise Blocked('invalid_prediction', 'Pi4 camera_poses differ across query anchors')
            elif not np.isclose(scale, reference_scale, rtol=1e-4, atol=0):
                raise Blocked('invalid_prediction', 'Pi4 metric_scale differs across query anchors')

            group_tracks = _sample_positive_weights(dense, xy[indices])
            if extension is not None:
                group_tracks = sample_tracks(result, xy[indices], group_tracks, indices, audit, h=new_h, w=new_w)
                print(f'Pi4 {extension}: anchor {anchor} ({len(audit)}/{len(anchors)})', flush=True)
            if not np.isfinite(group_tracks).all():
                frame, point = np.argwhere(~np.isfinite(group_tracks).all(axis=-1))[0]
                raise Blocked('invalid_prediction', f'Pi4 non-finite XYZ at target frame {frame}, query index '
                              f'{indices[point]} (anchor {anchor}); native out-of-image results cannot be filled')
            probability = _sample_positive_weights(visible, xy[indices])
            if not np.isfinite(probability).all() or np.any((probability < -1e-7) | (probability > 1 + 1e-7)):
                raise Blocked('invalid_prediction', 'Pi4 sampled visibility must be a finite probability')
            tracks[:, indices] = group_tracks
            visibility[:, indices] = probability >= _VISIBILITY_THRESHOLD
            del result, dense, visible

        # Upstream already scales XYZ in world space: scale the extrinsic translation only.
        reference_poses[:, :3, 3] *= reference_scale
        return self.checked(sample, Prediction(tracks, visibility, 'world', {
            'camera_to_world': reference_poses.tolist(), 'metric_scale': reference_scale,
            'native_resize_hw': [new_h, new_w], 'query_frame_groups': len(anchors),
            'visibility_threshold': _VISIBILITY_THRESHOLD,
            **({'finite_extension': extension, 'finite_extension_audit': audit} if extension else {}),
        }))
