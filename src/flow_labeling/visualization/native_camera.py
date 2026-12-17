"""Reproduce the prediction branch's intrinsics, never fit a camera to test GT."""
from pathlib import Path
import numpy as np

from ..storage import digest_file
from ..inference.camera_geometry import check_intrinsics, check_poses


def load_intrinsics(row, sample, prediction):
    if prediction.coordinate_frame != 'camera':
        raise ValueError('native K review requires camera-space predictions, not camera0 or world')
    path = Path(row['prediction']).with_name('camera-parameters.npz')
    receipt = prediction.metadata.get('native_camera_file', {})
    if receipt.get('model') != row['model'] or receipt.get('sha256') != digest_file(path):
        raise ValueError('missing or mismatched archived native camera')
    frames, h, w, _ = sample.video.shape
    times = sample.queries[:, 0].astype(int)
    anchors, groups = np.unique(times, return_inverse=True)
    with np.load(path, allow_pickle=False) as data:
        if not np.array_equal(data['frame_ids'], sample.frame_ids) or not np.array_equal(data['rgb_hw'], [h,w]):
            raise ValueError('camera frame IDs or pixel layout differ')
        if row['model']=='mose3':
            k = data['intrinsics']
            if k.shape != (3,3):
                raise ValueError('invalid MoSE3 focal matrix')
            check_intrinsics(k)
            check_poses(data['camera_to_model_world'])
            return np.broadcast_to(k, (frames,len(times),3,3))
        ids = data['anchor_indices']
        if not np.array_equal(np.unique(ids), anchors):
            raise ValueError('camera anchors differ from archived queries')
        record_frames = data['record_frame_indices']
        matrices = data['record_intrinsics']
        check_intrinsics(matrices)
        check_poses(data['record_camera_to_model_world'])
        if 'target_index' in data:
            # 4RC sparse tiles can choose different native token slots per anchor.
            index = data['target_index']
            if not np.array_equal(ids, anchors):
                raise ValueError('invalid camera tile order')
        else:
            # Match the worker's direction order, including pair-only target rows.
            offsets, use = data['branch_offsets'], data['target_mask']
            index = np.full((len(anchors), frames), -1, dtype=int)
            for j, anchor in enumerate(ids):
                records = np.arange(offsets[j], offsets[j+1])
                records = records[use[records]]
                index[np.searchsorted(anchors,anchor),record_frames[records]] = records
        if (index.shape != (len(anchors), frames) or np.any(index < 0) or np.any(index >= len(record_frames))
                or not np.all(record_frames[index] == np.arange(frames))
                or matrices.shape != (len(record_frames),3,3) or not np.isfinite(matrices).all()):
            raise ValueError('incomplete per-anchor native camera coverage')
        return matrices[index[groups].T]
