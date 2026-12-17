"""Archive native 4RC camera-token outputs, including tile-dependent variants."""
import numpy as np
from .camera_geometry import check_intrinsics, check_poses, single_camera


class CameraLog:
    """Mirror the v2 pose and source-geometry cache keys without changing either."""
    def __init__(self):
        self.records = []
        self.lookup = {}
        self.cache = {}
        self.targets = []
        self.sources = []

    def record(self, key, part):
        frame = key[0]
        k = single_camera(part['intrinsic'].detach().float().cpu().numpy(), 3)
        pose = single_camera(part['extrinsic'].detach().float().cpu().numpy(), 4)
        identity = (frame, k.tobytes(), pose.tobytes())
        if identity not in self.lookup:
            self.lookup[identity] = len(self.records)
            self.records.append((frame, k.tolist(), pose.tolist()))
        self.cache[key] = self.lookup[identity]

    def tile(self, source, targets):
        self.sources.append(self.cache[source])
        self.targets.extend(self.cache[key] for key in targets)

    def payload(self, sample):
        anchors = np.unique(sample.queries[:, 0]).astype(int)
        frames = len(sample.video)
        return dict(records=self.records, anchors=anchors.tolist(), frame_ids=sample.frame_ids.tolist(),
                    target_index=np.reshape(self.targets, (len(anchors), frames)).tolist(),
                    source_index=np.reshape(self.sources, (len(anchors), frames // 2)).tolist())


def save(path, sample, pred):
    if pred.coordinate_frame != 'camera':
        raise ValueError('unexpected 4RC prediction coordinates')
    log = pred.metadata.pop('arc4_native_camera')
    ids = np.asarray(log['frame_ids'])
    anchors = np.asarray(log['anchors'])
    target = np.asarray(log['target_index'])
    source = np.asarray(log['source_index'])
    frame, k, pose = map(np.asarray, zip(*log['records']))
    n = len(frame)
    t = len(sample.video)
    times = np.unique(sample.queries[:, 0]).astype(int)
    a = len(times)
    if (sample.metadata['dataset'] != 'adt' or sample.video.shape != (300,512,512,3)
            or pred.metadata['native_padding'] != [6,6]
            or ids.shape != (t,) or not np.array_equal(ids, sample.frame_ids) or len(np.unique(ids)) != t
            or anchors.shape != (a,) or not np.array_equal(anchors, times)
            or np.any((anchors < 0) | (anchors >= t)) or frame.shape != (n,)
            or target.shape != (a,t) or source.shape != (a,t//2)
            or any(x.dtype.kind not in 'iu' for x in (ids, anchors, frame, target, source))
            or any(x.min() < 0 or x.max() >= n for x in (target, source))
            or not np.all(frame[target] == np.arange(t)) or not np.all(frame[source] == anchors[:,None])):
        raise ValueError('4RC camera, frame or anchor correspondence mismatch')
    # Arc.pose_encoding_to_extri_intri uses W/2, H/2 (not MoSE3 pixel centers).
    if (k.shape != (n,3,3) or pose.shape != (n,4,4) or not np.isfinite(k).all()
            or not np.isfinite(pose).all() or not np.all(k[:,[0,1],[0,1]] > 0)
            or not np.all(k[:,:,2] == [259,259,1]) or np.any(k[:,2,:2] != 0)
            or not np.allclose(pose[:,3], [0,0,0,1], atol=1e-6, rtol=0)
            or not np.all(np.linalg.det(pose[:,:3,:3]) > 0)):
        raise ValueError('invalid native 4RC intrinsics or extrinsics')
    check_intrinsics(k)
    check_poses(pose)
    inverse = np.linalg.inv(pose)
    if not np.isfinite(inverse).all():
        raise ValueError('nonfinite 4RC inverse poses')
    # The convenient T-frame view is explicitly the first anchor. Index tables
    # preserve every actual cache choice, even across different tile batch sizes.
    first = target[0]
    with path.open('xb') as stream:
        np.savez_compressed(stream, frame_ids=ids, anchor_indices=anchors, anchor_frame_ids=ids[anchors],
            intrinsics=k[first], focal_px=k[first][:,[0,1],[0,1]], camera_to_model_world=pose[first],
            world_to_camera=inverse[first], camera_to_camera0=inverse[first[0]] @ pose[first],
            record_frame_indices=frame, record_intrinsics=k, record_camera_to_model_world=pose,
            record_world_to_camera=inverse, target_index=target, source_index=source,
            rgb_hw=[512,512], model_input_hw=[518,518],
            convention='4RC token camera; model-relative C2W; K in right/bottom padded pixels; '
                       'default view anchor_indices[0]; record_*[target_index[a,t]] for each anchor/target; '
                       'record_*[source_index[a,t//2]] for its source geometry')
