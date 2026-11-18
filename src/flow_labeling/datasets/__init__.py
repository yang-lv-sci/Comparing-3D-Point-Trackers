"""Read-only public-data discovery. No archive extraction or implicit conversion."""
import io
from pathlib import Path
import numpy as np
from PIL import Image
from ..contracts import SequenceInput, GroundTruth
from ..geometry import transform_points


def _images(data):
    if 'images_jpeg_bytes' not in data:
        raise ValueError('required fields missing: images_jpeg_bytes (RGB is not prepared)')
    frames = []
    for encoded in data['images_jpeg_bytes']:
        raw = encoded.tobytes() if isinstance(encoded, np.ndarray) else bytes(encoded)
        with Image.open(io.BytesIO(raw)) as image:
            frames.append(np.asarray(image.convert('RGB')))
    return np.stack(frames)


def _intrinsics(values):
    fx, fy, cx, cy = np.asarray(values, float)
    if not np.isfinite([fx, fy, cx, cy]).all() or min(fx, fy) <= 0:
        raise ValueError('invalid camera intrinsics')
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])


def load_sample(domain, path, *, frame_indices=None):
    path = Path(path)
    if domain in {'interaction','objects','embodied'} and (path.suffix=='.npy' or (path.parent/'frames').is_dir()):
        from .synthverse import load_synthverse
        return load_synthverse(domain,path)
    if domain not in {'adt', 'po', 'dr', 'interaction', 'objects', 'embodied'}:
        raise ValueError('unknown dataset domain')
    if path.suffix != '.npz':
        raise ValueError('source fields require a verified canonical NPZ conversion; object NPY is not unpickled implicitly')
    with np.load(path, allow_pickle=False) as data:
        required = {'tracks_XYZ', 'visibility', 'fx_fy_cx_cy'}
        if not required.issubset(data.files):
            raise ValueError('required fields missing: '+str(required-set(data.files)))
        video = _images(data)
        tracks = np.asarray(data['tracks_XYZ'], float)
        visible = np.asarray(data['visibility'], bool)
        K = _intrinsics(data['fx_fy_cx_cy'])
        if tracks.shape[:2] != visible.shape or len(video) != len(tracks):
            raise ValueError('RGB/tracks/visibility frame mismatch')
        if domain == 'adt':
            if 'queries_xyt' not in data:
                raise ValueError('required fields missing: queries_xyt')
            queries = np.asarray(data['queries_xyt'], float)[:, [2, 0, 1]]
            selected = np.arange(len(queries))
            frame_ids = np.arange(len(video))
            coordinate = 'camera'
        elif domain in {'po', 'dr'}:
            if 'extrinsics_w2c' not in data:
                raise ValueError('required fields missing: extrinsics_w2c')
            # ARROW configs/eval/datasets/worldtrack.py: max_frames=64; stride=1.
            frame_ids = np.asarray(list(range(64)) if frame_indices is None else frame_indices, int)
            if len(frame_ids) != 64 or len(set(frame_ids.tolist())) != 64 or min(frame_ids) < 0 or max(frame_ids) >= len(video):
                raise ValueError('WorldTrack requires 64 distinct valid source frame indices')
            video, tracks, visible = video[frame_ids], tracks[frame_ids], visible[frame_ids]
            w2c = np.asarray(data['extrinsics_w2c'], float)[frame_ids]
            # Release tracks are target-camera-local, not world positions. Match
            # ARROW preprocess/worldtrack.py then WorldTrackTask.prepare.
            c2w = np.linalg.inv(w2c)
            world = transform_points(tracks, c2w).astype(np.float32)
            tracks = transform_points(world, np.broadcast_to(np.linalg.inv(c2w[0]).astype(np.float32), (len(tracks), 4, 4)))
            initial = tracks[0]
            projection = initial @ K.T
            xy = projection[:, :2] / np.maximum(projection[:, 2:], 1e-6)
            h, w = video.shape[1:3]
            keep = visible[0] & np.isfinite(xy).all(-1) & (xy[:, 0] >= -.5) & (xy[:, 0] <= w-.5) & (xy[:, 1] >= -.5) & (xy[:, 1] <= h-.5)
            selected = np.flatnonzero(keep)
            queries = np.column_stack([np.zeros(len(selected)), xy[selected]])
            tracks, visible = tracks[:, selected], visible[:, selected]
            coordinate = 'camera0'
        else:
            if 'queries_txy' not in data or 'coordinate_frame' not in data:
                raise ValueError('SynthVerse canonical fields required: queries_txy, coordinate_frame')
            queries = np.asarray(data['queries_txy'], float)
            coordinate = str(data['coordinate_frame'])
            # Freeze a uniform trajectory subset independent of model outcomes.
            selected = np.sort(np.random.default_rng(0).choice(len(queries), min(512, len(queries)), replace=False))
            queries, tracks, visible = queries[selected], tracks[:, selected], visible[:, selected]
            frame_ids = np.arange(len(video))
    sample = SequenceInput(video, queries, frame_ids, selected,
        {'dataset': domain, 'sequence': path.stem, 'target_coordinate_frame': coordinate, 'kind': 'unverified'})
    reference={}
    if domain=='adt':
        sidecar=path.parent/'_reference'/path.name
        if sidecar.is_file():
            with np.load(sidecar,allow_pickle=False) as data:
                reference={name:data[name] for name in ('camera0_from_camera','timestamps_ns')}
            if len(reference['timestamps_ns'])!=len(video):raise ValueError('ADT GT reference does not align with RGB frames')
    gt = GroundTruth(tracks, visible, K, metadata={**reference,'coordinate_frame': coordinate,
        'units': 'relative' if domain=='po' else ('meters' if domain=='dr' else 'dataset_native'), 'source': str(path),
        'release_subset':path.parent.name})
    return sample, gt


def inspect_file(domain, path, **kwargs):
    try:
        sample, gt = load_sample(domain, path, **kwargs)
        return {'status': 'ready', 'path': str(path), 'frames': len(sample.video), 'queries': len(sample.queries)}
    except (ValueError, OSError, KeyError, IndexError) as error:
        return {'status': 'dataset_not_ready', 'path': str(path), 'reason': str(error)}


def domain_files(settings, domain):
    options = settings.dataset_options.get(domain, {})
    default = {'adt': 'raw/test/tapvid3d/adt/minival', 'po': 'raw/test/worldtrack/po_mini',
               'dr': 'raw/test/worldtrack/ds_mini'}.get(domain, 'raw/test/synthverse/'+domain)
    root = Path(options.get('path', settings.resource_root/default))
    files = sorted(root.glob('*.npz'))
    if domain in {'interaction', 'objects', 'embodied'}:
        files = sorted(root.rglob('*.npz'))
        files += sorted(p for p in root.rglob('*.npy') if p.stem==p.parent.name and (p.parent/'frames').is_dir())
    return files


def dataset_status(settings, domain):
    files = domain_files(settings, domain)
    expected = 50 if domain in {'adt', 'po', 'dr'} else None
    if not files:
        return {'domain': domain, 'status': 'dataset_not_ready', 'found': 0, 'expected': expected,
                'reason': 'No prepared RGB NPZ files (archives and tmp annotations are not inputs)'}
    if domain in {'interaction','objects','embodied'}:
        from .prepare import resources
        import json
        from pathlib import PurePosixPath
        archives=[r for r in resources(settings,['test_sv']) if PurePosixPath(r['filename']).parts[0]==domain]
        if not archives:return {'domain':domain,'status':'dataset_not_ready','found':len(files),'expected':expected,'reason':'no pinned public-test archive definition'}
        for row in archives:
            stem=PurePosixPath(row['filename']).name.removesuffix('.tar.gz').removesuffix('.tar')
            marker=settings.resource_root/'raw/test/synthverse'/domain/stem/'.complete.json'
            if not marker.is_file():return {'domain':domain,'status':'dataset_not_ready','found':len(files),'expected':expected,'reason':'source archive extraction is incomplete: '+row['filename']}
            state=json.loads(marker.read_text())
            if state.get('revision')!=row['revision'] or state.get('sha256')!=row['sha256']:
                return {'domain':domain,'status':'dataset_not_ready','found':len(files),'expected':expected,'reason':'source archive version mismatch: '+row['filename']}
    options = settings.dataset_options.get(domain, {})
    probe = inspect_file(domain, files[0], frame_indices=options.get('frame_indices'))
    status = probe['status']
    if expected is not None and len(files) != expected:
        status = 'dataset_not_ready'
    return {'domain': domain, 'status': status, 'found': len(files), 'expected': expected, 'probe': probe,
            'readiness_scope': 'discovery+one-file probe; full validation occurs before each task'}
