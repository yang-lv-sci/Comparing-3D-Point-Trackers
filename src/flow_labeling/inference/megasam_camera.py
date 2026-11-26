"""Launch the pinned MegaSaM camera script with bounded correlation and BA scratch."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import runpy
import sys


INDEX_LIMIT=(1<<31)-1
CUDA_GRID_Z_LIMIT=65535


def release_unused_upsample_buffer(video, *, upsample):
    """Release the high-resolution buffer only when the native writer is disabled."""
    if not upsample:
        video.disps_up = None


def bounded_camera_args(args):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--datapath', required=True, type=Path)
    options, _ = parser.parse_known_args(args)
    # Match test_demo's input enumeration. track_final may append the last
    # frame again; PoseTrajectoryFiller needs 16 additional temporary slots.
    frames = sum(1 for pattern in ('*.jpg', '*.png') for _ in options.datapath.glob(pattern))
    if not frames:
        raise ValueError(f'MegaSaM camera datapath has no RGB frames: {options.datapath}')
    return [*args, '--buffer', str(frames + 1 + 16)]


def fill_camera_frames(video, timestamps, images, intrinsics, poses, batches, *,
                       device, depths=None, masks=None):
    """Copy first-pass feature batches to their original full-BA frame slots."""
    import torch
    count = len(timestamps)
    if count == 0 or sum(len(batch) for batch in batches) != count:
        raise ValueError('MegaSaM first-pass features do not cover all frames')
    video.counter.value = count
    start = 0
    while batches:
        features = batches.popleft()
        stop = start + len(features)
        interval = slice(start, stop)
        video[interval] = (
            torch.as_tensor(timestamps[interval], device=device),
            torch.stack(images[interval], dim=0)[:, 0], poses[interval], 1,
            torch.stack(depths[interval], dim=0) if depths is not None else None,
            torch.stack(intrinsics[interval], dim=0) / 8.0,
            torch.stack(masks[interval], dim=0) if masks is not None else None,
            features.to(device),
        )
        start = stop


def reuse_trajectory_features(call):
    """During the pinned trajectory fill, save the ordered fnet batches on CPU."""
    from collections import deque
    from functools import wraps

    @wraps(call)
    def wrapped(filler, stream):
        if filler.fnet.training or filler.fnet.norm_fn != 'instance':
            raise ValueError('unexpected MegaSaM feature encoder for full-frame fill')
        batches = deque()

        def capture(_module, _args, output):
            # The native first pass calls fnet once for each consecutive frame
            # batch. Host storage avoids keeping any more CUDA activations alive.
            batches.append(output.detach().cpu())

        hook = filler.fnet.register_forward_hook(capture)
        filler._flow_labeling_feature_batches = batches
        try:
            return call(filler, stream)
        finally:
            hook.remove()
            del filler._flow_labeling_feature_batches

    return wrapped


def _fill_full(filler, tstamps, images, intrinsics, Gs, depths=None, masks=None):
    from time import monotonic
    import torch
    start = monotonic()
    print(f'MegaSaM full-frame write start: reusing {len(tstamps)} first-pass features', flush=True)
    fill_camera_frames(filler.video, tstamps, images, intrinsics, Gs.data,
                       filler._flow_labeling_feature_batches, device=filler.device, depths=depths, masks=masks)
    if torch.device(filler.device).type == 'cuda':
        torch.cuda.synchronize(filler.device)
    print(f'MegaSaM full-frame write done: {monotonic() - start:.2f}s; next: global frame BA', flush=True)


def bounded_corr_index_forward(native,volume,coords,radius,*,index_limit=INDEX_LIMIT):
    # CUDA blockIdx.z indexes a single graph edge. No kernel reduction or
    # interpolation crosses this axis, so slicing preserves the exact values.
    edges=volume.shape[0]
    if edges==0:
        return native(volume,coords,radius)
    output_elements=(2*radius+1)**2*volume.shape[1]*volume.shape[2]
    elements_per_edge=max(volume.numel()//edges,coords.numel()//edges,output_elements)
    batch_size=min(CUDA_GRID_Z_LIMIT,index_limit//elements_per_edge)
    if batch_size<1:
        raise ValueError('one MegaSaM correlation edge exceeds the native CUDA index limit')
    if edges<=batch_size:
        return native(volume,coords,radius)

    import torch
    batches=[]
    for start in range(0,edges,batch_size):
        stop=start+batch_size
        (corr,)=native(volume[start:stop],coords[start:stop],radius)
        batches.append(corr)
    return [torch.cat(batches,dim=0)]


@contextmanager
def bounded_graph_storage(enabled):
    if not enabled:
        yield
        return
    import factor_graph as graph_module
    from droid_frontend import DroidFrontend
    from modules.corr import CorrBlock
    from trajectory_filler import PoseTrajectoryFiller

    # This child inherits only the pinned upstream PYTHONPATH. Load our
    # adjacent compatibility helpers without changing that search order.
    here = Path(__file__).parent
    make_cat = runpy.run_path(str(here/'trajectory_corr.py'))['make_cat']
    install_net = runpy.run_path(str(here/'megasam_net_storage.py'))['install']
    install_front = runpy.run_path(str(here/'megasam_paged_frontend.py'))['install_frontend']
    orig_net = install_net(graph_module.FactorGraph)
    orig_front = DroidFrontend.__call__
    orig_fill = PoseTrajectoryFiller._PoseTrajectoryFiller__fill
    orig_cat = CorrBlock.cat

    def fill(filler, *args, **kwargs):
        CorrBlock.cat = make_cat(orig_cat)
        try:
            return orig_fill(filler, *args, **kwargs)
        finally:
            CorrBlock.cat = orig_cat

    try:
        install_front(DroidFrontend, graph_module, CorrBlock)
        PoseTrajectoryFiller._PoseTrajectoryFiller__fill = fill
        yield
    finally:
        for name, method in orig_net.items():
            setattr(graph_module.FactorGraph, name, method)
        DroidFrontend.__call__ = orig_front
        PoseTrajectoryFiller._PoseTrajectoryFiller__fill = orig_fill


def main():
    # Preserve native BA progress lines even when the outer worker times out
    # with stdout redirected to a file.
    sys.stdout.reconfigure(line_buffering=True)
    script=Path(sys.argv[1]).resolve()
    args=sys.argv[2:]
    bounded='--flow-labeling-bounded-geometry' in args
    if bounded:
        args.remove('--flow-labeling-bounded-geometry')
    sys.argv = [str(script), *bounded_camera_args(args)]
    print(f'MegaSaM GPU frame buffer: {sys.argv[-1]} slots', flush=True)
    sys.path[0]=str(script.parent)
    # Match test_demo.py's import path before loading its pinned DepthVideo.
    sys.path.append(str(script.parent.parent / 'base' / 'droid_slam'))
    import torch  # Load libtorch before the extension.
    import droid_backends
    from depth_video import DepthVideo
    from trajectory_filler import PoseTrajectoryFiller

    native_full_fill = PoseTrajectoryFiller._PoseTrajectoryFiller__fill_full
    native_trajectory_call = PoseTrajectoryFiller.__call__
    PoseTrajectoryFiller._PoseTrajectoryFiller__fill_full = _fill_full
    PoseTrajectoryFiller.__call__ = reuse_trajectory_features(native_trajectory_call)

    flags = argparse.ArgumentParser(add_help=False)
    flags.add_argument('--upsample', action='store_true')
    upsample = flags.parse_known_args(sys.argv[1:])[0].upsample
    native_depth_video_init = DepthVideo.__init__

    def depth_video_init(video, *args, **kwargs):
        native_depth_video_init(video, *args, **kwargs)
        release_unused_upsample_buffer(video, upsample=upsample)

    native=droid_backends.corr_index_forward
    logged=False

    def forward(volume,coords,radius):
        nonlocal logged
        if volume.numel()>INDEX_LIMIT and not logged:
            print(f'MegaSaM correlation split: shape={tuple(volume.shape)} elements={volume.numel()}',flush=True)
            logged=True
        return bounded_corr_index_forward(native,volume,coords,radius)

    DepthVideo.__init__ = depth_video_init
    droid_backends.corr_index_forward=forward
    try:
        with bounded_graph_storage(bounded):
            runpy.run_path(str(script),run_name='__main__')
    finally:
        droid_backends.corr_index_forward=native
        DepthVideo.__init__ = native_depth_video_init
        PoseTrajectoryFiller._PoseTrajectoryFiller__fill_full = native_full_fill
        PoseTrajectoryFiller.__call__ = native_trajectory_call


if __name__=='__main__':
    main()
