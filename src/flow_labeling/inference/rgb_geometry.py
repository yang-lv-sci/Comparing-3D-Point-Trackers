"""RGB-only MegaSaM orchestration using pinned upstream scripts and local assets.

No shell strings, GT inputs or upstream source edits. Outputs are temporary;
pretrained caches only contain symlinks to the already verified E-drive weights.
"""
import os
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from PIL import Image
from .adapters.base import Blocked,child_python_offline


def geometry_commands(context,work,resolution):
    source=context.source/'third_party/megasam'
    bounded=context.options.get('bounded_megasam', False)
    native_attention=context.options.get('unidepth_native_attention', False)
    if type(bounded) is not bool or type(native_attention) is not bool:
        raise ValueError('bounded_megasam and unidepth_native_attention must be booleans')
    scripts=Path(__file__).parent
    def command(script,args,pythonpath):
        return {'script':str(script),'args':args,'pythonpath':str(pythonpath),'cwd':str(work)}
    unidepth=source/'UniDepth/scripts/demo_mega-sam.py'
    unidepth_args=['--scene-name','test','--img-path','images/test','--outdir','UniDepth/outputs']
    if native_attention:
        unidepth,unidepth_args=scripts/'unidepth_native_attention.py',[str(unidepth),*unidepth_args]
    result=[
        command(source/'Depth-Anything/run_videos.py',['--encoder','vitl','--localhub','--load-from',str(context.weight('geometry/DepthAnythingV1/checkpoints/depth_anything_vitl14.pth')),
            '--img-path','images/test','--outdir','Depth-Anything/video_visualization/test'],source/'Depth-Anything'),
        command(unidepth,unidepth_args,source/'UniDepth')]
    mode=context.options.get('depth_model','dav1')
    depth_dir='Depth-Anything/video_visualization'
    if mode=='moge':
        result.append(command(source/'MoGe/run_videos.py',['--img-path','images/test','--outdir','MoGe/video_visualization/test','--fov_x',''],source/'MoGe'))
        depth_dir='MoGe/video_visualization'
    elif mode!='dav1':raise Blocked('protocol_unsupported','Audited geometry supports dav1 or moge only')
    camera_args=[str(source/'camera_tracking_scripts/test_demo.py')]
    if bounded:
        camera_args.append('--flow-labeling-bounded-geometry')
    cvd=source/'cvd_opt/cvd_opt.py'
    cvd_args=['--scene_name','test','--w_grad','2.0','--w_normal','5.0']+(['--freeze_shift'] if mode=='moge' else [])
    if bounded:
        cvd,cvd_args=scripts/'cvd_bounded.py',[str(cvd),*cvd_args]
    result.extend([
        command(scripts/'megasam_camera.py',[*camera_args,
            '--datapath=images/test','--weights='+str(context.weight('geometry/megasam_final.pth')),
            '--scene_name','test','--mono_depth_path','Depth-Anything/video_visualization','--metric_depth_path','UniDepth/outputs',
            '--disable_vis','--fov_x','','--depth_for_cvd',depth_dir,'--resolution',str(resolution)],source),
        command(source/'cvd_opt/preprocess_flow.py',['--datapath=images/test','--model='+str(context.weight('geometry/raft-things.pth')),
            '--scene_name','test','--mixed_precision','--resolution',str(resolution)],source),
        command(cvd,cvd_args,source)])
    return result


def _local_hf_cache(context):
    cache=Path(context.options.get('hf_cache',Path.home()/'.cache/flow_labeling/hf')).expanduser()
    resources=[('lpiccinelli/unidepth-v2-vitl14','7f1db1a68a7a8b65abcc43c1a16a12f745252db7',
                {'config.json':'geometry/UniDepthV2/config.json','model.safetensors':'geometry/UniDepthV2/model.safetensors'}),
               ('Ruicheng/moge-vitl','ad326bfb61facd6c52b5a825bc1e34d7c97d9672',{'model.pt':'geometry/MoGe/model.pt'})]
    for repo,revision,files in resources:
        base=cache/('models--'+repo.replace('/','--'));snapshot=base/'snapshots'/revision;snapshot.mkdir(parents=True,exist_ok=True)
        for name,relative in files.items():
            target=snapshot/name
            if not target.exists():target.symlink_to(context.weight(relative))
        refs=base/'refs';refs.mkdir(exist_ok=True)
        if not (refs/'main').exists():(refs/'main').write_text(revision)
    return cache


def estimate_rgb_geometry(context,video):
    import cv2
    dependency=Path(context.options.get('dinov2_source',Path.home()/'.cache/flow_labeling/dependencies/dinov2')).expanduser()
    if not (dependency/'hubconf.py').is_file():raise Blocked('environment_missing','Pinned local DINOv2 source required, not extra DINO weights')
    cache=_local_hf_cache(context)
    with tempfile.TemporaryDirectory(prefix='flow_labeling-rgb-geometry-') as temporary,child_python_offline() as launcher:
        work=Path(temporary);images=work/'images/test';images.mkdir(parents=True)
        hub=work/'torchhub';hub.mkdir();(hub/'facebookresearch_dinov2_main').symlink_to(dependency,target_is_directory=True)
        for index,rgb in enumerate(video):Image.fromarray(rgb).save(images/f'{index:08d}.jpg')
        from .runtime import offline_environment
        env=offline_environment(dict(os.environ,HF_HUB_CACHE=str(cache),FLOW_LABELING_DINOV2_SOURCE=str(dependency)))
        if str(context.device).startswith('cuda'):
            from .inference_cost import _cuda_gpu_identity
            _,gpu_uuid=_cuda_gpu_identity(context.device)
            # A child using logical cuda:0 then uses the same GPU as the parent.
            env['CUDA_VISIBLE_DEVICES']=gpu_uuid
        if context.options.get('unidepth_native_attention') is True:
            env.update(XFORMERS_DISABLED='1', XFORMERS_FORCE_DISABLE_TRITON='1',
                       XFORMERS_ENABLE_TRITON='0', WANDB_MODE='disabled')
        for step in geometry_commands(context,work,video.shape[1]*video.shape[2]):
            subprocess.run([str(launcher),step['script'],*step['args']],cwd=work,
                env={**env,'PYTHONPATH':os.pathsep.join([step['pythonpath'],
                    str(context.source/'third_party/megasam/base'),
                    str(context.source/'third_party/megasam/base/thirdparty/lietorch')])},check=True)
        result=work/'outputs_cvd/test_sgd_cvd_hr.npz'
        with np.load(result,allow_pickle=False) as data:
            depth=np.asarray(data['depths_raw'],np.float32);K=np.asarray(data['intrinsic'],np.float32);c2w=np.asarray(data['cam_c2w'],np.float32)
            old_h,old_w=data['images'].shape[1:3]
    h,w=video.shape[1:3]
    depth=np.stack([cv2.resize(frame,(w,h),interpolation=cv2.INTER_LINEAR) for frame in depth])
    K=K.copy();K[0,:]*=w/old_w;K[1,:]*=h/old_h
    return depth,np.broadcast_to(K,(len(video),3,3)).copy(),c2w
