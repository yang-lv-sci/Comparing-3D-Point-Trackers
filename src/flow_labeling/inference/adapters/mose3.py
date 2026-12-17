"""MoSE3 dense query-frame inference sampled at the benchmark's original points."""
import numpy as np
from .base import Adapter, cpu_numpy, parameters
from ...contracts import Prediction
from ...geometry import sample_dense, transform_points


class MoSE3Adapter(Adapter):
    def load(self):
        import json
        from ..memory_profile import expect_configured_allocator, install_native_memory
        expect_configured_allocator('mose3', self.context.options)
        from mose3.models.mose3 import MoSE3
        from .base import construct_empty,load_local_safetensors
        config=json.loads(self.context.weight('MoSE3/config.json').read_text())
        kwargs={key:config[key] for key in ('track_start_layer','rigidity_emb_dim') if key in config}
        self.model=construct_empty(lambda:MoSE3(**kwargs))
        self.model.load_state_dict(load_local_safetensors(self.context.weight('MoSE3/model.safetensors')),strict=True,assign=True)
        self.model=self.model.eval().to(self.context.device)
        self.memory_modules=install_native_memory('mose3',self.model,self.context.source,self.context.options)
        self.parameter_count=parameters(self.model)

    def predict(self,sample):
        import torch
        import torch.nn.functional as F
        t,h,w,_=sample.video.shape
        images=torch.from_numpy(sample.video.copy()).permute(0,3,1,2).float()/255
        pad_h,pad_w=(-h)%14,(-w)%14
        input_device='cpu' if getattr(self,'long_context_host_rgb',False) is True else self.context.device
        images=F.pad(images,(0,pad_w,0,pad_h),mode='replicate')[None].to(input_device)
        tracks=np.empty((t,len(sample.queries),3)); visible=np.empty((t,len(sample.queries)),bool)
        target=sample.metadata.get('target_coordinate_frame','camera0')
        camera=None
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            for query_frame in np.unique(sample.queries[:,0]).astype(int):
                ids=np.flatnonzero(sample.queries[:,0]==query_frame)
                result=self.model(images,query_frame_idx=int(query_frame))
                if getattr(self, 'capture_camera', False):
                    from ..mose3_camera_archive import geometry_payload
                    current=geometry_payload(result['track_focal'],result['camera_poses'],sample.frame_ids,(h+pad_h,w+pad_w),(h,w))
                    if camera is None:camera=current
                    elif any(not np.allclose(camera[k],current[k],rtol=1e-4,atol=1e-5) for k in ('focal_px','camera_to_model_world')):
                        raise ValueError('MoSE3 geometry differs across anchors')
                dense=cpu_numpy(result['tracks_local'])[0]
                sampled=sample_dense(dense,sample.queries[ids,1:])
                poses=cpu_numpy(result['camera_poses'])[0]
                if target=='camera0':sampled=transform_points(sampled,np.linalg.inv(poses[0])@poses)
                tracks[:,ids]=sampled
                logits=cpu_numpy(result['visibility_logits'])[0]
                visible[:,ids]=sample_dense(logits[...,None],sample.queries[ids,1:])[...,0]>0
                del result, dense, logits
        return self.checked(sample,Prediction(tracks,visible,target,{'query_frame_groups':len(np.unique(sample.queries[:,0])),
            **({'mose3_native_camera':camera} if camera is not None else {}),'native_padding':[pad_h,pad_w],'scale':'model_relative'}))
