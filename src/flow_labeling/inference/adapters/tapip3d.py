"""TAPIP3D tracker plus its native RGB-only MegaSaM geometry (no GT depth/poses)."""
import numpy as np
from .base import Adapter,cpu_numpy,parameters
from ...contracts import Prediction
from ...geometry import lift_queries,transform_points


def full_checkpoint_config(checkpoint_config):
    import copy
    model=copy.deepcopy(checkpoint_config['model'])
    if model['encoder']['name']!='cotracker_cnn':raise ValueError('Unverified TAPIP encoder architecture')
    model['encoder']['pretrained']=False
    return model


def native_tracker_hw(hw,stride,levels,k,trained_hw):
    import math
    def support(shape):return (shape[0]//stride//(2**(levels-1)))*(shape[1]//stride//(2**(levels-1)))
    if support(hw)>=k:return tuple(hw)
    target=tuple(int(x) for x in trained_hw)
    if support(target)>=k:return target
    target=tuple(int(math.ceil(x*math.sqrt(2)/stride)*stride) for x in target)
    if support(target)<k:raise ValueError('Published native geometry resolution cannot support required KNN size')
    return target


def pad_to_stride(video,stride):
    h,w=video.shape[1:3]
    return np.pad(video,((0,0),(0,(-h)%stride),(0,(-w)%stride),(0,0)),mode='edge')


class TapipAdapter(Adapter):
    def load(self):
        import torch,models
        # The full release already contains the CNN encoder. Skip only its
        # redundant CoTracker initializer, then strictly load every model key.
        checkpoint=torch.load(self.context.weight('TAPIP3D/tapip3d_final.pth'),map_location='cpu',weights_only=False)
        config=full_checkpoint_config(checkpoint['cfg'])
        self.model=models.from_config(config,image_size=checkpoint['cfg']['train_dataset']['resolution'])
        self.model.load_state_dict(checkpoint['weight'],strict=True)
        if hasattr(self.model,'eval_mode'):self.model.set_eval_mode('raw')
        self.model=self.model.eval().to(self.context.device)
        self.trained_hw=tuple(self.model.image_size)
        self.parameter_count=parameters(self.model)

    def predict(self,sample):
        import torch
        from utils.inference_utils import inference
        from ..rgb_geometry import estimate_rgb_geometry
        stride=int(self.model.encoder.stride)
        native_hw=native_tracker_hw(sample.video.shape[1:3],stride,int(self.model.corr_processor.corr_levels),
            int(self.model.corr_processor.k_neighbors),self.trained_hw)
        queries=sample.queries.copy()
        video=sample.video
        if native_hw!=sample.video.shape[1:3]:
            from PIL import Image
            old_h,old_w=video.shape[1:3]
            video=np.stack([np.asarray(Image.fromarray(frame).resize((native_hw[1],native_hw[0]),Image.Resampling.BICUBIC)) for frame in video])
            queries[:,1]=(queries[:,1]+.5)*native_hw[1]/old_w-.5;queries[:,2]=(queries[:,2]+.5)*native_hw[0]/old_h-.5
        video=pad_to_stride(video,stride)
        depth,K,c2w=estimate_rgb_geometry(self.context,video)
        xyz=lift_queries(queries,depth,K,c2w)
        device=self.context.device
        from ..tapip_tracking_memory import tracking_inference
        with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16), \
                tracking_inference(inference,video.shape,self.context.options) as track:
            tracks,visible=track(model=self.model,video=torch.from_numpy(video.copy()).permute(0,3,1,2).float().to(device)/255,
                depths=torch.as_tensor(depth,device=device),intrinsics=torch.as_tensor(K,device=device),
                extrinsics=torch.as_tensor(np.linalg.inv(c2w).copy(),device=device),query_point=torch.as_tensor(xyz,dtype=torch.float32,device=device),
                num_iters=self.context.options.get('num_iters',6),grid_size=self.context.options.get('support_grid_size',16))
        tracks=cpu_numpy(tracks).reshape(len(sample.video),len(sample.queries),3)
        visible=cpu_numpy(visible).reshape(len(sample.video),len(sample.queries)).astype(bool)
        target=sample.metadata.get('target_coordinate_frame','camera0')
        transforms=np.linalg.inv(c2w) if target=='camera' else np.broadcast_to(np.linalg.inv(c2w[0]),c2w.shape)
        tracks=transform_points(tracks,transforms)
        self.parameter_count=None
        return self.checked(sample,Prediction(tracks,visible,target,{'geometry':'RGB-only native MegaSaM scripts',
            'input_hw':list(video.shape[1:3]),'full_system_parameters':'not_measured; tracker-only number is not a system count'}))
