"""SpatialTrackerV2 RGB front-end + native offline core, preserving query identity."""
import numpy as np
from .base import Adapter,cpu_numpy,parameters,sequential_safetensors
from ...contracts import Prediction
from ...geometry import transform_points,merge_query_directions


def unpack_front_geometry(geometry,frames):
    points=cpu_numpy(geometry['points_map'])
    if points.ndim==5 and points.shape[0]==1:points=points[0]
    if points.ndim!=4 or points.shape[0]!=frames or points.shape[-1]!=3:
        raise ValueError('unexpected VGGT points_map time/batch shape: '+str(points.shape))
    depth=points[...,2]
    K=cpu_numpy(geometry['intrs']);poses=cpu_numpy(geometry['poses_pred'])
    if K.ndim==4 and K.shape[0]==1:K=K[0]
    if poses.ndim==4 and poses.shape[0]==1:poses=poses[0]
    uncertainty=cpu_numpy(geometry['unc_metric'])
    if uncertainty.shape==(1,*depth.shape,1):uncertainty=uncertainty[0,...,0]
    elif uncertainty.shape==(*depth.shape,1):uncertainty=uncertainty[...,0]
    elif uncertainty.shape==(1,*depth.shape):uncertainty=uncertainty[0]
    if K.shape!=(frames,3,3) or poses.shape!=(frames,4,4) or uncertainty.shape!=depth.shape:
        raise ValueError('VGGT depth/K/pose/uncertainty frame coverage mismatch')
    return depth,K,poses,uncertainty>.5


def invoke_native_tracker(tracker,video,depth,K,poses,uncertainty,queries):
    import torch
    arguments=dict(depth=torch.as_tensor(depth.copy(),dtype=torch.float32),intrs=torch.as_tensor(K.copy(),dtype=torch.float32),
        extrs=torch.as_tensor(poses.copy(),dtype=torch.float32),queries=queries,full_point=False,iters_track=4,
        query_no_BA=True,fixed_cam=False,stage=1,support_frame=len(video)-1,replace_ratio=0.)
    if len(video)<=tracker.S_wind:
        # Pinned Predictor.forward has ret assigned only for T>S_wind, whereas
        # SpaTrack2.forward_stream explicitly implements T<window_len.
        return tracker.spatrack.forward_stream(video,queries,T_org=len(video),depth=arguments['depth'],
            intrs=arguments['intrs'],extrs=arguments['extrs'],unc_metric_in=torch.as_tensor(uncertainty.copy(),dtype=torch.float32),
            window_len=tracker.S_wind,overlap_len=tracker.overlap,full_point=False,iters_track=4,
            query_no_BA=True,fixed_cam=False,stage=1,support_frame=len(video)-1,replace_ratio=0.)
    return tracker.forward(video,**arguments,unc_metric=uncertainty,fps=1)


class SpaTrackerAdapter(Adapter):
    def load(self):
        from models.SpaTrackV2.models.vggt4track.models.vggt_moe import VGGT4Track
        from models.SpaTrackV2.models.predictor import Predictor
        with sequential_safetensors():
            self.front=VGGT4Track.from_pretrained(str(self.context.weight('SpatialTrackerV2_Front')),local_files_only=True).eval().to(self.context.device)
            self.tracker=Predictor.from_pretrained(str(self.context.weight('SpatialTrackerV2_Offline')),local_files_only=True)
        self.tracker.eval();self.tracker.to(self.context.device)
        self.parameter_count=parameters(self.front,self.tracker.spatrack)

    def predict(self,sample):
        import torch
        from models.SpaTrackV2.models.vggt4track.utils.load_fn import preprocess_image
        video=torch.from_numpy(sample.video.copy()).permute(0,3,1,2).float()
        old_h,old_w=sample.video.shape[1:3]
        video=preprocess_image(video,target_size=self.context.options.get('front_size',518),keep_ratio=False)
        h,w=video.shape[-2:]
        queries=sample.queries.copy();queries[:,1]=(queries[:,1]+.5)*w/old_w-.5;queries[:,2]=(queries[:,2]+.5)*h/old_h-.5
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            geometry=self.front(video[None].to(self.context.device)/255)
        depth,K,poses,uncertainty=unpack_front_geometry(geometry,len(sample.video))
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            output=invoke_native_tracker(self.tracker,video,depth,K,poses,uncertainty,queries)
        t,n=len(sample.video),len(queries)
        c2w=cpu_numpy(output[0])[:t];camera=cpu_numpy(output[4])[:t,:n,:3]
        visible=cpu_numpy(output[6])[:t,:n].reshape(t,n)
        if (queries[:,0]>0).any():
            reverse_queries=queries.copy();reverse_queries[:,0]=t-1-queries[:,0]
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                backward=invoke_native_tracker(self.tracker,video.flip(0),depth[::-1].copy(),K[::-1].copy(),
                    poses[::-1].copy(),uncertainty[::-1].copy(),reverse_queries)
            camera=merge_query_directions(camera,cpu_numpy(backward[4])[:t,:n,:3],queries)
            visible=merge_query_directions(visible,cpu_numpy(backward[6])[:t,:n].reshape(t,n),queries)
        target=sample.metadata.get('target_coordinate_frame','camera0')
        tracks=camera if target=='camera' else transform_points(camera,np.linalg.inv(c2w[0])@c2w)
        return self.checked(sample,Prediction(tracks,visible>.5,target,
            {'internal_hw':[h,w],'tail_padding':'native wrapper only for long windows','query_replacement_ratio':0.,'camera_to_world':c2w.tolist()}))
