"""4RC core dense path without 30-frame demo sampling, Sim3 scoring or OOM fallback."""
import numpy as np
from .base import Adapter, Blocked, cpu_numpy, parameters
from ...contracts import Prediction
from ...geometry import sample_dense, transform_points


def convert_arc_output(predictions,xy,target):
    dense=np.concatenate([cpu_numpy(pred['track']) for pred in predictions],axis=0)
    poses=np.stack([cpu_numpy(pred['extrinsic']).reshape(4,4) for pred in predictions])
    world=sample_dense(dense,xy)
    transforms=np.linalg.inv(poses) if target=='camera' else np.broadcast_to(np.linalg.inv(poses[0]),poses.shape)
    return transform_points(world,transforms)


class ArcAdapter(Adapter):
    def load(self):
        from arc.models.arc import Arc
        import torch
        from .base import load_local_safetensors,construct_empty
        # Arc's drop-path setup calls Tensor.item(), so a global meta-device
        # context is invalid. Only parameter registration is made empty.
        self.model=construct_empty(Arc)
        self.model.load_state_dict(load_local_safetensors(self.context.weight('4RC/model.safetensors')),strict=True,assign=True)
        self.model=self.model.to(self.context.device).eval()
        self.parameter_count=parameters(self.model)

    def predict(self,sample):
        import torch
        import torch.nn.functional as F
        from arc.dust3r.utils.image import ImgNorm
        from PIL import Image
        t,h,w,_=sample.video.shape
        patch=int(self.model.PATCH_SIZE)
        tracks=np.empty((t,len(sample.queries),3)); target=sample.metadata.get('target_coordinate_frame','camera0')
        for qtime in np.unique(sample.queries[:,0]).astype(int):
            ids=np.flatnonzero(sample.queries[:,0]==qtime)
            views=[]
            for index,image in enumerate(sample.video):
                tensor=ImgNorm(Image.fromarray(image)).unsqueeze(0)
                tensor=F.pad(tensor,(0,(-w)%patch,0,(-h)%patch),mode='replicate').to(self.context.device)
                views.append({'img':tensor,'true_shape':np.array([tensor.shape[-2:]],dtype=np.int32),
                    'idx':index,'instance':str(index),'track_query_idx':torch.tensor([qtime],dtype=torch.long,device=self.context.device)})
            with torch.inference_mode():output=self.model(views,inference_track=True)
            predictions=output['preds'] if isinstance(output,dict) else output
            # Arc._postprocess_output adds world_points[q] to track offsets and
            # exports predicted C2W as extrinsic. No GT Sim3 is needed here.
            tracks[:,ids]=convert_arc_output(predictions,sample.queries[ids,1:],target)
        return self.checked(sample,Prediction(tracks,None,target,{'native_padding':[(-h)%patch,(-w)%patch],
            'no_frame_subsampling':True,'no_oom_resolution_fallback':True,'visibility':'not_available'}))
