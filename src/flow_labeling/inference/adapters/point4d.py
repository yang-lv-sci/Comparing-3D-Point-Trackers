"""Point4D official long-track API, including predicted geometry for camera outputs."""
from contextlib import contextmanager
from hashlib import sha256
import inspect
from pathlib import Path
from threading import RLock

import numpy as np
from .base import Adapter, Blocked, parameters
from ...contracts import Prediction
from ...geometry import transform_points, align_predicted_anchor


_POINT4D_GEOMETRY_SHA256 = 'aa1c4a54f65960920c0cfe61ebcf9833c89f36fea32f265441ab46188a815c84'
_UNPROJECTION_BINDING_LOCK = RLock()


@contextmanager
def _preserve_unprojection_query_axis(longtrack):
    """Keep the N=1 point axis in the locked Point4D grid-sample helper."""
    with _UNPROJECTION_BINDING_LOCK:
        bindings = inspect.unwrap(longtrack).__globals__
        native = bindings.get('unproject_uv')
        filename = inspect.getsourcefile(native) if inspect.isfunction(native) else None
        if filename is None or sha256(Path(filename).read_bytes()).hexdigest() != _POINT4D_GEOMETRY_SHA256:
            raise Blocked('source_unverified', 'Point4D unprojection source differs from the verified revision')
        text, first_line = inspect.getsourcelines(native)
        source = ''.join(text)
        old = 'align_corners=True).squeeze().cpu().numpy()'
        if source.count(old) != 1:
            raise Blocked('source_unverified', 'Cannot uniquely locate Point4D query-axis conversion')
        fixed = source.replace(old, 'align_corners=True).reshape(-1).cpu().numpy()')
        local = {}
        exec(compile('\n' * (first_line-1) + fixed, filename, 'exec'), native.__globals__, local)
        bindings['unproject_uv'] = local['unproject_uv']
        try:
            yield
        finally:
            bindings['unproject_uv'] = native


class Point4DAdapter(Adapter):
    def load(self):
        import torch
        from point4d.loader import build_model
        from .base import construct_empty
        config=self.context.source/'configs/point4d_vitg_3door.yaml'
        self.model=construct_empty(lambda:build_model(str(config)))
        checkpoint=torch.load(self.context.weight('Point4D/point4d_final.pt'),map_location='cpu',weights_only=True)
        state=checkpoint.get('model',checkpoint.get('state_dict',checkpoint))
        if state and all(key.startswith('module.') for key in state):state={key[7:]:value for key,value in state.items()}
        missing,unexpected=self.model.load_state_dict(state,strict=False,assign=True)
        missing=[key for key in missing if not key.endswith(('_resnet_mean','_resnet_std'))]
        if missing or unexpected:raise Blocked('missing_weights','Point4D checkpoint architecture mismatch: '+str((missing,unexpected)))
        self.model=self.model.to(self.context.device).eval()
        self.parameter_count=parameters(self.model)

    def predict(self,sample):
        from point4d.inference.longtrack import track_long_video, LongTrackConfig
        with _preserve_unprojection_query_axis(track_long_video):
            return self._predict_longtrack(sample, track_long_video, LongTrackConfig)

    def _predict_longtrack(self,sample,track_long_video,LongTrackConfig):
        t,h,w,_=sample.video.shape
        cfg=LongTrackConfig()
        if self.context.options.get('image_hw'):
            cfg.image_hw=tuple(self.context.options['image_hw'])
        # An anchored call has its own camera gauge. For arbitrary query times,
        # camera-local scoring can join forward/reverse branches without a GT fit.
        target=sample.metadata.get('target_coordinate_frame','camera0')
        tracks=np.empty((t,len(sample.queries),3))
        reference_geom=None
        if target=='camera0' and (sample.queries[:,0]>0).any():
            _,_,reference_geom=track_long_video(self.model,sample.video,np.array([[cfg.image_hw[1]/2,cfg.image_hw[0]/2]],np.float32),
                cfg=cfg,device=next(self.model.parameters()).device,return_geometry=True)
        for qtime in np.unique(sample.queries[:,0]).astype(int):
            ids=np.flatnonzero(sample.queries[:,0]==qtime)
            xy=sample.queries[ids,1:].copy()
            xy[:,0]=(xy[:,0]+.5)*cfg.image_hw[1]/w-.5
            xy[:,1]=(xy[:,1]+.5)*cfg.image_hw[0]/h-.5
            for indices in (np.arange(qtime,t),np.arange(qtime,-1,-1)):
                if len(indices)==1 and qtime==0:continue
                trajectory,confidence,geom=track_long_video(self.model,sample.video[indices],xy,cfg=cfg,
                    device=next(self.model.parameters()).device,query_xyz=None,return_geometry=True)
                if target=='camera':
                    poses=np.tile(np.eye(4),(len(indices),1,1))
                    poses[:,:3,:3]=geom['cam_R']; poses[:,:3,3]=geom['cam_t']
                    trajectory=transform_points(trajectory,np.linalg.inv(poses))
                elif reference_geom is not None:
                    anchor_pose=np.eye(4);anchor_pose[:3,:3]=reference_geom['cam_R'][qtime];anchor_pose[:3,3]=reference_geom['cam_t'][qtime]
                    trajectory=align_predicted_anchor(trajectory,reference_geom['points'][qtime],geom['points'][0],anchor_pose)
                tracks[indices[:,None],ids[None,:]]=trajectory
        return self.checked(sample,Prediction(tracks,None,target,{'native_image_hw':list(cfg.image_hw),
            'native_continuation':'overlap predicted Sim3; no GT fit','visibility':'not_available_confidence_is_not_visibility'}))
