"""ARROW public inference API at the version in models.lock; no CLI demo sampling."""
import numpy as np
from .base import Adapter, cpu_numpy, parameters, sequential_safetensors
from ...contracts import Prediction


def reshape_tracks(flat, visibility_logits, frames, points):
    tracks = np.asarray(flat).reshape(frames, points, 3)
    visible = np.asarray(visibility_logits).reshape(frames, points) > 0
    return tracks, visible


def prepare_observations(sample,max_side):
    import torch
    from PIL import Image
    from arrow.infer.dataloader import ObservationBatch
    from arrow.data.transforms import prepare_images
    info=[{'index':int(index)} for index in sample.frame_ids]
    images=prepare_images([Image.fromarray(frame) for frame in sample.video],info,max_side=max_side).unsqueeze(0)
    observations=ObservationBatch(images,info)
    times=torch.as_tensor(sample.queries[:,0],dtype=torch.long)
    xy=observations.transform_points(torch.as_tensor(sample.queries[:,1:],dtype=torch.float32),times)
    return observations,xy,times


class ArrowAdapter(Adapter):
    def load(self):
        from ..memory_profile import expect_configured_allocator
        expect_configured_allocator('arrow', self.context.options)
        from arrow import ARROW
        with sequential_safetensors():
            self.model = ARROW.from_pretrained(str(self.context.weight('ARROW')), device=self.context.device, local_files_only=True)
        self.parameter_count = parameters(self.model)

    def predict(self, sample):
        import torch
        from arrow.infer import infer
        side=self.context.options.get('max_side',504)
        if sample.metadata.get('kind')=='smoke':side=224
        elif sample.video.shape[1:3]==(448,448):side=448
        observations,xy,times=prepare_observations(sample,side)
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.context.device.startswith('cuda')):
            result, _ = infer(self.model, observations, tasks=('track',), xy=xy, source_frame=times,
                reference_frame='target' if sample.metadata.get('target_coordinate_frame')=='camera' else 0,
                skip_sky=False, decode_chunk_size=self.context.options.get('decode_chunk_size', 8192))
        tracks, visible = reshape_tracks(cpu_numpy(result.predictions.points)[0],
            cpu_numpy(result.predictions.visibility_logits)[0], len(sample.video), len(sample.queries))
        return self.checked(sample, Prediction(tracks, visible, 'camera' if sample.metadata.get('target_coordinate_frame')=='camera' else 'camera0', {'sky_filter': False,
            'scale': 'model_relative', 'query_order': 'target_major', 'native_max_side': side,
            'frame_preprocessing':observations.frame_info}))
