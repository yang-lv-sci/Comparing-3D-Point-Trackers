"""Score archived predictions against the same actual inference input, without rerunning models."""
import json
from pathlib import Path
import numpy as np
from ..contracts import SequenceInput,Prediction
from ..storage import valid_prediction,inference_signature


def archived_prediction(current,status):
    folder=Path(status['prediction']).parent
    if not valid_prediction(folder,status['inference_signature']):raise ValueError('archived prediction hash or inference completion changed')
    request=json.loads((folder/'request.json').read_text())
    original=SequenceInput.load(request['input'])
    if not status.get('model_identity') or inference_signature(original,status['model_identity'])!=status['inference_signature']:
        raise ValueError('archived request/model does not match original inference identity')
    for name in ('video','queries','frame_ids','point_ids'):
        if not np.array_equal(getattr(original,name),getattr(current,name)):raise ValueError('archived prediction input differs: '+name)
    if original.metadata.get('target_coordinate_frame')!=current.metadata.get('target_coordinate_frame'):
        raise ValueError('archived prediction input coordinate reference differs')
    prediction=Prediction.load(folder/'prediction.npz')
    if prediction.tracks.shape[:2]!=(len(current.video),len(current.queries)):raise ValueError('archived prediction input coverage mismatch')
    return prediction
