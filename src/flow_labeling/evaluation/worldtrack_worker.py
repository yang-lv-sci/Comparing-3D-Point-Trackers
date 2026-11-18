"""Torch-only scoring process. This process is allowed GT, inference workers are not."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import types
import numpy as np
import torch


def main():
    source=Path(sys.argv[1]);pkg=types.ModuleType('_flow_labeling_official_arrow_metrics');pkg.__path__=[str(source.parent)]
    sys.modules[pkg.__name__]=pkg
    spec=importlib.util.spec_from_file_location(pkg.__name__+'.tracking',source)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    with np.load(sys.argv[2],allow_pickle=False) as data:
        gt=torch.from_numpy(data['gt']).permute(1,0,2).double()
        pred=torch.from_numpy(data['pred']).permute(1,0,2).double()
    if not torch.isfinite(pred).all():raise ValueError('missing predictions may not be removed')
    metrics=module.median_scaled_trajectory_metrics(gt,pred,(.1,.3,.5,1.))
    result={'apd3d':metrics['APD']*100,'epe3d':metrics['EPE'],'scale':float(module.median_norm_scale(gt,pred)),
            'n_samples':int(torch.isfinite(gt).all(-1).sum()),'protocol':'arrow_worldtrack_median',
            'metric_source':str(source),'metric_sha256':hashlib.sha256(source.read_bytes()).hexdigest()}
    Path(sys.argv[3]).write_text(json.dumps(result,allow_nan=False))


if __name__=='__main__':main()
