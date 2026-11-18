"""Run the exact pinned ARROW WorldTrack scorer in its separate Torch environment."""
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from ..inference.adapters.base import Blocked

ARROW_SHA='e0e1a76a1681bbdc88a9fa7f0231ffb68c261cc7'


def official_worldtrack(gt,pred,runtime_root=None):
    if np.asarray(gt).shape!=np.asarray(pred).shape or not np.isfinite(pred).all():
        raise ValueError('matching finite complete predictions required')
    root=Path(runtime_root or Path.home()/'.cache/flow_labeling')
    candidates=[root/'git_source/arrow/src/arrow/eval/metrics/tracking.py',
                root/'snapshots/arrow'/('arrow-'+ARROW_SHA)/'src/arrow/eval/metrics/tracking.py']
    source=next((p for p in candidates if p.is_file()),None)
    python=root/'envs/arrow/bin/python'
    if source is None or not python.is_file():raise Blocked('environment_missing','Official ARROW source and scoring environment required')
    from .identity import verify_scorer
    verify_scorer(source,'po')
    with tempfile.TemporaryDirectory(prefix='flow_labeling-score-') as temporary:
        temporary=Path(temporary)
        np.savez(temporary/'input.npz',gt=np.asarray(gt),pred=np.asarray(pred))
        process=subprocess.run([str(python),'-I',str(Path(__file__).with_name('worldtrack_worker.py')),
            str(source),str(temporary/'input.npz'),str(temporary/'result.json')],capture_output=True,text=True,timeout=180)
        if process.returncode or not (temporary/'result.json').exists():
            raise Blocked('environment_missing','official WorldTrack scorer failed: '+process.stderr[-2000:])
        return json.loads((temporary/'result.json').read_text())
