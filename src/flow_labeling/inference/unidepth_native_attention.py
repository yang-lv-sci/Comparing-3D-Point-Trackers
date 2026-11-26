"""Launch the pinned UniDepth demo using its own PyTorch attention fallback."""
import hashlib
from pathlib import Path
import runpy
import sys

ATTENTION_SHA256 = '81812ca08c1b393b65235ce55625af4388e9bac9d865386552ef5a25b8f46bbc'


def main():
    script = Path(sys.argv[1]).resolve(strict=True)
    if script.name != 'demo_mega-sam.py' or script.parent.name != 'scripts':
        raise ValueError('expected pinned UniDepth MegaSaM demo entry')
    expected = script.parent.parent / 'unidepth/models/backbones/metadinov2/attention.py'
    if hashlib.sha256(expected.read_bytes()).hexdigest() != ATTENTION_SHA256:
        raise ValueError('unexpected pinned UniDepth DINOv2 attention source')
    from unidepth.models.backbones.metadinov2 import attention
    if Path(attention.__file__).resolve(strict=True) != expected:
        raise ValueError('UniDepth attention imported outside the pinned source')
    attention.XFORMERS_AVAILABLE = False
    print('UniDepth: pinned native torch attention enabled', flush=True)
    sys.argv = [str(script), *sys.argv[2:]]
    runpy.run_path(str(script), run_name='__main__')


if __name__ == '__main__':
    main()
