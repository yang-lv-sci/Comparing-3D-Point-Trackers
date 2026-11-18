"""Reproduce the explicitly authorized user-cache CUDA build; never changes drivers.

Invoke with the TAPIP3D environment after reviewing source setup.py. Caller sets
CUDA_HOME, matching Torch/CUDA, MAX_JOBS and has the pinned full Eigen headers.
"""
import argparse
import os
from pathlib import Path
import runpy
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--arch',default='8.9')
    args=parser.parse_args()
    source=args.source.resolve();nvcc=Path(os.environ.get('CUDA_HOME',''))/'bin/nvcc'
    if not nvcc.is_file():raise RuntimeError('Set the authorized user-cache CUDA_HOME; no system CUDA will be installed')
    import torch.utils.cpp_extension as ext
    original=ext.CUDAExtension
    code=args.arch.replace('.','')
    def target_gpu(*a,**kw):
        flags=kw.get('extra_compile_args',{}).get('nvcc',[])
        kw.setdefault('extra_compile_args',{})['nvcc']=[f for f in flags if not f.startswith('-gencode=')]+[f'-gencode=arch=compute_{code},code=sm_{code}']
        return original(*a,**kw)
    ext.CUDAExtension=target_gpu
    previous=Path.cwd()
    try:
        for folder in ('third_party/pointops2','third_party/megasam/base'):
            os.chdir(source/folder)
            sys.argv=['setup.py','build_ext','--inplace']
            runpy.run_path('setup.py',run_name='__main__')
    finally:os.chdir(previous);ext.CUDAExtension=original


if __name__=='__main__':main()
