"""Launch the pinned MegaSaM camera script with bounded native correlation calls."""
from pathlib import Path
import runpy
import sys


INDEX_LIMIT=(1<<31)-1
CUDA_GRID_Z_LIMIT=65535


def bounded_corr_index_forward(native,volume,coords,radius,*,index_limit=INDEX_LIMIT):
    # CUDA blockIdx.z indexes a single graph edge. No kernel reduction or
    # interpolation crosses this axis, so slicing preserves the exact values.
    edges=volume.shape[0]
    if edges==0:
        return native(volume,coords,radius)
    output_elements=(2*radius+1)**2*volume.shape[1]*volume.shape[2]
    elements_per_edge=max(volume.numel()//edges,coords.numel()//edges,output_elements)
    batch_size=min(CUDA_GRID_Z_LIMIT,index_limit//elements_per_edge)
    if batch_size<1:
        raise ValueError('one MegaSaM correlation edge exceeds the native CUDA index limit')
    if edges<=batch_size:
        return native(volume,coords,radius)

    import torch
    batches=[]
    for start in range(0,edges,batch_size):
        stop=start+batch_size
        (corr,)=native(volume[start:stop],coords[start:stop],radius)
        batches.append(corr)
    return [torch.cat(batches,dim=0)]


def main():
    script=Path(sys.argv[1]).resolve()
    sys.argv=[str(script),*sys.argv[2:]]
    sys.path[0]=str(script.parent)
    # Only this explicitly launched offline child wraps the forward binding.
    # The pinned checkout, CUDA binary, camera graph and backward op stay untouched.
    import torch  # Load libtorch before the extension.
    import droid_backends
    native=droid_backends.corr_index_forward
    logged=False

    def forward(volume,coords,radius):
        nonlocal logged
        if volume.numel()>INDEX_LIMIT and not logged:
            print(f'MegaSaM correlation split: shape={tuple(volume.shape)} elements={volume.numel()}',flush=True)
            logged=True
        return bounded_corr_index_forward(native,volume,coords,radius)

    droid_backends.corr_index_forward=forward
    try:
        runpy.run_path(str(script),run_name='__main__')
    finally:
        droid_backends.corr_index_forward=native


if __name__=='__main__':
    main()
