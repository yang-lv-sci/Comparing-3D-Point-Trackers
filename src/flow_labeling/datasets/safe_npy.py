"""Restricted NumPy dictionary reader, explicitly authorized for official SynthVerse.

Never delegates arbitrary globals to pickle.Unpickler. Execute conversion in a
separate `python -I` process; interchange output is plain numeric NPZ.
"""
import io
import pickle
from pathlib import Path
import sys
import numpy as np

MAX_BYTES = 512*1024*1024


class _NumericUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == 'numpy' and name in {'ndarray', 'dtype'}:
            return {'ndarray': np.ndarray, 'dtype': np.dtype}[name]
        if module in {'numpy.core.multiarray', 'numpy._core.multiarray'} and name in {'_reconstruct', 'scalar'}:
            import numpy._core.multiarray as multiarray
            return getattr(multiarray, name)
        if module in {'numpy.core.numeric', 'numpy._core.numeric'} and name == '_frombuffer':
            return _frombuffer
        raise ValueError('forbidden pickle global: '+module+'.'+name)

    def persistent_load(self, pid):
        raise ValueError('persistent pickle references are forbidden')


def _frombuffer(data, dtype, shape, order):
    dtype=np.dtype(dtype)
    if dtype.hasobject or dtype.kind not in 'biufc':
        raise ValueError('only bounded numeric buffers are allowed')
    return np.frombuffer(data,dtype=dtype).reshape(shape,order=order)


def _validate(value, depth=0, max_bytes=MAX_BYTES):
    if depth>20: raise ValueError('annotation nesting limit exceeded')
    if isinstance(value,np.ndarray):
        if value.dtype.hasobject or value.dtype.kind not in 'biufc' or value.nbytes>max_bytes:
            raise ValueError('annotation arrays must contain bounded numeric/bool values')
        return value
    if isinstance(value,dict):
        if not all(isinstance(k,str) for k in value):raise ValueError('string annotation keys required')
        return {k:_validate(v,depth+1,max_bytes) for k,v in value.items()}
    if isinstance(value,(tuple,list)):
        return type(value)(_validate(v,depth+1,max_bytes) for v in value)
    if isinstance(value,(str,int,float,bool,type(None),np.number)):
        return value
    raise ValueError('unsupported annotation object type: '+type(value).__name__)


def decode_numeric_pickle(payload,max_bytes=MAX_BYTES):
    if len(payload)>max_bytes:raise ValueError('annotation too large')
    value=_NumericUnpickler(io.BytesIO(payload)).load()
    # np.save(dict) wraps the dictionary in exactly one object scalar.
    if isinstance(value,np.ndarray) and value.shape==() and value.dtype.hasobject:
        value=value.item()
    if not isinstance(value,dict):raise ValueError('expected annotation dictionary')
    return _validate(value,max_bytes=max_bytes)


def load_numeric_dictionary(path,max_bytes=MAX_BYTES):
    with Path(path).open('rb') as handle:
        version=np.lib.format.read_magic(handle)
        reader=np.lib.format.read_array_header_1_0 if version==(1,0) else np.lib.format.read_array_header_2_0
        shape,fortran,dtype=reader(handle)
        if shape!=() or not dtype.hasobject:raise ValueError('expected dictionary object scalar NPY')
        payload=handle.read(max_bytes+1)
    return decode_numeric_pickle(payload,max_bytes=max_bytes)


if __name__=='__main__':
    values=load_numeric_dictionary(sys.argv[1],max_bytes=int(sys.argv[3]) if len(sys.argv)>3 else MAX_BYTES)
    if not all(isinstance(v,np.ndarray) for v in values.values()):
        raise ValueError('NPZ conversion requires numeric array fields only')
    np.savez(sys.argv[2],**values)
