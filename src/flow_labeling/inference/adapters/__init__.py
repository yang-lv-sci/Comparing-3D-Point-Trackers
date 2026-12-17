"""Lazy registry: model dependencies are imported only by their worker."""
from importlib import import_module

_REGISTRY = {'arrow': ('arrow', 'ArrowAdapter'), 'tapip3d': ('tapip3d', 'TapipAdapter'),
 'spatrackerv2': ('spatrackerv2', 'SpaTrackerAdapter'), 'track4world': ('track4world', 'Track4WorldAdapter'),
 '4rc': ('arc4', 'ArcAdapter'), 'point4d': ('point4d', 'Point4DAdapter'), 'mose3': ('mose3', 'MoSE3Adapter'),
 'pi4': ('pi4', 'Pi4Adapter')}


def adapter_class(name):
    if name not in _REGISTRY:
        raise ValueError('unknown model: '+name)
    module, cls = _REGISTRY[name]
    return getattr(import_module('.'+module, __name__), cls)
