"""Explicitly imported one-process offline guard; never installed as a startup hook.

Temporary inference launchers import this module before upstream child scripts.
No .pth, shell profile, system setting or durable interpreter hook is installed.
"""
import os
import socket

if os.environ.get('FLOW_LABELING_OFFLINE')=='1':
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['TRANSFORMERS_OFFLINE']='1'
    def _guard(original):
        def _denied(instance,*args,**kwargs):
            if instance.family==getattr(socket,'AF_UNIX',None):return original(instance,*args,**kwargs)
            raise RuntimeError('network forbidden in offline model environment; install local dependencies explicitly')
        return _denied
    socket.socket.connect=_guard(socket.socket.connect)
    socket.socket.connect_ex=_guard(socket.socket.connect_ex)
    # Native MegaSaM/MoGe's hub call constructs DINOv2 before loading its full
    # existing checkpoint. Redirect only that code load; never fetch another model.
    source=os.environ.get('FLOW_LABELING_DINOV2_SOURCE')
    if source:
        import torch
        original=torch.hub.load
        def _local_dino(repo,model,*args,**kwargs):
            if str(repo).startswith('facebookresearch/dinov2'):
                repo=source;kwargs['source']='local';kwargs['pretrained']=False
            return original(repo,model,*args,**kwargs)
        torch.hub.load=_local_dino
