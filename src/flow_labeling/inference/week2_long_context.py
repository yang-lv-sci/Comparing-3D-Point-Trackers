"""Explicit two-model opt-in for an isolated, already leased Week2 worker."""
from functools import partial,wraps
from pathlib import Path
from .full_context_heads import AttentionLimits,attend_host_qkv


_GIB=2**30
_PROJECT_ROWS=4096


def attach_loaded_model(name,adapter,*,leases,policy):
    """Bind source-checked stages after the exact prior host-input profiles.

    No automatic device discovery/use, no case selection and no scoring.
    The isolated worker must verify its ordered device team and hold each
    corresponding UUID lease before binding these routes.
    """
    if name not in ('4rc','mose3'):raise ValueError('only 4RC and MoSE3 use this full-context route')
    if not leases or not policy:raise ValueError('explicit leased devices and approved policy required')
    prior=getattr(adapter,'memory_modules',{})
    if name=='4rc':
        if prior.get('staged_rgb_input')!=1:raise ValueError('4RC requires pinned host-view preprocessing')
        attend=partial(attend_host_qkv,limits=AttentionLimits(65536,2,64*_GIB,3*_GIB),
                       cuda_leases=tuple(leases),cuda_policy=dict(policy),cuda_backend='efficient')
        return _install_arc(adapter,attend)
    if prior.get('tiled_frame_encoders')!=1 or prior.get('staged_geometry_decoder')!=1:
        raise ValueError('MoSE3 requires the pinned host-output frame encoder')
    attend=partial(attend_host_qkv,limits=AttentionLimits(2048,1,64*_GIB,2*_GIB),
                   cuda_leases=tuple(leases),cuda_policy=dict(policy),cuda_backend='flash')
    return _install_mose3(adapter,attend)


def _install_arc(adapter,attend):
    from .arc4_backbone_export import bind_arc4_level_builder
    from .arc4_host_route import install_arc4_host_route

    source=adapter.context.source; model=adapter.model; owner=next(model.parameters()).device
    build=bind_arc4_level_builder(model,source,attend,device=owner,token_views=4,local_views=1,
              project_rows=_PROJECT_ROWS,max_attention_bytes=64*_GIB,max_export_bytes=112*_GIB)
    return {'native_arc_host_output_scopes':install_arc4_host_route(model,source,build,device=owner,
                 rgb_frames_per_tile=4,max_rgb_bytes=8*_GIB,frames_per_tile=2,min_views=5,max_output_bytes=48*_GIB)}


def _install_mose3(adapter,attend):
    import torch
    from .context_blocks_v4 import require_global_blocks
    from .mose3_host_decode import decode_host_sequences,temporal_head_from_host
    from .mose3_host_heads import _MODEL,_HEADS,bound,install_mose3_host_heads,pinned_sources
    from .mose3_host_input import install_mose3_host_input
    from .mose3_joint_context import _POSITION,bounded_tracking_block,require_tracking_blocks
    from .native_context_block import bounded_native_block

    source=Path(adapter.context.source).resolve(strict=True); net=adapter.model; root=pinned_sources(source)
    dev=torch.device(adapter.context.device)
    if (net.training or dev.type!='cuda' or dev.index not in (0,None)):
        raise ValueError('long MoSE3 requires the verified CUDA owner as logical device zero')
    dev=torch.device('cuda:0')
    decode=bound(net,'_decode','MoSE3._decode',root/_MODEL)
    require_global_blocks(net.base.decoder[1::2],root/'mose3/models/layers','mose3')
    count=require_tracking_blocks(net.tracking_blocks,source)
    decoder=net.track_decoder
    bound(decoder,'forward','TemporalTrackingDecoder.forward',root/_HEADS)
    layer_source=root/'mose3/models/layers'
    for block in decoder.blocks:
        bound(block,'forward','AdaLNBlockRope.forward',layer_source/'block.py')
        bound(block.attn,'forward','FlashAttentionRope.forward',layer_source/'attention.py')
    for block in (*net.base.decoder[1::2],*decoder.blocks[1::2]):
        if block.attn.rope is not None:
            for name in ('get_cos_sin','apply_rope1d'):
                bound(block.attn.rope,name,f'RoPE2D.{name}',root/_POSITION)

    def native_backend(q, streams):
        if q.dtype!=torch.bfloat16:
            raise ValueError('the native MoSE3 full-context CUDA route must preserve BF16 SDPA')
        return attend(q,streams)

    def self_attention(block,state,pos,condition=None):
        return bounded_native_block(block,state,pos,family='mose3',device=dev,
            project_rows=_PROJECT_ROWS,max_host_bytes=64*_GIB,attend=native_backend,condition=condition)

    def joint(block,tracking,geometry,pos):
        return bounded_tracking_block(block,tracking,geometry,pos,pos,device=dev,
            project_rows=_PROJECT_ROWS,max_host_bytes=64*_GIB,attend=native_backend)

    def temporal(feat,pos,N,cond):
        return temporal_head_from_host(decoder,feat,pos,N,cond,device=dev,frames_per_tile=2,
            max_state_bytes=48*_GIB,global_attention=self_attention)

    @wraps(decode)
    def staged_decode(hidden,N,H,W,query_idx):
        if (net.training or torch.is_grad_enabled() or hidden.device.type!='cpu' or hidden.shape[0]!=N
                or not torch.is_autocast_enabled('cuda')
                or torch.get_autocast_dtype('cuda')!=torch.bfloat16):
            raise ValueError('long MoSE3 scope requires exact single-video CPU patch tokens and native autocast')
        return decode_host_sequences(net,hidden,N,H,W,query_idx,device=dev,frames_per_tile=2,
            max_state_bytes=96*_GIB,self_global=self_attention,tracking_global=joint)

    heads=install_mose3_host_heads(net,source,temporal,device=dev,frames_per_tile=2,max_output_bytes=48*_GIB)
    rgb=install_mose3_host_input(net,source,device=dev,frames_per_tile=4,max_patch_bytes=12*_GIB)
    net._decode=staged_decode
    adapter.long_context_host_rgb=True
    return {'host_mose3_full_decoder':1,'host_mose3_joint_blocks':count,'host_mose3_dense_heads':heads,'host_mose3_rgb':rgb}
