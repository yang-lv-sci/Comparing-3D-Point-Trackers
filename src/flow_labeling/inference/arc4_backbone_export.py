"""Pinned complete-context Arc backbone with four host export boundaries."""
from dataclasses import dataclass
from hashlib import sha256
from inspect import unwrap
from pathlib import Path
from .arc4_feature_journal import Arc4FeatureJournal
from .arc4_host_route import _bound


_VIT='arc/models/arc/dinov2/vision_transformer.py'
_VIT_SHA='f291eda14e30dc7b50983c0a462ac83045551a842f23280d9e9e496431205969'


@dataclass(frozen=True)
class Arc4RowOps:
    prepare: object
    insert: object
    local: object
    global_: object


def collect_arc4_levels(dino,images,ops,*,max_export_bytes):
    """Use first-reference order only; no final device concat or re-normalization."""
    b,s,_,h,w=images.shape
    backing=ops.prepare(); x=backing[:,:,:-1]
    pos,global_pos=dino._prepare_rope(b,s,h,w,x.device)
    journal=None
    for i,block in enumerate(dino.blocks):
        if i==13:
            x=ops.insert(backing,dino.camera_token,dino.time_token)
            del backing
            journal=Arc4FeatureJournal(x,dino.norm,max_host_bytes=max_export_bytes)
        if i>=13 and i%2:
            if not x.is_contiguous():raise ValueError('native Arc global tokens must have one owned flat buffer')
            flat=x.view(b,-1,x.shape[-1])
            export=i in journal.LAYERS
            if export:journal.begin(i)
            out=ops.global_(block,flat,None if global_pos is None else global_pos.reshape(b,-1,2),
                            journal.capture if export else None)
            if out is not flat:raise ValueError('Arc full-context block lost its owned activation')
            if export:journal.end()
            del out,flat
        else:
            out=ops.local(block,x,None if i<13 else pos)
            if out is not x:raise ValueError('Arc local views did not reuse their owned token slots')
            del out
    if journal is None:raise ValueError('Arc did not reach its native time-token transition')
    return journal.finish()


def bind_arc4_level_builder(model,source,attend,*,device,token_views,local_views,project_rows,max_attention_bytes,max_export_bytes):
    """Return the native FP32 full-video producer for the independent Arc head route.

    Reserved slots, native block origin guards and bounded local calls are the
    already verified Week2 helpers from the immutable V6 application snapshot.
    """
    import torch
    from .arc4_token_slots import prepare_reserved_views,insert_time_slot
    from .context_blocks_v4 import require_global_blocks
    from .dinov2_memory import tiled_local_view_block
    from .native_context_block import bounded_native_block

    root=Path(source).resolve(strict=True); filename=root/_VIT
    if filename.resolve()!=filename or sha256(filename.read_bytes()).hexdigest()!=_VIT_SHA:
        raise ValueError('unexpected pinned 4RC DINO source')
    backbone=model.backbone; dino=backbone.pretrained; owner=torch.device(device)
    if (dino.camera_token.device!=owner or dino.time_token.device!=owner
            or tuple(backbone.out_layers)!=Arc4FeatureJournal.LAYERS or dino.alt_start!=13 or dino.rope_start!=13
            or dino.cat_token is not True or dino.has_time_token is not True or dino.patch_start_idx!=2
            or dino.num_register_tokens!=0 or dino.rope is None or len(dino.blocks)!=40
            or not callable(attend) or any(type(v) is not int or v<=0 for v in
                                            (token_views,local_views,project_rows,max_attention_bytes,max_export_bytes))):
        raise ValueError('expected the pinned 4RC first-reference full-context graph')
    prepare=unwrap(_bound(dino,'prepare_tokens_with_masks','DinoVisionTransformer',filename))
    process=unwrap(_bound(dino,'process_attention','DinoVisionTransformer',filename))
    _bound(dino,'_prepare_rope','DinoVisionTransformer',filename)
    require_global_blocks(dino.blocks[13:40:2],filename.parent,'dino')

    def build(images):
        if (model.training or dino.training or torch.is_grad_enabled() or images.ndim!=5
                or images.shape[0]!=1 or images.shape[1]<=max(token_views,local_views)
                or images.dtype!=torch.float32 or images.device.type!='cpu' or torch.is_autocast_enabled(owner.type)):
            raise ValueError('long 4RC builder requires the original uncached FP32 host RGB path')
        ops=Arc4RowOps(
            lambda:prepare_reserved_views(lambda part:prepare(part.to(owner)),images,token_views),
            lambda x,c,t:insert_time_slot(x,c,t,local_views),
            lambda block,x,pos:tiled_local_view_block(process,x,block,'local',pos,None,local_views,reuse_input=True),
            lambda block,x,pos,capture:bounded_native_block(block,x,pos,family='dino',device=x.device,
                project_rows=project_rows,max_host_bytes=max_attention_bytes,attend=attend,overwrite=True,on_rows=capture),
        )
        return collect_arc4_levels(dino,images,ops,max_export_bytes=max_export_bytes)
    return build
