"""4RC's exact first-reference traversal with a reserved time slot per view."""
from functools import wraps


_LAYERS = (19, 27, 33, 39)


def prepare_reserved_views(native, images, frames_per_call, *, on_tile=None):
    """Keep native class/patch order with one unused slot at the end of each view."""
    batches, views = images.shape[:2]
    backing = None
    for batch in range(batches):
        for start in range(0, views, frames_per_call):
            stop = min(start + frames_per_call, views)
            part = native(images[batch:batch+1, start:stop])
            if part.ndim != 4 or tuple(part.shape[:2]) != (1, stop-start) or not all(part.shape):
                raise ValueError('unexpected native 4RC view token layout')
            if backing is None:
                backing = part.new_empty((batches,views,part.shape[-2]+1,part.shape[-1]))
            if (part.shape[-2:] != (backing.shape[-2]-1,backing.shape[-1])
                    or part.dtype != backing.dtype or part.device != backing.device):
                raise ValueError('native 4RC token tile metadata changed')
            backing[batch:batch+1,start:stop,:-1].copy_(part)
            if on_tile is not None:
                on_tile(stop-start)
            del part
    return backing


def insert_time_slot(backing, cameras, times, frames_per_call, *, on_tile=None):
    """At the original transition only, shift bounded patch slabs and fill slot 1."""
    import torch
    batches, views, tokens, channels = backing.shape
    if (tokens < 3 or cameras.shape != (1,2,channels) or times.shape != (1,1,channels)
            or cameras.device != backing.device or times.device != backing.device
            or torch.promote_types(backing.dtype,times.dtype) != backing.dtype):
        raise ValueError('native 4RC camera/time layout or dtype changed')
    backing[:, :1, 0].copy_(cameras[:, :1])
    backing[:, 1:, 0].copy_(cameras[:, 1:])
    for batch in range(batches):
        for start in range(0, views, frames_per_call):
            stop = min(start+frames_per_call,views)
            tile = backing[batch:batch+1,start:stop]
            # Explicit small clone is required because the source and destination
            # patch slices overlap by one token. No full device clone is allowed.
            patch = tile[:,:,1:-1].clone()
            tile[:,:,2:].copy_(patch)
            tile[:,:,1].copy_(times)
            if on_tile is not None:
                on_tile(stop-start)
            del patch, tile
    return backing


def bind_first_reference(model,fallback,prepare,process,*,token_views,local_views,bounded_global=False,
                         tune_arc_fp32=False):
    import torch
    from . import dinov2_memory as dino
    if any(type(v) is not int or v <= 0 for v in (token_views,local_views)):
        raise ValueError('positive bounded 4RC tile sizes required')

    @wraps(fallback)
    def traverse(images, n=1, export_feat_layers=(), **kwargs):
        compatible = (not model.training and not torch.is_grad_enabled()
                      and images.ndim == 5 and all(images.shape[:2]) and images.shape[1] > max(token_views,local_views)
                      and type(n) in (list,tuple) and tuple(n) == _LAYERS
                      and type(export_feat_layers) in (list,tuple) and not export_feat_layers
                      and kwargs.get('ref_view_strategy') == 'first'
                      and kwargs.keys() <= {'ref_view_strategy','attn_mask'}
                      and model.cat_token is True and model.has_time_token is True
                      and model.alt_start == model.rope_start == 13 and model.rope is not None
                      and model.patch_start_idx == 2 and model.num_register_tokens == 0
                      and len(model.blocks) == 40 and not any(b.training for b in model.blocks)
                      and tuple(model.cls_token.shape[:2]) == (1,1) and model.time_token.dtype == model.cls_token.dtype)
        if not compatible:
            return fallback(images, n, export_feat_layers, **kwargs)
        batches, views, _, height, width = images.shape
        backing = prepare_reserved_views(prepare, images, token_views)
        x = backing[:, :, :-1]
        pos, global_pos = model._prepare_rope(batches,views,height,width,x.device)
        result = []
        for i, block in enumerate(model.blocks):
            if i == model.alt_start:
                # `first` always leaves view order unchanged. The saved native
                # `local` state is not read before layer 14 overwrites it (the
                # first export is layer 19), so no alias survives the transition.
                del local
                x = insert_time_slot(backing,model.camera_token,model.time_token,local_views)
                del backing
            if i >= model.alt_start and i % 2:
                mask=kwargs.get('attn_mask')
                if bounded_global and mask is None and i < _LAYERS[0] and x.is_contiguous():
                    from .context_blocks_v4 import staged_owned_global
                    # The next local layer replaces its saved feature before
                    # any export. Never reuse x once an export could need it.
                    if i!=model.alt_start: del local
                    staged_owned_global(block,x.view(batches,-1,x.shape[-1]),
                                        None if global_pos is None else global_pos.reshape(batches,-1,2),
                                        family='dino',tune_arc_fp32=tune_arc_fp32)
                else:
                    x=process(x,block,'global',pos=global_pos,attn_mask=mask)
            else:
                x = dino.tiled_local_view_block(process,x,block,'local',None if i < model.rope_start else pos,
                                                None,local_views,reuse_input=True)
                local = x
            if i in n:
                merged = torch.cat([local,x], dim=-1)
                result.append((merged[:,:,:2],merged))
        return result, []

    return traverse
