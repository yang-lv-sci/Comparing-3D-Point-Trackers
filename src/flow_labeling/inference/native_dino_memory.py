"""Full-sequence DINO bindings; the ordinary frame-tiling installer stays separate."""
from functools import wraps
import inspect
from pathlib import Path

from .dinov2_memory import (
    _ARC_FIRST_REFERENCE, _MULTIVIEW, _MULTIVIEW_LAYERS, _bound_method,
    _positive_tile, _require_files, tiled_local_view_block, tiled_view_tokens,
)


def install_native_multiview_dino(model, source, name, token_views, local_views, *, reuse_local_output=False,
                                  reserve_arc_time_slot=False, bounded_global=False, tune_arc_fp32=False,
                                  da3_exports=None, metric_exports=None):
    import torch
    _positive_tile(token_views); _positive_tile(local_views)
    rel,digest=_MULTIVIEW[name]; root=Path(source).resolve(strict=True)
    path=root/rel/'vision_transformer.py'
    _require_files(root,{rel+'/vision_transformer.py':digest,
                         **{rel+'/'+p:sha for p,sha in _MULTIVIEW_LAYERS.items()}})
    if reserve_arc_time_slot:
        if name!='4rc' or not reuse_local_output:
            raise ValueError('reserved time slots require the pinned 4RC local reuse profile')
        _require_files(root,_ARC_FIRST_REFERENCE)
    module_path=('depth_anything_3.model.dinov2' if name=='track4world'
                 else rel.replace('/','.'))+'.vision_transformer'
    selector_path=None
    if bounded_global and name=='track4world':
        vendor=root/'track4world/nets/external/depth_anything_3'
        _require_files(vendor,{'model/reference_view_selector.py': '5e1238298a0053e76eab1f2cfd207ae8b0f30fb441c24c915320efed349301e3',
                               'utils/constants.py': '631d18da0159ef6f4a30be446b733b60cbc10f7b867ef61fabeddf89ab380612'})
        selector_path=vendor/'model/reference_view_selector.py'
    if bounded_global and (not reuse_local_output or (name=='4rc' and not reserve_arc_time_slot)):
        raise ValueError('full-context staging requires the pinned owned traversal')
    if tune_arc_fp32 and (name!='4rc' or not bounded_global):
        raise ValueError('tuning only applies to the pinned 4RC FP32 global path')
    if da3_exports is not None and (name!='track4world' or not bounded_global):
        raise ValueError('host exports require the pinned giant DA3 path')
    if metric_exports is not None and (da3_exports is None or metric_exports[0] is da3_exports[0]):
        raise ValueError('metric exports require a distinct pinned metric DA3 backbone')

    def bind(module,prepare,process,traverse,selector,outer):
        owned=lambda:False
        if traverse is not None:
            from .stage_residency import owned_dino_traversal
            wrapped,owned=owned_dino_traversal(module,traverse)
            if reserve_arc_time_slot:
                from .arc4_token_slots import bind_first_reference
                wrapped=bind_first_reference(module,wrapped,prepare,process,token_views=token_views,
                               local_views=local_views,bounded_global=bounded_global,tune_arc_fp32=tune_arc_fp32)
            if selector is not None:
                from .context_blocks_v4 import bind_da3_reference
                wrapped=bind_da3_reference(module,wrapped,prepare,process,selector,
                                           token_views=token_views,local_views=local_views)
            module._get_intermediate_layers_not_chunked=wrapped
            if outer is not None:
                if metric_exports is not None and module is metric_exports[0]:
                    from .da3_metric_v6 import bind_metric_backbone
                    module.get_intermediate_layers=bind_metric_backbone(
                        module,outer,prepare,process,token_views=token_views,local_views=local_views,
                        active=metric_exports[1])
                else:
                    module.get_intermediate_layers=bind_da3_reference(
                        module,outer,prepare,process,selector,token_views=token_views,local_views=local_views,
                        export_active=da3_exports[1])
        @wraps(prepare)
        def tokens(x,masks=None,cls_token=None,**kw):
            if (module.training or torch.is_grad_enabled() or kw or masks is not None or cls_token is not None
                    or tuple(module.cls_token.shape[:2])!=(1,1)):
                return prepare(x,masks=masks,cls_token=cls_token,**kw)
            return tiled_view_tokens(prepare,x,token_views)
        @wraps(process)
        def attention(x,block,attn_type='global',pos=None,attn_mask=None):
            if module.training or block.training or torch.is_grad_enabled():
                return process(x,block,attn_type,pos=pos,attn_mask=attn_mask)
            if attn_type!='local':
                return process(x,block,attn_type,pos=pos,attn_mask=attn_mask)
            return tiled_local_view_block(process,x,block,attn_type,pos,attn_mask,local_views,reuse_input=owned())
        module.prepare_tokens_with_masks=tokens
        module.process_attention=attention

    selected=[]
    for module in model.modules():
        if (type(module).__module__,type(module).__name__)!=(module_path,'DinoVisionTransformer'):
            continue
        traverse=(_bound_method(module,'_get_intermediate_layers_not_chunked',path)
                  if reuse_local_output else None)
        if reserve_arc_time_slot or bounded_global:
            _bound_method(module,'_prepare_rope',path)
        selector=None; outer=None
        if bounded_global and name=='4rc':
            from .context_blocks_v4 import require_global_blocks
            require_global_blocks(module.blocks[13:19:2],path.parent,'dino')
        if selector_path is not None and module.cat_token is True:
            native_namespace=traverse.__func__.__globals__
            selector=native_namespace['select_reference_view']
            origin=inspect.getsourcefile(selector) if inspect.isfunction(selector) else None
            if (not origin or Path(origin).resolve(strict=True)!=selector_path
                    or selector.__qualname__!='select_reference_view' or native_namespace['THRESH_FOR_REF_SELECTION']!=3):
                raise ValueError('unexpected pinned DA3 reference selector')
            if da3_exports is not None and module is da3_exports[0]:
                outer=_bound_method(module,'get_intermediate_layers',path)
            from .context_blocks_v4 import require_global_blocks
            require_global_blocks(module.blocks[13:(40 if outer is not None else 19):2],path.parent,'dino')
        if metric_exports is not None and module is metric_exports[0]:
            if module.cat_token is not False or selector is not None:
                raise ValueError('metric DINO ownership would touch selected aliases')
            outer=_bound_method(module,'get_intermediate_layers',path)
        selected.append((module,_bound_method(module,'prepare_tokens_with_masks',path),
                         _bound_method(module,'process_attention',path),traverse,selector,outer))
    if not selected:raise ValueError('no pinned multiview DINO found')
    for route in (da3_exports,metric_exports):
        if route is not None and sum(r[0] is route[0] and r[-1] is not None for r in selected)!=1:
            raise ValueError('no single pinned DA3 export route')
    for args in selected:bind(*args)
    return len(selected)
