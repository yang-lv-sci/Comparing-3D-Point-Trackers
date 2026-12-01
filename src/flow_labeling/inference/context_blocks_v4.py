"""Exact unmasked eval self-attention with bounded device-resident intermediates."""
from functools import wraps
from hashlib import sha256
import inspect
from pathlib import Path


MIB = 2**20
GIB = 2**30
_DINO = {
    'layers/block.py': '88924cf5cd9fb18b17a8329e4c9910528205c302d8be40be29ad74e97ae7a3b8',
    'layers/attention.py': 'd9db2bd66c612df689ec19aa2b60138c4185e38c8cfaaef48fc17f39a5b17c81',
}
_MOSE = {
    'block.py': 'afe464160d7588ccfec986aa5fd6cd68d6c9cda979a100f204c60481ea6c4955',
    'attention.py': '5794a2052048e305f80d90ecc29b9114cba110986fc83b6bd34f0c248956b914',
}


def _origin(module, qualified, path):
    fn = getattr(module.forward, '__func__', None)
    origin = inspect.getsourcefile(fn) if inspect.isfunction(fn) else None
    if not origin or Path(origin).resolve(strict=True)!=path or fn.__qualname__!=qualified:
        raise ValueError(f'unexpected pinned native method {qualified}')


def require_global_blocks(blocks, root, family):
    """Only install on the witnessed library implementations, before hooks mutate them."""
    root = Path(root).resolve(strict=True)
    files = _DINO if family=='dino' else _MOSE
    for name, expected in files.items():
        if sha256((root/name).read_bytes()).hexdigest()!=expected:
            raise ValueError(f'changed native global block source: {name}')
    block_key, attn_key = files
    block_name, attn_name = ('Block','Attention') if family=='dino' else ('BlockRope','FlashAttentionRope')
    for block in blocks:
        _origin(block,block_name+'.forward',root/block_key)
        _origin(block.attn,attn_name+'.forward',root/attn_key)
        if family=='dino' and block.attn.fused_attn is not True:
            raise ValueError('expected native DINO SDPA attention')


def _project(block, x, positions, family, rows, budget, witness):
    import torch
    a = block.attn
    batches, tokens, channels = x.shape
    heads = a.num_heads
    dest = None
    for b in range(batches):
        for left in range(0,tokens,rows):
            right = min(left+rows,tokens)
            source = x[b:b+1,left:right]
            normalized = block.norm1(source)
            packed = a.qkv(normalized)
            if (tuple(packed.shape)!=(1,right-left,3*channels)
                    or packed.dtype not in (torch.float32,torch.float64,torch.float16,torch.bfloat16)):
                raise ValueError('native packed QKV layout changed')
            q,k,v = packed.reshape(1,right-left,3,heads,channels//heads).permute(2,0,3,1,4).unbind(0)
            q,k = a.q_norm(q),a.k_norm(k)
            if family=='mose3':
                q,k=q.to(v.dtype),k.to(v.dtype)
            if a.rope is not None and positions is not None:
                p = positions[b:b+1,left:right]
                q,k = a.rope(q,p),a.rope(k,p)
            typed=(q,k,v)
            dtypes=(torch.float32,torch.float64,torch.float16,torch.bfloat16)
            if any(t.shape!=v.shape or t.dtype not in dtypes or t.device!=x.device for t in typed):
                raise ValueError('native q/k transform changed tile metadata')
            if dest is None:
                # DINO's native CUDA autocast may leave rotary Q/K wider than V
                # before SDPA. Preserve all three types up to that operator.
                sizes=[t.element_size() for t in typed]
                size=batches*tokens*channels*(sum(sizes)+max(sizes))
                if size>budget:
                    raise MemoryError(f'native global block needs {size} host staging bytes')
                shape=(batches,heads,tokens,channels//heads)
                dest=tuple(torch.empty(shape,device='cpu',dtype=t.dtype) for t in typed)
            if any(t.dtype!=d.dtype for t,d in zip(typed,dest)):
                raise ValueError('inconsistent native projection dtype')
            for target, value in zip(dest,typed):
                target[b:b+1,:,left:right].copy_(value)
            if witness is not None: witness(right-left)
            del target, value, typed, q, k, v, packed, normalized, source
    return dest


def _operand_dtype(q,k,v,device):
    import torch
    device=torch.device(device)
    types={q.dtype,k.dtype,v.dtype}
    if torch.is_autocast_enabled(device.type) and torch.float64 not in types:
        # This is the native SDPA autocast, not a blanket precision change.
        return torch.get_autocast_dtype(device.type)
    if len(types)!=1:
        raise ValueError('native SDPA requires one operand dtype without autocast')
    return q.dtype


def _sdpa_choice(q, k, v, family, native_qdtype, rows, score_budget, override):
    import torch
    from contextlib import nullcontext
    from torch.nn.functional import scaled_dot_product_attention
    if q.device.type=='cuda' and override is None:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        # Disable implicit dense fallback when a fused kernel was selected. MoSE3
        # enforces flash on BF16; its non-half native path permits efficient/math.
        params=torch.backends.cuda.SDPAParams(q,k,v,None,0.0,False,False)
        if family=='mose3' and native_qdtype==torch.bfloat16:
            if not torch.backends.cuda.can_use_flash_attention(params):
                raise RuntimeError('native MoSE3 FlashAttention is unavailable at this full key length')
            return scaled_dot_product_attention,sdpa_kernel(SDPBackend.FLASH_ATTENTION),rows,'flash'
        if family=='dino' and torch.backends.cuda.can_use_flash_attention(params):
            return scaled_dot_product_attention,sdpa_kernel(SDPBackend.FLASH_ATTENTION),rows,'flash'
        if torch.backends.cuda.can_use_efficient_attention(params):
            return scaled_dot_product_attention,sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION),rows,'efficient'
        context=sdpa_kernel(SDPBackend.MATH)
    else:
        context=nullcontext()
    # Score payload only; bound it well below free VRAM for math kernel temporaries.
    # Half math SDPA accumulates in float; do not use half for sizing.
    bytes_per_query=q.shape[1]*k.shape[-2]*max(4,q.element_size())
    allowed=min(rows,score_budget//bytes_per_query)
    if allowed<1:
        raise MemoryError('even one complete-key score row exceeds the score budget')
    return override or scaled_dot_product_attention,context,allowed,'math_or_cpu'


def _attend(q,k,v,device,family,query_rows,head_budget,score_budget,sdpa,progress,head_group):
    import time
    import torch
    batches,heads,tokens,width=q.shape
    dtype=_operand_dtype(q,k,v,device)
    item=torch.empty((),dtype=dtype,device='cpu').element_size()
    payload=2*tokens*width*item
    allowed=min(head_group,heads,head_budget//payload)
    if not allowed:raise MemoryError('one full head of K/V exceeds the device payload budget')
    result=torch.empty_like(q,dtype=dtype)
    for batch in range(batches):
        head=0
        while head<heads:
            count=min(allowed,heads-head)
            if head_group>1 and device.type=='cuda':
                free,_=torch.cuda.mem_get_info(device)
                scratch_per_head=3*min(tokens,query_rows)*width*item
                count=min(count,(max(0,free-GIB))//(payload+scratch_per_head))
                if count<1:raise MemoryError('live CUDA headroom insufficient for one complete native K/V head')
            selected=slice(head,head+count)
            started=time.monotonic()
            keys=k[batch:batch+1,selected].to(device=device,dtype=dtype)
            values=v[batch:batch+1,selected].to(device=device,dtype=dtype)
            pick=q[batch:batch+1,selected,:query_rows].to(device=device,dtype=dtype).contiguous()
            try:
                kernel,ctx,rows,name=_sdpa_choice(pick,keys,values,family,q.dtype,query_rows,score_budget,sdpa)
            finally:
                del pick
            if progress and batch==head==0:
                progress('backend',{'name':name,'q_tile':rows,'all_keys':tokens,'dtype':str(dtype),'head_group':count})
            with ctx:
                for left in range(0,tokens,rows):
                    right=min(left+rows,tokens)
                    queries=q[batch:batch+1,selected,left:right].to(device=device,dtype=dtype).contiguous()
                    part=kernel(queries,keys,values)
                    if part.shape!=queries.shape or part.dtype!=dtype or part.device!=queries.device:
                        raise ValueError('native SDPA changed its tile metadata')
                    result[batch:batch+1,selected,left:right].copy_(part)
                    del part,queries
                    if progress and left==0:
                        progress('first_tile_complete',{'batch':batch,'first_head':head,'head_group':count,
                                 'queries':right,'all_keys':tokens,'wall_seconds':round(time.monotonic()-started,4)})
            if progress:
                for index in range(head,head+count):
                    progress('head_complete',{'batch':batch,'head':index,'heads':heads,'all_queries':tokens,
                             'group_wall_seconds':round(time.monotonic()-started,4)})
            del keys,values
            head+=count
    return result


def global_block_in_place(block,x,pos,*,family,sdpa=None,project_rows=4096,query_rows=2048,
                          host_budget=64*GIB,head_budget=2*GIB,score_budget=256*MIB,
                          head_group=1,on_project=None,on_rows=None,progress=None):
    """Caller owns the activation. No mutation until all attention outputs exist."""
    import torch
    if (family not in ('dino','mose3') or torch.is_grad_enabled() or block.training or block.attn.training
            or x.ndim!=3 or not all(x.shape) or not x.is_contiguous()
            or x.shape[-1]%block.attn.num_heads
            or any(type(p) is not int or p<1 for p in (project_rows,query_rows,host_budget,head_budget,score_budget,head_group))
            or (on_rows is not None and not callable(on_rows))
            or (pos is not None and (pos.ndim!=3 or pos.shape[:2]!=x.shape[:2] or pos.device!=x.device))
            or (family=='mose3' and block.attn.rope is not None and pos is None)):
        raise ValueError('invalid owned native global block request')
    if progress: progress('begin',{'family':family,'shape':list(x.shape)})
    q,k,v=_project(block,x,pos,family,project_rows,host_budget,on_project)
    if progress: progress('qkv_host_ready',{'rows':q.shape[0]*q.shape[2],'heads':q.shape[1]})
    attended=_attend(q,k,v,x.device,family,query_rows,head_budget,score_budget,sdpa,progress,head_group)
    del q,k,v
    for batch in range(x.shape[0]):
        for left in range(0,x.shape[1],project_rows):
            right=min(left+project_rows,x.shape[1]); a=block.attn
            # Match native head order before the original output projection.
            av=attended[batch:batch+1,:,left:right].transpose(1,2).reshape(1,right-left,x.shape[-1]).to(x.device)
            original=x[batch:batch+1,left:right]
            after=original+block.ls1(a.proj_drop(a.proj(av)))
            result=after+block.ls2(block.mlp(block.norm2(after)))
            if result.shape!=original.shape or result.dtype!=original.dtype:
                raise ValueError('native global residual buffer metadata changed')
            if on_rows is not None: on_rows(batch,left,right,original,result)
            original.copy_(result)
            del result,after,original,av
    if progress: progress('complete',{'all_rows':x.shape[0]*x.shape[1]})
    return x


def staged_owned_global(block,x,pos,*,family,tune_arc_fp32=False,on_rows=None):
    """Runtime wrapper: visible receipts even if a huge exact attention times out."""
    import torch
    def log(phase,data):print('v4_global',phase,data,flush=True)
    tuning={}
    if (tune_arc_fp32 and family=='dino' and x.device.type=='cuda' and x.dtype==torch.float32
            and x.shape[1]>=2_000_000 and not torch.is_autocast_enabled('cuda')):
        tuning=dict(query_rows=65536,head_group=2,head_budget=3*GIB)
    return global_block_in_place(block,x,pos,family=family,on_rows=on_rows,progress=log,**tuning)


def _ref_indices(x, refs):
    import torch
    if (torch.is_grad_enabled() or x.ndim!=4 or not x.is_contiguous() or not all(x.shape)
            or refs.shape!=(x.shape[0],) or refs.dtype!=torch.long):
        raise ValueError('invalid owned reference move layout')
    indices=refs.detach().cpu().tolist()
    if any(not 0<=i<x.shape[1] for i in indices):
        raise ValueError('reference index outside native views')
    return indices


def move_reference_to_front(x,refs,*,on_move=None):
    """Stable native order: selected first, then all other views in order."""
    for batch, i in enumerate(_ref_indices(x,refs)):
        if not i: continue
        saved=x[batch,i].clone()
        for current in range(i,0,-1):
            x[batch,current].copy_(x[batch,current-1])
        x[batch,0].copy_(saved)
        if on_move: on_move(i)
        del saved
    return x


def restore_reference_order(x,refs):
    """Reverse the exact stable permutation, preserving the selected export slots."""
    for batch, i in enumerate(_ref_indices(x,refs)):
        if not i: continue
        saved=x[batch,0].clone()
        for current in range(i):
            x[batch,current].copy_(x[batch,current+1])
        x[batch,i].copy_(saved)
        del saved
    return x


def bind_da3_reference(model, fallback, prepare, process, selector, *, token_views, local_views,
                       export_active=None):
    """Pinned giant DA3 path; preserve raw vs normalized downstream interface."""
    import torch
    from . import dinov2_memory as dino

    @wraps(fallback)
    def traverse(images,n=1,export_feat_layers=(),**kwargs):
        host_export=export_active is not None
        if ((host_export and not export_active()) or model.training or torch.is_grad_enabled()
                or images.ndim!=5 or not images.shape[0]
                or images.shape[1]<3 or images.shape[1]<=token_views
                or type(n) not in (list,tuple) or tuple(n)!=(19,27,33,39)
                or type(export_feat_layers) not in (list,tuple) or export_feat_layers
                or kwargs.keys()-{'ref_view_strategy','cam_token','attn_mask'}
                or kwargs.get('cam_token') is not None or kwargs.get('attn_mask') is not None
                or model.cat_token is not True or model.alt_start!=13 or model.rope_start!=13
                or model.num_register_tokens!=0 or len(model.blocks)!=40 or any(b.training for b in model.blocks)):
            return fallback(images,n,export_feat_layers,**kwargs)
        batches,views,_,height,width=images.shape
        x=dino.tiled_view_tokens(prepare,images,token_views)
        pos,global_pos=model._prepare_rope(batches,views,height,width,x.device)
        outputs=[];refs=None;export_remaining=40*GIB
        for i,block in enumerate(model.blocks):
            if i==12:
                # Native 'saddle_balanced' and other verified selectors are NOT
                # identity. The pre-global local_x is the same owned activation.
                if local is not x: raise ValueError('DA3 reference move lost local ownership')
                refs=selector(x,strategy=kwargs.get('ref_view_strategy','saddle_balanced'))
                move_reference_to_front(x,refs)
            if i==13:
                x[:,:1,0].copy_(model.camera_token[:,:1])
                x[:,1:,0].copy_(model.camera_token[:,1:])
            if i>=13 and i%2:
                if host_export or (i<n[0] and x.is_contiguous()):
                    callback={};writer=None
                    if host_export and i in n:
                        from .da3_host_exports_v5 import DA3ExportWriter
                        if local is not x:raise ValueError('DA3 export lost original local activation ownership')
                        writer=DA3ExportWriter(x,refs,model.norm,max_bytes=export_remaining)
                        callback['on_rows']=writer.capture
                    staged_owned_global(block,x.view(batches,-1,x.shape[-1]),
                                        None if global_pos is None else global_pos.reshape(batches,-1,2),
                                        family='dino',**callback)
                    if writer is not None:
                        outputs.append(writer.finish());export_remaining-=writer.bytes
                        print('v5_da3_host_export',{'layer':i,'frames':views,'bytes':writer.bytes},flush=True)
                        del callback,writer
                else:
                    x=process(x,block,'global',pos=global_pos,attn_mask=None)
            else:
                x=dino.tiled_local_view_block(process,x,block,'local',None if i<13 else pos,
                                              None,local_views,reuse_input=True)
                local=x
            if i in n and not host_export:
                merged=torch.cat((local,x),dim=-1)
                if refs is not None: restore_reference_order(merged,refs)
                outputs.append((merged[:,:,0],merged))
        if len(outputs)!=len(n):raise ValueError('incomplete pinned DA3 export levels')
        return (tuple(outputs) if host_export else outputs),[]

    return traverse
