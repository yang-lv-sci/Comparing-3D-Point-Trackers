"""Native owner-side projection/residuals around complete host attention."""


def check_mose3_positions(pos,length):
    import torch

    if pos is None:raise ValueError('missing original MoSE3 positions')
    bounds=torch.aminmax(pos)
    if bounds.min.item()<0 or bounds.max.item()>=length:
        raise ValueError('MoSE3 positions are outside the original native RoPE table')


def apply_mose3_rotary(rope,value,pos,sequence_length):
    """Native full-coordinate table and native axis rotations on just these rows."""
    import torch

    if value.shape[-1]%2 or pos.shape!=(value.shape[0],value.shape[2],2):
        raise ValueError('invalid native MoSE3 rotary operands')
    dl=value.shape[-1]//2
    cos,sin=rope.get_cos_sin(dl,sequence_length,value.device,value.dtype)
    y,x=value.chunk(2,dim=-1)
    return torch.cat((rope.apply_rope1d(y,pos[:,:,0],cos,sin),
                      rope.apply_rope1d(x,pos[:,:,1],cos,sin)),dim=-1)


def bounded_native_block(block,x,pos,*,family,device,project_rows,max_host_bytes,attend,
                         condition=None,overwrite=False,on_rows=None):
    """Keep native pre/post-attention math on owner; never partition K/V softmax.

    Caller checks exact upstream source bindings. MoSE3 can produce a new
    host state (required at the fork). For 4RC, only an exclusively owned token
    buffer may be overwritten, after the complete attention result exists.
    """
    import torch

    dev=torch.device(device)
    if dev.type=='cuda' and dev.index is None: dev=torch.device('cuda',torch.cuda.current_device())
    if (family not in ('dino','mose3') or torch.is_grad_enabled() or block.training or block.attn.training
            or x.ndim!=3 or not all(x.shape) or not x.is_contiguous() or not x.is_floating_point()
            or (x.device.type!='cpu' and x.device!=dev) or not callable(attend)
            or type(project_rows) is not int or project_rows<=0 or type(max_host_bytes) is not int or max_host_bytes<=0):
        raise ValueError('unexpected owned full-context block request')
    bsz,length,channels=x.shape; a=block.attn; heads=a.num_heads
    if (type(heads) is not int or heads<=0 or channels%heads
            or (pos is not None and (pos.shape!=(bsz,length,2) or pos.dtype!=torch.long
                                     or (pos.device.type!='cpu' and pos.device!=dev)))
            or hasattr(block,'adaln_params')!=(condition is not None)):
        raise ValueError('unexpected native head/position/condition layout')
    if condition is not None and (family!='mose3' or condition.shape!=(bsz,length)
            or condition.dtype!=torch.long or (condition.device.type!='cpu' and condition.device!=dev)):
        raise ValueError('native temporal block requires one original condition per token')
    if family=='mose3' and a.rope is not None:check_mose3_positions(pos,length)
    spans=tuple((lo,min(lo+project_rows,length)) for lo in range(0,length,project_rows))
    width=channels//heads
    qkv=None

    def params(b,lo,hi):
        return block.adaln_params[condition[b:b+1,lo:hi].to(dev)].chunk(6,dim=-1)

    for b in range(bsz):
        for lo,hi in spans:
            state=block.norm1(x[b:b+1,lo:hi].to(dev))
            if condition is not None:
                g,beta,*_=params(b,lo,hi)
                state=state*(1+g)+beta
                del g,beta,_
            packed=a.qkv(state)
            if packed.shape!=(1,hi-lo,3*channels):
                raise ValueError('native packed QKV layout changed')
            q,k,v=packed.reshape(1,hi-lo,3,heads,width).permute(2,0,3,1,4).unbind(0)
            q,k=a.q_norm(q),a.k_norm(k)
            if family=='mose3': q,k=q.to(v.dtype),k.to(v.dtype)
            if a.rope is not None and pos is not None:
                tile=pos[b:b+1,lo:hi].to(dev)
                if family=='mose3':
                    q=apply_mose3_rotary(a.rope,q,tile,length)
                    k=apply_mose3_rotary(a.rope,k,tile,length)
                else:q,k=a.rope(q,tile),a.rope(k,tile)
                del tile
            if any(z.shape!=v.shape or z.dtype!=v.dtype or z.device!=dev for z in (q,k,v)):
                raise ValueError('unreviewed native mixed or changed attention operands')
            if qkv is None:
                needed=x.numel()*max(4*v.element_size(),v.element_size()+(0 if overwrite else x.element_size()))
                if needed>max_host_bytes:
                    raise MemoryError(f'complete native attention needs {needed} staged host bytes')
                qkv=tuple(torch.empty((bsz,heads,length,width),dtype=v.dtype,device='cpu') for _ in range(3))
            for target,src in zip(qkv,(q,k,v)):
                if src.dtype!=target.dtype:raise ValueError('native projection dtype changed between tiles')
                target[b:b+1,:,lo:hi].copy_(src)
            del target,src,state,packed,q,k,v
    q,k,v=qkv
    attended=attend(q,((k,v),))
    if (not isinstance(attended,torch.Tensor) or attended.device.type!='cpu'
            or attended.shape!=q.shape or attended.dtype!=q.dtype):
        raise ValueError('complete native host attention result required before writeback')
    del q,k,v,qkv
    result=x if overwrite else torch.empty(x.shape,dtype=x.dtype,device='cpu')
    for b in range(bsz):
        for lo,hi in spans:
            old=x[b:b+1,lo:hi].to(dev)
            av=attended[b:b+1,:,lo:hi].transpose(1,2).reshape(1,hi-lo,channels).to(dev)
            delta=block.ls1(a.proj_drop(a.proj(av)))
            if condition is None:
                mid=old+delta
                new=mid+block.ls2(block.mlp(block.norm2(mid)))
            else:
                _,_,alpha,g,beta,alpha2=params(b,lo,hi)
                mid=old+delta*alpha
                new=mid+block.ls2(block.mlp(block.norm2(mid)*(1+g)+beta))*alpha2
                del alpha,g,beta,alpha2,_
            if new.shape!=old.shape or new.dtype!=x.dtype or new.device!=dev:
                raise ValueError('native owned residual output metadata changed')
            if on_rows is not None: on_rows(b,lo,hi,old,new)
            result[b:b+1,lo:hi].copy_(new)
            del old,av,delta,mid,new
    return result
