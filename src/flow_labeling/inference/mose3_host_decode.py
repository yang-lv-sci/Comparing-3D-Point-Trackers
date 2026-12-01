"""Host-owned MoSE3 geometry, tracking fork and temporal condition lifetimes."""


def _bounds(frames_per_tile,max_bytes):
    import torch

    if (torch.is_grad_enabled() or type(frames_per_tile) is not int or frames_per_tile<=0
            or type(max_bytes) is not int or max_bytes<=0):
        raise ValueError('native frame staging requires inference and explicit positive bounds')


def _frames(total, tile, fn, budget):
    """Keep each output tensor in full original frame order on CPU."""
    import torch

    output=None
    for lo in range(0,total,tile):
        hi=min(lo+tile,total); parts=fn(lo,hi)
        if (type(parts) is not tuple or not parts or any(not isinstance(v,torch.Tensor)
                or v.ndim<1 or v.shape[0]!=hi-lo for v in parts)):
            raise ValueError('native frame tile lost original dimensions')
        if output is None:
            need=sum(v.numel()//(hi-lo)*total*v.element_size() for v in parts)
            if need>budget:raise MemoryError(f'complete native frame outputs need {need} host bytes')
            output=tuple(torch.empty((total,*v.shape[1:]),device='cpu',dtype=v.dtype) for v in parts)
        if len(output)!=len(parts):raise ValueError('inconsistent native frame output count')
        for dst,src in zip(output,parts):
            if dst.dtype!=src.dtype or dst.shape[1:]!=src.shape[1:]:
                raise ValueError('native frame tile metadata changed')
            dst[lo:hi].copy_(src)
        del src,dst,parts
    return output


def _complete_state(new, original):
    if (new.device.type!='cpu' or new.shape!=original.shape or new.dtype!=original.dtype
            or not new.is_contiguous() or new.untyped_storage().data_ptr()==original.untyped_storage().data_ptr()):
        raise ValueError('native global update must return an independent full host state')
    return new


def decode_host_sequences(model,hidden,frames,height,width,query,*,device,frames_per_tile,
                          max_state_bytes,self_global,tracking_global):
    """Rehydrate frame-local layers only; complete odd updates preserve both streams."""
    import torch

    _bounds(frames_per_tile,max_state_bytes)
    base=model.base; reg=base.register_token
    if (model.training or hidden.ndim!=3 or not all(hidden.shape) or hidden.device.type!='cpu'
            or type(frames) is not int or frames<=0 or type(query) is not int or not 0<=query<frames
            or hidden.shape[0]%frames or len(reg.shape)!=4 or reg.shape[:2]!=(1,1)
            or reg.shape[2]!=base.patch_start_idx or reg.shape[-1]!=hidden.shape[-1]
            or not all(reg.shape) or min(height,width)<=0 or height%base.patch_size or width%base.patch_size):
        raise ValueError('unexpected native MoSE3 decoder input layout')
    total,patches,channels=hidden.shape; batches=total//frames
    ph,pw=height//base.patch_size,width//base.patch_size
    fork=model.track_start_layer; depth=len(base.decoder)
    if (patches!=ph*pw or not 0<=fork<=depth-2 or len(model.tracking_blocks)!=depth-fork
            or any(m.training for m in (*base.decoder,*model.tracking_blocks))):
        raise ValueError('unexpected MoSE3 decoder graph or patch grid')
    regs=base.patch_start_idx; n=regs+patches
    dtype=torch.promote_types(hidden.dtype,reg.dtype)
    state_bytes=total*n*channels*torch.empty((),dtype=dtype).element_size()
    # Covers coexisting states/final concatenations, not separately budgeted QKV.
    needed=8*state_bytes+(total*n*2+total)*8
    if needed>max_state_bytes:raise MemoryError(f'MoSE3 decoder states need {needed} host bytes')
    geometry=torch.empty((total,n,channels),dtype=dtype,device='cpu')
    geometry[:,:regs].copy_(reg[0,0].to('cpu')); geometry[:,regs:].copy_(hidden)
    pos_patch=base.position_getter(total,ph,pw,device)
    if pos_patch.shape!=(total,patches,2) or pos_patch.dtype!=torch.long:
        raise ValueError('unexpected native MoSE3 absolute coordinate grid')
    positions=torch.zeros((total,n,2),dtype=torch.long)
    positions[:,regs:].copy_(pos_patch+1); del pos_patch
    condition=torch.zeros(total,dtype=torch.long); condition[torch.arange(batches)*frames+query]=1
    tracking=None; finals_g=[]; finals_t=[]
    for index,geom_block in enumerate(base.decoder):
        if index==fork:
            tracking=geometry  # Read-only native alias until the first tracking update.
        track_block=model.tracking_blocks[index-fork] if index>=fork else None
        if index%2:
            xy=positions.view(batches,-1,2); old_g=geometry.view(batches,-1,channels)
            g=_complete_state(self_global(geom_block,old_g,xy),old_g)
            if track_block is not None:
                old_t=tracking.view(batches,-1,channels)
                tracking=_complete_state(tracking_global(track_block,old_t,g,xy),old_t).view(total,n,channels)
                del old_t
            geometry=g.view(total,n,channels)
            del old_g,g,xy
        else:
            def run(lo,hi):
                xy=positions[lo:hi].to(device)
                g=geom_block(geometry[lo:hi].to(device),xpos=xy)
                if track_block is None:return (g,)
                t=track_block(x_track=tracking[lo:hi].to(device),x_geom=g,xpos_track=xy,xpos_geom=xy)
                return g,t
            outputs=_frames(total,frames_per_tile,run,max_state_bytes)
            if any(t.shape!=(total,n,channels) or t.dtype!=dtype for t in outputs):
                raise ValueError('native MoSE3 local block changed state metadata')
            geometry=outputs[0]
            if track_block is not None:tracking=outputs[1]
            del outputs
        if index in (depth-2,depth-1):
            finals_g.append(geometry); finals_t.append(tracking)
    return torch.cat(finals_g,dim=-1),torch.cat(finals_t,dim=-1),positions,condition


def temporal_head_from_host(decoder,feat,pos,frames,condition,*,device,frames_per_tile,max_state_bytes,
                            global_attention):
    """Replay pinned frame/global AdaLN ordering with one condition per exact token."""
    import torch

    _bounds(frames_per_tile,max_state_bytes)
    if (decoder.training or feat.ndim!=3 or not all(feat.shape) or feat.device.type!='cpu'
            or type(frames) is not int or frames<=0 or feat.shape[0]%frames
            or pos.shape!=(*feat.shape[:2],2) or pos.dtype!=torch.long
            or condition.shape!=(feat.shape[0],) or condition.dtype!=torch.long
            or len(decoder.blocks)%2 or any(blk.training for blk in decoder.blocks)):
        raise ValueError('unexpected pinned MoSE3 temporal head inputs')
    total,n,_=feat.shape; batches=total//frames
    hidden,=_frames(total,frames_per_tile,lambda l,r:(decoder.projects(feat[l:r].to(device)),),max_state_bytes)
    width=hidden.shape[-1]
    global_condition=condition.reshape(batches,frames,1).expand(batches,frames,n).reshape(batches,frames*n)
    global_pos=pos.reshape(batches,frames*n,2)
    for layer,block in enumerate(decoder.blocks):
        if layer%2==0:
            hidden,=_frames(total,frames_per_tile,lambda l,r:(block(hidden[l:r].to(device),
               xpos=pos[l:r].to(device),condition_idx=condition[l:r].to(device)),),max_state_bytes)
        else:
            old=hidden.view(batches,frames*n,width)
            hidden=_complete_state(global_attention(block,old,global_pos,global_condition),old).view(total,n,width)
            del old
    output,=_frames(total,frames_per_tile,lambda l,r:(decoder.linear_out(hidden[l:r].to(device)),),max_state_bytes)
    return output
