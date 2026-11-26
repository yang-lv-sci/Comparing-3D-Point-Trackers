"""Run long-clip CVD without materializing all edge and frame intermediates at once."""
import hashlib
from pathlib import Path
import runpy
import sys

# Only the long, high-resolution workload needs a different reduction order.
LONG_PAIR_PIXELS = 250_000_000
TILE_PIXELS = 14_000_000


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'Unexpected pinned CVD source at {old!r}')
    return text.replace(old, new, 1)


def make_loss(text, namespace, *, tile_pixels=TILE_PIXELS):
    """Reuse the pinned pointwise equations; combine global mask sums once."""
    import torch
    from torch.utils.checkpoint import checkpoint

    a = text.index('  _, H, W = disp_data.shape\n', text.index('def consistency_loss('))
    b = text.index('  # prior mono-depth reg loss\n', a)
    end = text.index('  print ({"loss_d_ratio":', b)
    edge = text[a:b]
    edge = once(edge, ' / (torch.sum(flow_masks_step_) + 1e-8)', '')
    edge = once(edge, ' / (torch.sum(flow_masks_step_) * 2.0 + 1e-8)', '')
    edge = once(edge, 'torch.index_select(invalid_masks.to(torch.float32), dim=0, index=jj)',
                'torch.index_select(invalid_masks, dim=0, index=jj).to(torch.float32)')
    defined = (
        'def _edge(cam_c2w,K,K_inv,disp_data,uncertainty,flows,flow_masks,ii,jj,invalid_masks):\n'
        + edge + '  return loss_d_ratio, loss_flow, torch.sum(flow_masks_step_)\n\n'
        + 'def _frame(K_inv,disp_data,init_disp,uncertainty,compute_normals,fg_alpha,invalid_masks):\n'
        + text[b:end] + '  return loss_prior, loss_normal, loss_grad\n')
    scope = dict(namespace)
    exec(compile(defined, '<pinned CVD pointwise tiles>', 'exec'), scope)
    edge_fn, frame_fn = scope['_edge'], scope['_frame']

    def loss(cam_c2w, K, K_inv, disp_data, init_disp, uncertainty, flows, flow_masks,
             ii, jj, compute_normals, fg_alpha, invalid_masks, w_ratio=1.0,
             w_flow=0.2, w_si=1.0, w_grad=2.0, w_normal=4.0):
        frames, h, w = disp_data.shape
        tile = max(1, tile_pixels // (h * w))
        assert len(flows) == len(flow_masks) == len(ii) == len(jj) > 0 and frames > 0
        edge_terms = []
        for start in range(0,len(ii),tile):
            s=slice(start,start+tile)
            edge_terms.append(checkpoint(edge_fn, cam_c2w, K, K_inv, disp_data, uncertainty,
                                         flows[s], flow_masks[s], ii[s], jj[s], invalid_masks,
                                         use_reentrant=False, preserve_rng_state=False))
        num_depth,num_flow,count=(torch.stack(terms).sum() for terms in zip(*edge_terms))
        depth=num_depth/(count+1e-8)
        flow=num_flow/(count*2.0+1e-8)

        frame_terms=[]
        for start in range(0,frames,tile):
            stop=min(start+tile,frames); s=slice(start,stop)
            ls=checkpoint(frame_fn,K_inv,disp_data[s],init_disp[s],uncertainty[s],compute_normals,
                          fg_alpha[s],invalid_masks[s],use_reentrant=False,preserve_rng_state=False)
            frame_terms.append(tuple(v*((stop-start)/frames) for v in ls))
        prior,normal,grad=(torch.stack(terms).sum() for terms in zip(*frame_terms))
        print({'loss_d_ratio':w_ratio*depth,'loss_prior':w_si*prior,'loss_flow':w_flow*flow,
               'loss_normal':w_normal*normal,'loss_grad':w_grad*grad})
        return w_ratio*depth+w_si*prior+w_flow*flow+w_grad*grad+w_normal*normal
    return loss


def flow_size(path):
    import numpy as np
    with path.open('rb') as f:
        version = np.lib.format.read_magic(f)
        if version == (1,0): shape,_,_ = np.lib.format.read_array_header_1_0(f)
        elif version == (2,0): shape,_,_ = np.lib.format.read_array_header_2_0(f)
        else: raise ValueError(f'Unexpected CVD flow array header: {version}')
    n, channels, h, w = shape
    assert channels == 2 and n > 0
    return n*h*w


def main():
    script = Path(sys.argv[1]).resolve(strict=True)
    if script.name != 'cvd_opt.py' or script.parent.name != 'cvd_opt':
        raise ValueError('Expected the verified MegaSaM CVD entry')
    raw=script.read_bytes()
    if hashlib.sha256(raw).hexdigest() != 'e33f911f18a9e4183fc886d15193e62a0af4fc831da9ba3392f6f88874e13a5e':
        raise ValueError('Pinned MegaSaM CVD entry changed')
    argv = [str(script), *sys.argv[2:]]
    scene = argv[argv.index('--scene_name')+1]
    if Path(scene).name != scene:
        raise ValueError('CVD scene must be a basename')
    sys.argv=argv
    sys.path[0]=str(script.parent)
    pixels = flow_size(Path('cache_flow')/scene/'flows.npy')
    if pixels < LONG_PAIR_PIXELS:
        runpy.run_path(str(script),run_name='__main__')
        return
    text=raw.decode('utf-8')
    print(f'CVD: checkpointed exact objective; {pixels} pair pixels, max {TILE_PIXELS} per tile',flush=True)
    transformed=once(text,'torch.from_numpy(np.ascontiguousarray(img_data)).float().cuda() / 255.0',
                     'torch.from_numpy(np.ascontiguousarray(img_data)).float() / 255.0')
    # The list is not used by the optimizer/output; don't hold dead autograd graphs.
    transformed=once(transformed,'  losses = []\n','')
    transformed=once(transformed,'    losses.append(loss)\n','')
    block='if __name__ == "__main__":\n'
    transformed=once(transformed,block,block+'  consistency_loss = _make_bounded_loss(_pinned_source, globals())\n')
    scope={'__file__':str(script),'__name__':'__main__','__package__':None,
           '_make_bounded_loss':make_loss,'_pinned_source':text}
    exec(compile(transformed,str(script),'exec'),scope)


if __name__=='__main__':
    main()
