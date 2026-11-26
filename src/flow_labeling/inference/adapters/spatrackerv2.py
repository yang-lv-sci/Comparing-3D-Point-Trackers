"""SpatialTrackerV2 RGB front-end + native offline core, preserving query identity."""
import numpy as np
from .base import Adapter,cpu_numpy,parameters,sequential_safetensors
from ...contracts import Prediction
from ...geometry import transform_points,merge_query_directions


POINT_ATTENTION_BATCH = 256
_TRACKREFINER_FORWARD_SHA256 = '2a7519a101e49700ab0ea85d07623b7c8be18dac4db2b8532ded851c1fc795a8'


def reduce_correlation_tiles(reduce_tile, *, frame_rows, points, row_budget=8192):
    """Keep only the 2D and 3D embeddings of each point tile, never raw patches."""
    tile_size = max(1, row_budget // frame_rows)
    if points <= tile_size:
        return reduce_tile(slice(0, points))

    corr2d = corr3d = None
    for start in range(0, points, tile_size):
        sl = slice(start, min(start + tile_size, points))
        emb2d, emb3d = reduce_tile(sl)
        if corr2d is None:
            corr2d = emb2d.new_empty((*emb2d.shape[:2], points, *emb2d.shape[3:]))
            corr3d = emb3d.new_empty((*emb3d.shape[:2], points, *emb3d.shape[3:]))
        corr2d[:, :, sl].copy_(emb2d)
        corr3d[:, :, sl].copy_(emb3d)
        del emb2d, emb3d
    return corr2d, corr3d


def _tiled_refiner_forward_source(source):
    from hashlib import sha256
    from textwrap import dedent, indent

    source = dedent(source).rstrip() + '\n'
    if sha256(source.encode()).hexdigest() != _TRACKREFINER_FORWARD_SHA256:
        raise ValueError('unexpected pinned SpatialTrackerV2 TrackRefiner3D.forward source')

    # Extract the native equations, moving only the frame-wide map deformation
    # out of the tile. Keep the per-level concatenations and refinement intact.
    loop = '        for i in range(self.corr_levels):\n'
    body = source.index(loop, source.index('        corr_embs = []\n')) + len(loop)
    deform = source.index('            residual_point_i = ', body)
    sample = source.index('            corr_point_map = ', deform)
    append = source.index('            corr_depth_embs.append(', sample)
    end = source.index('        corr_embs = torch.cat(', append)
    tile = source[body:deform] + source[sample:append]
    for name in ('coords_init', 'coords_proj_curr', 'coords_xyz_init', 'scale_est_query', 'shift_est_query'):
        tile = tile.replace(name, f'{name}[:, sl]')
    for pyramid in ('track_feat_support_pyramid', 'track_feat_support3d_pyramid', 'track_point_map_support_pyramid'):
        indexed = f'{pyramid}[i]'
        tile = tile.replace(indexed, f'{indexed}[..., sl, :]')
    tile = tile.replace('self.norm_xyz(point_map_pyramid_i)', 'point_map_norm_i')

    return source[:body] + source[deform:sample].rstrip() + '\n' + f'''\
            point_map_norm_i = self.norm_xyz(point_map_pyramid_i)
            del residual_point_i, point_map_pyramid_i

            def _correlation_tile(sl):
                N = sl.stop - sl.start
{indent(tile.rstrip(), '    ')}
                return corr_emb, corr_depth_emb * valid_mask

            corr_emb, corr_depth_emb = _flow_labeling_reduce_correlation_tiles(
                _correlation_tile, frame_rows=B * T, points=N)
            del point_map_norm_i
            corr_embs.append(corr_emb)
            corr_depth_embs.append(corr_depth_emb)
''' + source[end:]


def chunked_point_forward(forward, query, target, target_rel_pos, *, chunk_size=POINT_ATTENTION_BATCH):
    """Apply the pointwise CorrPointformer in chunks, preserving flattened order."""
    import torch
    if query.shape[0] <= chunk_size:
        return forward(query, target, target_rel_pos)
    outputs = []
    for start in range(0, query.shape[0], chunk_size):
        stop = start + chunk_size
        outputs.append(forward(query[start:stop], target[start:stop], target_rel_pos[start:stop]))
    return torch.cat(outputs, dim=0)


def memory_efficient_rope(tokens, positions, rope, *, token_chunk=16384):
    """Rotate fresh normalized Q/K in-place with the pinned pointwise operation."""
    feature_dim = tokens.shape[-1] // 2
    cos, sin = rope._compute_frequency_components(
        feature_dim, int(positions.max()) + 1, tokens.device, tokens.dtype)
    # Bound only the pointwise scratch: SDPA still receives the complete Q and K.
    for start in range(0, tokens.shape[-2], token_chunk):
        stop = start + token_chunk
        for axis, half in enumerate(tokens[..., start:stop, :].chunk(2, dim=-1)):
            half.copy_(rope._apply_1d_rope(half, positions[:, start:stop, axis], cos, sin))
    return tokens


class _FrontTaps:
    def __init__(self, depth_taps, last_camera_token):
        self.depth_taps = depth_taps
        self.last_camera_token = last_camera_token

    def __getitem__(self, index):
        if index != -1:
            raise IndexError('the pinned camera head reads only the final camera token')
        return self.last_camera_token


def compact_front_tokens(aggregator, images, depth_indices, expand_special):
    """Run the native attention blocks, keeping only head inputs on the host."""
    import torch
    if aggregator.training or aggregator.aa_block_size != 1 or tuple(aggregator.aa_order) != ('frame', 'global'):
        raise ValueError('unexpected pinned VGGT inference block layout')
    b, s, channels, h, w = images.shape
    normalized = (images - aggregator._resnet_mean) / aggregator._resnet_std
    patch_tokens = aggregator.patch_embed(normalized.view(b*s, channels, h, w))
    del normalized
    if isinstance(patch_tokens, dict):
        patch_tokens = patch_tokens['x_norm_patchtokens']
    tokens = torch.cat((expand_special(aggregator.camera_token, b, s),
                        expand_special(aggregator.register_token, b, s), patch_tokens), dim=1)
    del patch_tokens
    _, p, c = tokens.shape
    pos = None
    if aggregator.rope is not None:
        pos = aggregator.position_getter(b*s, h//aggregator.patch_size, w//aggregator.patch_size, device=images.device) + 1
        pos = torch.cat((pos.new_zeros(b*s, aggregator.patch_start_idx, 2), pos), dim=1)

    frame_idx = global_idx = 0
    taps = {}
    for layer in range(aggregator.aa_block_num):
        tokens, frame_idx, frame = aggregator._process_frame_attention(tokens, b, s, p, c, frame_idx, pos=pos)
        tokens, global_idx, global_ = aggregator._process_global_attention(tokens, b, s, p, c, global_idx, pos=pos)
        if layer in depth_indices:
            # Store the two halves without a full-sequence GPU concat. Restore
            # their native concat dtype in each of DPT's original frame chunks.
            taps[layer] = (frame[0].cpu(), global_[0].cpu())
        if layer == aggregator.aa_block_num - 1:
            camera = torch.cat((frame[0][:, :, :1], global_[0][:, :, :1]), dim=-1)
        del frame, global_
    return _FrontTaps(taps, camera), aggregator.patch_start_idx


def decode_depth_taps(native, saved, images, patch_start_idx, frames_chunk_size=8):
    """Restore the original depth-head batch of frames, one native chunk at a time."""
    import torch
    depth, conf = [], []
    for start in range(0, images.shape[1], frames_chunk_size):
        stop = start + frames_chunk_size
        taps = {layer: torch.cat(tuple(part[:, start:stop].to(images.device) for part in pair), dim=-1)
                for layer, pair in saved.depth_taps.items()}
        values, scores = native(taps, images[:, start:stop].contiguous(), patch_start_idx, frames_chunk_size=None)
        depth.append(values)
        conf.append(scores)
    return torch.cat(depth, dim=1), torch.cat(conf, dim=1)


def _query_rank_safe_forward_source(source):
    """Keep one uncertainty value per query, including a singleton window."""
    from textwrap import dedent

    source = dedent(source)
    native = 'pts_q_unc = sample_features5d(unc_metric[None], pts_q).squeeze()'
    if source.count(native) != 1:
        raise ValueError('unexpected pinned SpatialTrackerV2 query confidence selection')
    # A scalar boolean index adds a dimension to pts_q; a length-one mask
    # instead selects only along its actual query axis.
    return source.replace(native, native.replace('.squeeze()', '.reshape(pts_q.shape[2])'), 1)


def _configure_query_rank(tracker):
    from inspect import getsource
    from types import MethodType

    stream = tracker.spatrack
    native = stream.forward.__func__
    source = _query_rank_safe_forward_source(getsource(native))
    patched = {}
    exec(compile(source, '<SpatialTrackerV2 query-rank-safe forward>', 'exec'), native.__globals__, patched)
    stream.forward = MethodType(patched['forward'], stream)


def _configure_tracker_memory(tracker, chunk_size):
    from functools import partial
    from inspect import getsource
    from types import MethodType

    refiner = tracker.spatrack.Track3D
    corr = refiner.corr_transformer[0]
    if corr.__class__.__name__ != 'CorrPointformer' or corr.training:
        raise ValueError('unexpected pinned SpatialTrackerV2 correlation module')

    native = refiner.forward.__func__
    source = _tiled_refiner_forward_source(getsource(native))
    namespace = {**native.__globals__, '_flow_labeling_reduce_correlation_tiles': reduce_correlation_tiles}
    exec(compile(source, '<SpatialTrackerV2 tiled TrackRefiner3D.forward>', 'exec'), namespace)
    refiner.forward = MethodType(namespace['forward'], refiner)
    corr.forward = partial(chunked_point_forward, corr.forward, chunk_size=chunk_size)


def _configure_front_memory(front, expand_special):
    aggregator, depth_head = front.aggregator, front.depth_head
    native_depth = depth_head.forward
    indices = tuple(depth_head.intermediate_layer_idx)
    rope = aggregator.rope
    rope.forward = lambda tokens, positions: memory_efficient_rope(tokens, positions, rope)
    aggregator.forward = lambda images: compact_front_tokens(aggregator, images, indices, expand_special)
    depth_head.forward = lambda saved, images, patch_start_idx: decode_depth_taps(native_depth, saved, images, patch_start_idx)


def unpack_front_geometry(geometry,frames):
    points=cpu_numpy(geometry['points_map'])
    if points.ndim==5 and points.shape[0]==1:points=points[0]
    if points.ndim!=4 or points.shape[0]!=frames or points.shape[-1]!=3:
        raise ValueError('unexpected VGGT points_map time/batch shape: '+str(points.shape))
    depth=points[...,2]
    K=cpu_numpy(geometry['intrs']);poses=cpu_numpy(geometry['poses_pred'])
    if K.ndim==4 and K.shape[0]==1:K=K[0]
    if poses.ndim==4 and poses.shape[0]==1:poses=poses[0]
    uncertainty=cpu_numpy(geometry['unc_metric'])
    if uncertainty.shape==(1,*depth.shape,1):uncertainty=uncertainty[0,...,0]
    elif uncertainty.shape==(*depth.shape,1):uncertainty=uncertainty[...,0]
    elif uncertainty.shape==(1,*depth.shape):uncertainty=uncertainty[0]
    if K.shape!=(frames,3,3) or poses.shape!=(frames,4,4) or uncertainty.shape!=depth.shape:
        raise ValueError('VGGT depth/K/pose/uncertainty frame coverage mismatch')
    return depth,K,poses,uncertainty>.5


def invoke_native_tracker(tracker,video,depth,K,poses,uncertainty,queries):
    import torch
    arguments=dict(depth=torch.as_tensor(depth.copy(),dtype=torch.float32),intrs=torch.as_tensor(K.copy(),dtype=torch.float32),
        extrs=torch.as_tensor(poses.copy(),dtype=torch.float32),queries=queries,full_point=False,iters_track=4,
        query_no_BA=True,fixed_cam=False,stage=1,support_frame=len(video)-1,replace_ratio=0.)
    if len(video)<=tracker.S_wind:
        # Pinned Predictor.forward has ret assigned only for T>S_wind, whereas
        # SpaTrack2.forward_stream explicitly implements T<window_len.
        return tracker.spatrack.forward_stream(video,queries,T_org=len(video),depth=arguments['depth'],
            intrs=arguments['intrs'],extrs=arguments['extrs'],unc_metric_in=torch.as_tensor(uncertainty.copy(),dtype=torch.float32),
            window_len=tracker.S_wind,overlap_len=tracker.overlap,full_point=False,iters_track=4,
            query_no_BA=True,fixed_cam=False,stage=1,support_frame=len(video)-1,replace_ratio=0.)
    return tracker.forward(video,**arguments,unc_metric=uncertainty,fps=1)


class SpaTrackerAdapter(Adapter):
    def load(self):
        from models.SpaTrackV2.models.vggt4track.models.aggregator import slice_expand_and_flatten
        from models.SpaTrackV2.models.vggt4track.models.vggt_moe import VGGT4Track
        from models.SpaTrackV2.models.predictor import Predictor
        with sequential_safetensors():
            self.front=VGGT4Track.from_pretrained(str(self.context.weight('SpatialTrackerV2_Front')),local_files_only=True).eval().to(self.context.device)
            self.tracker=Predictor.from_pretrained(str(self.context.weight('SpatialTrackerV2_Offline')),local_files_only=True)
        self.tracker.eval();self.tracker.to(self.context.device)
        _configure_front_memory(self.front, slice_expand_and_flatten)
        chunk_size = self.context.options.get('tracker_point_batch', 256)
        if type(chunk_size) is not int or not 1 <= chunk_size <= 4096:
            raise ValueError('tracker_point_batch must be an integer in 1..4096')
        _configure_tracker_memory(self.tracker, chunk_size)
        _configure_query_rank(self.tracker)
        self.parameter_count=parameters(self.front,self.tracker.spatrack)

    def predict(self,sample):
        import torch
        from models.SpaTrackV2.models.vggt4track.utils.load_fn import preprocess_image
        video=torch.from_numpy(sample.video.copy()).permute(0,3,1,2).float()
        old_h,old_w=sample.video.shape[1:3]
        video=preprocess_image(video,target_size=self.context.options.get('front_size',518),keep_ratio=False)
        h,w=video.shape[-2:]
        queries=sample.queries.copy();queries[:,1]=(queries[:,1]+.5)*w/old_w-.5;queries[:,2]=(queries[:,2]+.5)*h/old_h-.5
        offload = self.context.options.get('offload_front', False)
        if type(offload) is not bool:
            raise ValueError('offload_front must be a boolean')
        if offload:
            self.front.to(self.context.device)
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            geometry=self.front(video[None].to(self.context.device)/255)
        depth,K,poses,uncertainty=unpack_front_geometry(geometry,len(sample.video))
        del geometry
        # Tracker input is host geometry; the front-end weights are no longer used.
        if offload:
            self.front.to('cpu')
        print('phase=spatrackerv2_geometry_done' + (' front_offloaded=cpu' if offload else ''),flush=True)
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            output=invoke_native_tracker(self.tracker,video,depth,K,poses,uncertainty,queries)
        t,n=len(sample.video),len(queries)
        c2w=cpu_numpy(output[0])[:t];camera=cpu_numpy(output[4])[:t,:n,:3]
        visible=cpu_numpy(output[6])[:t,:n].reshape(t,n)
        # The native result also holds dense geometry/diagnostics we do not use.
        del output
        if (queries[:,0]>0).any():
            reverse_queries=queries.copy();reverse_queries[:,0]=t-1-queries[:,0]
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                backward=invoke_native_tracker(self.tracker,video.flip(0),depth[::-1].copy(),K[::-1].copy(),
                    poses[::-1].copy(),uncertainty[::-1].copy(),reverse_queries)
            camera=merge_query_directions(camera,cpu_numpy(backward[4])[:t,:n,:3],queries)
            visible=merge_query_directions(visible,cpu_numpy(backward[6])[:t,:n].reshape(t,n),queries)
        target=sample.metadata.get('target_coordinate_frame','camera0')
        tracks=camera if target=='camera' else transform_points(camera,np.linalg.inv(c2w[0])@c2w)
        return self.checked(sample,Prediction(tracks,visible>.5,target,
            {'internal_hw':[h,w],'tail_padding':'native wrapper only for long windows','query_replacement_ratio':0.,'camera_to_world':c2w.tolist()}))
