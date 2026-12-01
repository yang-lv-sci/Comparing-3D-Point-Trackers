"""Attach only the three verified post-load routes to formal prediction."""


def attach_formal_model(model, adapter, *, team, policy, device):
    if model in ('mose3','4rc'):
        from .week2_long_context import attach_loaded_model
        return attach_loaded_model(model,adapter,leases=team,policy=policy)
    if model!='track4world':raise ValueError('unexpected formal native route')
    from .track4world_context_tiles import install_context_tiles
    from .track4world_formal import bind_original_directions

    stages=getattr(adapter,'memory_modules',{})
    if (stages.get('host_da3_consumer_scopes')!=1 or stages.get('host_metric_consumer_scopes')!=1
            or stages.get('tiled_multiview_backbones')!=2):
        raise ValueError('formal Track4World requires both pinned DA3 host stages')
    ctx=[]; branches=[]; source=adapter.context.source
    if install_context_tiles(adapter.model,source,frames_per_tile=4,evidence=ctx)!=1:
        raise ValueError('formal Track4World did not attach its native context route')
    adapter.track4world_formal_infer=bind_original_directions(adapter.model,source,device=device,evidence=branches)
    return {'context':ctx,'geometry_and_flow':branches}


def check_formal_prediction(model,prediction,sample,routes,cost):
    t,h,w,_=sample['shape']; n=sample['queries']
    if (prediction.tracks.shape!=(t,n,3) or prediction.coordinate_frame!=sample['target']
            or (model=='mose3' and (prediction.visibility is None or prediction.visibility.shape!=(t,n)))
            or (model!='mose3' and prediction.visibility is not None) or not routes or not cost['peak_by_uuid']):
        raise ValueError('incomplete native trajectories, visibility or cost receipt')
    if model!='track4world':return
    directions=prediction.metadata['native_anchor_directions']
    wanted=[]
    for a in sample['query_times']:
        if a<t-1:wanted.append((a,list(range(a,t))))
        if a:wanted.append((a,list(range(a,-1,-1))))
    if not directions or [(d['anchor'],d['input_frames']) for d in directions]!=wanted:
        raise ValueError('formal Track4World directions differ from the frozen anchors')
    geometry=routes['geometry_and_flow']
    expected_context=[]
    if len(geometry)!=len(directions):raise ValueError('missing a native geometry and flow branch')
    ph,pw=h+(-h)%64,w+(-w)%64
    for d,r in zip(directions,geometry):
        frames=d['input_frames']; k=len(frames); pair=k==2
        groups=[[lo,min(lo+128,k)] for lo in range(0,k,128)]
        wins=[] if pair else [[i,0 if i==0 else i+8,min(i+16,k)] for i in range(0,max(0,k-16)+8,8)]
        if (d['target_frames']!=(frames[1:] if pair else frames) or r['groups']!=groups or r['windows']!=wins
                or r.get('pair_target_index')!=(1 if pair else None) or r['pose_shape']!=[k,4,4]
                or r['endpoint_shape']!=[1,1 if pair else k,ph,pw,3]):
            raise ValueError('incomplete original directional Track4World geometry or window coverage')
        expected_context.extend(hi-lo for lo,hi in groups)
    if len(routes['context'])!=len(expected_context):raise ValueError('missing native context groups for a real branch')
    for n,row in zip(expected_context,routes['context']):
        if (row['frames']!=n or row['tile_frames']!=[4]*(n//4)+([n%4] if n%4 else [])
                or row['output_shape']!=[n,384,ph//8,pw//8]):
            raise ValueError('incomplete original frame-independent Track4World context')
