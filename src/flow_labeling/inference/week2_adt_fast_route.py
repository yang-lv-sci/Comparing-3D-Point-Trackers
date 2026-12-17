"""Call from the metered worker AFTER verifying full input, leases, and attached routes.

Only explicitly opted-in 300x512x512 ADT uses a different path. All other
models/domains/routes go through the previous adapter without modifications.
"""


def predict(model,adapter,sample,*,enabled):
    import numpy as np
    if type(enabled) is not bool:raise ValueError('explicit boolean opt-in required')
    if (not enabled or sample.metadata.get('dataset')!='adt' or sample.video.shape!=(300,512,512,3)
            or model not in ('mose3','4rc','track4world')):return adapter.predict(sample)
    if sample.metadata.get('kind')!='formal' or sample.metadata.get('target_coordinate_frame')!='camera':
        raise ValueError('fast route requires verified full formal ADT input')
    revision=adapter.context.options.get('adt_speed_revision',1)
    if type(revision) is not int or revision not in (1,2):raise ValueError('invalid ADT route revision')
    export_camera = adapter.context.options.get('export_camera', False)
    if revision==2 and model=='4rc':
        from .arc4_adt_v2 import predict as sparse
        pred,detail=sparse(adapter,sample,export_camera=export_camera)
    elif revision==2 and model=='mose3':
        from .mose3_adt_speed import predict_mose3_adt_round2
        pred=predict_mose3_adt_round2(adapter,sample,export_camera=export_camera);detail={'shared_prefix':True,'static_motion':True}
    elif model=='mose3':
        from .mose3_adt_speed import predict_mose3_adt
        pred=predict_mose3_adt(adapter,sample,enabled=True); detail=dict(shared_prefix=True)
    elif model=='4rc':
        from .arc4_adt_speed import formal_scope
        n=len(np.unique(sample.queries[:,0]))
        if n<2:return adapter.predict(sample)
        with formal_scope(adapter,sample) as detail: pred=adapter.predict(sample)
        if detail!={'builds':1,'hits':n-1}:raise ValueError('4RC did not reuse exactly one video journal')
    else:
        from functools import partial
        from . import track4world_host_corr as host
        from .track4world_adt_speed import adt_correlations,select_adt_corr
        ordinary=host.HostCorrBlock
        if not isinstance(ordinary,type) or ordinary.__module__!=host.__name__:raise ValueError('unexpected correlation binding')
        # An isolated model process runs exactly one prediction, synchronously.
        with adt_correlations(sample) as detail:
            try:
                host.HostCorrBlock=partial(select_adt_corr,ordinary)
                if revision==2:
                    from .track4world_adt_v2 import adt_v2_scope
                    with adt_v2_scope(adapter,sample,enabled=True) as cache:pred=adapter.predict(sample)
                    detail['frame_cache']=cache
                else:pred=adapter.predict(sample)
            finally: host.HostCorrBlock=ordinary
    pred.metadata['adt_speed_route']={'model':model,'revision':revision,**detail};return pred
