"""Track4World-DA3 dense endpoint inference, never demo truncation or GT geometry."""
import json
from pathlib import Path
import numpy as np
from .base import Adapter, Blocked, cpu_numpy, parameters
from ...contracts import Prediction
from ...geometry import sample_dense, transform_points


def prepare_da3_source(source):
    """Build-time-only removal of one unused import absent from the published tree."""
    import ast
    tree=ast.parse(source)
    if any(isinstance(node,ast.Name) and node.id=='Pi3' for node in ast.walk(tree)):
        raise ValueError('Pi3 is referenced; cannot treat its import as optional')
    removed=set()
    for node in tree.body:
        if isinstance(node,ast.ImportFrom) and node.module=='track4world.nets.external.pi3.models.pi3':
            removed.update(range(node.lineno-1,node.end_lineno))
    return ''.join('\n' if index in removed else line for index,line in enumerate(source.splitlines(keepends=True)))


def disable_redundant_context_init(source):
    before='self.ctx_encoder = ConvNeXt(block_setting, stochastic_depth_prob=0.0, init_weights=True)'
    if source.count(before)!=1:raise ValueError('Unverified Track4World context initializer source')
    return source.replace(before,before.replace('init_weights=True','init_weights=False'))


def minimum_input_geometry(hw,queries):
    h,w=hw;q=np.asarray(queries,float).copy()
    if min(h,w)>=256:return (h,w),q
    scale=256/min(h,w)
    new_h=int(np.ceil(h*scale/64)*64);new_w=int(np.ceil(w*scale/64)*64)
    q[:,1]=(q[:,1]+.5)*new_w/w-.5;q[:,2]=(q[:,2]+.5)*new_h/h-.5
    return (new_h,new_w),q


def legacy_zdepth_source(source):
    import ast
    tree=ast.parse(source);lines=source.splitlines(keepends=True);offsets=[];total=0
    for line in lines:offsets.append(total);total+=len(line)
    replacements=[]
    for node in ast.walk(tree):
        if not isinstance(node,ast.keyword) or node.arg!='use_ray':continue
        if not isinstance(node.value,ast.Constant) or node.value.value is not False:
            raise ValueError('Non-z-depth ray semantics need a different verified geometry API')
        if node.lineno!=node.end_lineno:raise ValueError('Unverified multiline ray keyword')
        start=offsets[node.lineno-1]+node.col_offset;end=offsets[node.end_lineno-1]+node.end_col_offset
        replacements.append((start,end,'**{}'+' '*max(0,end-start-4)))
    for start,end,replacement in sorted(replacements,reverse=True):source=source[:start]+replacement+source[end:]
    return source


def verify_staged_coverage(required,initial,final):
    missing=set(required)-set(initial)-set(final)
    if missing:raise ValueError('uninitialized parameters after staged checkpoint load: '+str(sorted(missing)[:20]))
    return len(set(required))


class Track4WorldAdapter(Adapter):
    def load(self):
        from ..memory_profile import expect_configured_allocator, install_native_memory
        expect_configured_allocator('track4world', self.context.options)
        local=self.context.options.get('da3_path')
        if not local or not Path(local).is_dir():
            raise Blocked('missing_weights','Local DA3NESTED-GIANT-LARGE-1.1 directory required; checkpoint does not bypass constructor initialization')
        import torch
        from track4world.nets.external.depth_anything_3.api import DepthAnything3
        import importlib.util,sys,hashlib
        model_file=self.context.source/'track4world/nets/model.py'
        code=legacy_zdepth_source(disable_redundant_context_init(prepare_da3_source(model_file.read_text())))
        spec=importlib.util.spec_from_file_location('track4world.nets.model',model_file)
        module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module
        exec(compile(code,str(model_file),'exec'),module.__dict__)
        Track4World=module.Track4World
        self.runtime_patch_sha256=hashlib.sha256(code.encode()).hexdigest()
        from .base import construct_empty,load_local_safetensors
        original=DepthAnything3.from_pretrained
        def local_load(identifier,*args,**kwargs):
            if str(identifier) not in {'depth-anything/DA3NESTED-GIANT-LARGE-1.1',str(local)}:
                raise Blocked('missing_weights','Unapproved DA3 model initialization: '+str(identifier))
            config=json.loads((Path(local)/'config.json').read_text())
            backbone=construct_empty(lambda:DepthAnything3(**config))
            initial=load_local_safetensors(Path(local)/'model.safetensors')
            missing,unexpected=backbone.load_state_dict(initial,strict=False,assign=True)
            # Track4World adds anyview auxiliary heads absent from the upstream
            # geometry release. They must be supplied by its second checkpoint.
            if unexpected or any(not key.startswith('model.da3.head.scratch.output_conv2_aux.') for key in missing):
                raise Blocked('missing_weights','Unexpected DA3 checkpoint architecture mismatch: '+str((missing,unexpected)))
            self.initial_keys={'backbone.'+key for key in initial}
            return backbone.eval()
        DepthAnything3.from_pretrained=local_load
        try:
            config=json.loads((self.context.source/'track4world/config/eval/v1.json').read_text())
            self.model=Track4World(**config['model'],seqlen=16,use_3d=True,use_model='depthanythingv3')
        finally:
            DepthAnything3.from_pretrained=original
        state=torch.load(self.context.weight('Track4World/track4world_da3.pth'),map_location='cpu',weights_only=True)
        from .base import apply_staged_checkpoint
        apply_staged_checkpoint(self.model,state)
        remapped={key.replace('backbone.model.','backbone.model.da3.',1) if key.startswith('backbone.model.')
            and not key.startswith(('backbone.model.da3.','backbone.model.da3_metric.')) else key for key in state}
        verify_staged_coverage({name for name,_ in self.model.named_parameters()},self.initial_keys,remapped)
        if any(parameter.is_meta for parameter in self.model.parameters()):raise Blocked('missing_weights','Unloaded meta parameters remain after both checkpoints')
        self.model=self.model.eval().to(self.context.device)
        self.memory_modules=install_native_memory('track4world', self.model, self.context.source, self.context.options)
        self.parameter_count=parameters(self.model)

    def predict(self,sample):
        if getattr(self,'track4world_formal_infer',None) is not None:
            from ..track4world_formal import predict_formal
            return predict_formal(self,sample)
        import torch
        import torch.nn.functional as F
        t,h,w,_=sample.video.shape
        # Core token grids require multiples of64. Preserve pixels with right/bottom
        # replication instead of the demo's forced resize to640.
        video=torch.from_numpy(sample.video.copy()).permute(0,3,1,2).float()
        native_hw,native_queries=minimum_input_geometry((h,w),sample.queries)
        if native_hw!=(h,w):video=F.interpolate(video,size=native_hw,mode='bilinear',align_corners=False)
        native_h,native_w=native_hw
        video=F.pad(video,(0,(-native_w)%64,0,(-native_h)%64),mode='replicate')
        tracks=np.empty((t,len(sample.queries),3)); target=sample.metadata.get('target_coordinate_frame','camera0')
        for qtime in np.unique(sample.queries[:,0]).astype(int):
            ids=np.flatnonzero(sample.queries[:,0]==qtime)
            if qtime and target=='camera0':
                raise Blocked('protocol_unsupported','Nonzero dense anchors need verified global-gauge alignment for camera0 output')
            branches=[np.arange(qtime,t)]
            if qtime:branches.append(np.arange(qtime,-1,-1))
            for indices in branches:
                frames=video[indices].to(self.context.device)
                if len(frames)==1:frames=frames.repeat(2,1,1,1)
                with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                    output,_=self.model.infer(frames[None],iters=4,sw=None,is_training=False,tracking3d=True)
                dense=cpu_numpy(output[1]['flow_3d'])[0][:len(indices)]
                poses=cpu_numpy(output[0]['camera_poses'])
                if poses.ndim==4:poses=poses[0]
                if dense.ndim!=4 or dense.shape[-1]!=3 or poses.shape[-2:]!=(4,4):
                    raise Blocked('protocol_unsupported','Unverified Track4World endpoint/camera output shape')
                sampled=sample_dense(dense,native_queries[ids,1:])
                if target=='camera0':sampled=transform_points(sampled,np.linalg.inv(poses[0])@poses[:len(indices)])
                tracks[indices[:,None],ids[None,:]]=sampled
                del output, _, frames, dense, poses
        return self.checked(sample,Prediction(tracks,None,target,{'native_padding':[(-native_h)%64,(-native_w)%64],'minimum_input_hw':list(native_hw),
            'visibility':'not_exported_visconf_is_not_calibrated_visibility','output':'flow_3d endpoints, not displacement','runtime_source_sha256':self.runtime_patch_sha256,
            'runtime_source_patch':'omit unused unpublished Pi3 import + redundant ConvNeXt preload; strict staged coverage ensures final trained weights unchanged'}))
