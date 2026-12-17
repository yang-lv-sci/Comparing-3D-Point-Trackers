"""Strict experiment selection, separate from machine paths and immutable protocols."""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import yaml
from .config import PROJECT_ROOT,MODEL_IDS,INFERENCE_MODEL_IDS,DOMAINS
from .evaluation.selection import metric_selection

PROTOCOLS={'adt':'tapvid3d_median_depth_adaptive','interaction':'tapip3d_compatible',
           'objects':'tapip3d_compatible','embodied':'tapip3d_compatible',
           'po':'arrow_worldtrack_median','dr':'arrow_worldtrack_median'}
REQUIREMENTS=('complete_expected_sequence_coverage','verified_source_and_weight_identity',
              'official_metric_parity','no_synthetic_or_smoke_inputs')


class UniqueLoader(yaml.SafeLoader):
    pass


def _mapping(loader,node):
    result={}
    for key_node,value_node in node.value:
        key=loader.construct_object(key_node)
        if key in result:raise ValueError('duplicate YAML key: '+str(key))
        result[key]=loader.construct_object(value_node)
    return result


UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,_mapping)


def choose(values,allowed,label):
    if isinstance(values,str):values=list(allowed) if values=='all' else values.split(',')
    if not isinstance(values,(list,tuple)) or not values or any(not isinstance(x,str) for x in values):
        raise ValueError(label+' must be a nonempty list')
    if len(set(values))!=len(values):raise ValueError('duplicate '+label)
    if set(values)-set(allowed):raise ValueError('unknown '+label+': '+','.join(sorted(set(values)-set(allowed))))
    return tuple(values)


@dataclass(frozen=True)
class SuiteConfig:
    path: Path
    sha256: str
    models: tuple
    domains: tuple
    metrics: tuple
    protocols: dict

    def resolve(self,*,models=None,domains=None,limit=None):
        if limit is not None and (type(limit) is not int or limit<=0):raise ValueError('limit must be a positive integer')
        selected_models=self.models if models is None else choose(models,MODEL_IDS if models == 'all' and 'pi4' not in self.models else INFERENCE_MODEL_IDS,'models')
        selected_domains=self.domains if domains is None else choose(domains,DOMAINS,'domains')
        overrides={}
        if models is not None:overrides['models']=list(selected_models)
        if domains is not None:overrides['domains']=list(selected_domains)
        if limit is not None:overrides['limit']=limit
        return {'format':1,'yaml_path':str(self.path),'yaml_sha256':self.sha256,
                'models':list(selected_models),'domains':list(selected_domains),'metrics':list(self.metrics),
                'protocols':{domain:PROTOCOLS[domain] for domain in selected_domains},'limit':limit,'overrides':overrides}


def load_suite(name_or_path='public_baselines'):
    path=Path(name_or_path)
    if path.suffix not in ('.yaml','.yml') and len(path.parts)==1:path=PROJECT_ROOT/'configs/suites'/(str(path)+'.yaml')
    payload=path.read_bytes()
    try:values=yaml.load(payload.decode('utf8'),Loader=UniqueLoader)
    except yaml.YAMLError as error:raise ValueError('invalid suite YAML: '+str(error)) from error
    if not isinstance(values,dict):raise ValueError('suite YAML must be a mapping')
    allowed={'models','domains','metrics','protocols','formal_results_require'}
    unknown=set(values)-allowed
    if unknown:raise ValueError('unknown suite keys: '+','.join(sorted(unknown)))
    for key in ('models','domains','metrics','protocols'):
        if key not in values:raise ValueError('missing suite key: '+key)
    for key in ('models','domains','metrics'):
        if not isinstance(values[key],list):raise ValueError(key+' must be a nonempty YAML list')
    models=choose(values['models'],INFERENCE_MODEL_IDS,'models');domains=choose(values['domains'],DOMAINS,'domains')
    metrics=metric_selection(values['metrics']);protocols=values['protocols']
    if not isinstance(protocols,dict) or set(protocols)-set(DOMAINS):raise ValueError('unknown protocol domain')
    if any(domain not in protocols for domain in domains):raise ValueError('missing protocol for a selected domain')
    if any(value!=PROTOCOLS[domain] for domain,value in protocols.items()):raise ValueError('protocol differs from fixed public scoring implementation')
    if 'formal_results_require' in values and values['formal_results_require']!=list(REQUIREMENTS):
        raise ValueError('formal result requirements are fixed, not configurable bypasses')
    return SuiteConfig(path.resolve(),hashlib.sha256(payload).hexdigest(),models,domains,metrics,protocols)
