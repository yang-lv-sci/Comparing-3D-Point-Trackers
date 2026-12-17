"""Configuration is explicit and model imports stay inside isolated workers."""
from dataclasses import dataclass, field
import csv
import json
import os
from pathlib import Path
import re
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_IDS = ('tapip3d', 'spatrackerv2', 'track4world', '4rc', 'point4d', 'mose3', 'arrow')
INFERENCE_MODEL_IDS = (*MODEL_IDS, 'pi4')
DOMAINS = ('adt', 'interaction', 'objects', 'embodied', 'po', 'dr')


def resolve_path(value):
    text = os.path.expandvars(os.path.expanduser(str(value)))
    if os.name != 'nt' and re.match(r'^[A-Za-z]:[\\/]', text):
        text = '/mnt/' + text[0].lower() + '/' + text[3:].replace('\\', '/')
    return Path(text)


def model_resources(settings):
    """Root containing weights/ and the corresponding integrity files."""
    return getattr(settings, 'model_resource_root', None) or settings.resource_root


def input_cache_path(settings):
    """Writable per-sample input cache; the dataset path need not be writable."""
    return getattr(settings, 'input_cache_root', None) or settings.resource_root/'cache/flow_labeling/inputs'


def _check_pi4_metadata(meta, source, weights):
    message = f'pi4: incomplete metadata in {meta}; use metadata_root pointing to the Pi4 version manifests'
    if not isinstance(source, dict) or not source.get('repo') or not re.fullmatch(r'[0-9a-f]{40}', str(source.get('commit', ''))):
        raise ValueError(message + ' (missing pinned source revision)')
    if len(weights) != 1 or weights[0]['relative_path'] != 'weights/Pi4/model.safetensors':
        raise ValueError(message + ' (expected one Pi4 model.safetensors row)')
    weight = weights[0]
    if (not weight.get('repo_id') or not re.fullmatch(r'[0-9a-f]{40}', weight.get('revision') or '')
            or not re.fullmatch(r'[0-9a-f]{64}', weight.get('sha256') or '')
            or not re.fullmatch(r'[1-9][0-9]*', weight.get('bytes') or '')):
        raise ValueError(message + ' (weight revision, bytes and SHA-256 are required)')


@dataclass
class ModelConfig:
    name: str
    repo: str
    commit: str
    source: Path
    python_executable: Path
    weights: list[dict]
    options: dict = field(default_factory=dict)


@dataclass
class Settings:
    resource_root: Path
    runtime_root: Path
    metadata_root: Path
    runs_root: Path
    reports_root: Path
    models: dict[str, ModelConfig]
    dataset_options: dict = field(default_factory=dict)
    model_resource_root: Path | None = None
    input_cache_root: Path | None = None

    @classmethod
    def from_file(cls, path):
        values = yaml.safe_load(Path(path).read_text(encoding='utf-8')) or {}
        resource = resolve_path(values['resource_root'])
        model_root = resolve_path(values['model_resource_root']) if values.get('model_resource_root') else None
        cache_root = resolve_path(values['input_cache_root']) if values.get('input_cache_root') else None
        runtime = resolve_path(values.get('runtime_root', '~/.cache/flow_labeling'))
        meta = resolve_path(values.get('metadata_root', PROJECT_ROOT/'metadata'))
        revisions = json.loads((meta/'code_revisions.json').read_text())
        with (meta/'model_weights.tsv').open(encoding='utf-8-sig') as handle:
            weights = list(csv.DictReader(handle, delimiter='\t'))
        folders = {'tapip3d': ['TAPIP3D'], 'spatrackerv2': ['SpatialTrackerV2_Front', 'SpatialTrackerV2_Offline'],
                   'track4world': ['Track4World'], '4rc': ['4RC'], 'point4d': ['Point4D'], 'mose3': ['MoSE3'], 'arrow': ['ARROW'],
                   'pi4': ['Pi4']}
        from .inference.native_execution import effective_model_options, resolve_native_execution
        models = {}
        overrides = values.get('models', {})
        for name in INFERENCE_MODEL_IDS:
            if name not in MODEL_IDS and name not in overrides:
                continue
            override = overrides.get(name, {})
            if not isinstance(override, dict):
                raise ValueError(f'{name}: models.{name} must be a mapping')
            selected = [row for row in weights if row['relative_path'].split('/')[1] in folders[name]]
            if name == 'pi4':
                _check_pi4_metadata(meta, revisions.get(name), selected)
            if name == 'tapip3d':
                selected += [row for row in weights if row['group'] == 'support']
            if name=='track4world':
                folder='weights/geometry/DA3NESTED-GIANT-LARGE-1.1'
                identity=(model_root or resource)/folder/'integrity.json'
                local_identity=json.loads(identity.read_text()) if identity.is_file() else {}
                selected += [dict(group='extra_support',relative_path=folder+'/model.safetensors',bytes='6759558100',
                    sha256='8ebe871a022ed58d2fc8fdfb2ebdb31d57b60fe39611c849095851a7b7c6020c',
                    repo_id='depth-anything/DA3NESTED-GIANT-LARGE-1.1',revision='b2359bdf726fb44ef62acca04d629dcf158053e7'),
                    dict(group='extra_support',relative_path=folder+'/config.json',bytes='3113',sha256='',
                    approved_local_sha256=local_identity.get('config_local_sha256'),
                    repo_id='depth-anything/DA3NESTED-GIANT-LARGE-1.1',revision='b2359bdf726fb44ef62acca04d629dcf158053e7')]
            snapshot = runtime/'snapshots'/name
            candidates = sorted(p for p in (runtime/'archives'/name/revisions[name]['commit']).glob('*') if p.is_dir() and (p/'.source.json').is_file())
            candidates += sorted(p for p in snapshot.glob('*'+revisions[name]['commit']) if p.is_dir())
            verified_source = runtime/'source'/name/revisions[name]['commit']
            git_source=runtime/'git_source'/name
            default_source = git_source if (git_source/'.git').exists() else (verified_source if (verified_source/'.source.json').is_file() else (candidates[0] if candidates else runtime/'repos'/name))
            options = override.get('options', {})
            if type(options) is not dict:
                raise ValueError(f'{name}: model options must be a mapping')
            if 'finite_extension' in options and (name != 'pi4' or options['finite_extension'] != 'edge-depth-ray-v1'):
                raise ValueError('finite_extension only supports pi4: edge-depth-ray-v1')
            options = effective_model_options(options, resolve_native_execution(name, options))
            models[name] = ModelConfig(name, revisions[name]['repo'], revisions[name]['commit'],
                resolve_path(override.get('source', default_source)),
                resolve_path(override.get('python', runtime/'envs'/name/'bin/python')), selected, options)
        return cls(resource, runtime, meta, resolve_path(values.get('runs_root', resource/'runs/baselines')),
                   resolve_path(values.get('reports_root', PROJECT_ROOT.parent/'results')), models, values.get('datasets', {}),
                   model_root, cache_root)
