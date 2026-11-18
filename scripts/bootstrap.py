"""Print or execute explicit uv package-install commands only.

This script does not create Python startup hooks, .pth files, shell profiles,
system configuration, model/data downloads or upstream shell-script execution.
"""
import argparse
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import yaml

PROJECT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',required=True)
    parser.add_argument('--runtime-root',default=str(Path.home()/'.cache/flow_labeling'))
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    recipes=yaml.safe_load((PROJECT/'environments/models.yaml').read_text())
    if args.model not in recipes:parser.error('unknown model')
    recipe=recipes[args.model];runtime=Path(args.runtime_root).expanduser()
    uv=shutil.which('uv') or str(Path.home()/'.local/bin/uv')
    env=runtime/'envs'/args.model;python=env/'bin/python'
    commands=[]
    if not python.exists():commands.append([uv,'venv','--python',recipe['python'],str(env)])
    if 'torch' in recipe:
        commands.append([uv,'pip','install','--python',str(python),'torch=='+recipe['torch'],'torchvision','--index-url',recipe['cuda_index']])
    constraints=['torch=='+recipe['torch']] if 'torch' in recipe else []
    commands.append([uv,'pip','install','--python',str(python),*constraints,*recipe['requirements']])
    commands.append([uv,'pip','install','--python',str(python),'--no-deps','-e',str(PROJECT)])
    for command in commands:
        print(shlex.join(command),flush=True)
        if args.execute:subprocess.run(command,check=True)
    if recipe.get('build_required'):
        print('MANUAL_BUILD_OR_LOCAL_DEPENDENCIES: '+json.dumps(recipe['build_required']))
    return 0


if __name__=='__main__':raise SystemExit(main())
