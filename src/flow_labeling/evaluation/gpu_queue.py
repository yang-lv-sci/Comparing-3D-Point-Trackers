"""Dispatch audited cases on explicit, disjoint UUIDs. Only the parent publishes progress."""
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime, timezone
import multiprocessing
import os
import subprocess

from ..inference.native_execution import _full_uuid
from ..storage import atomic_json


def pool_uuids(value, native, *, check_devices=False):
    uuids = [_full_uuid(u.strip()) for u in value.split(',')]
    if None in uuids or len(set(uuids)) != len(uuids) or not 1 <= len(uuids) <= 7:
        raise ValueError('--gpu-uuids requires 1–7 distinct full GPU UUIDs')
    if 'FLOW_LABELING_GPU_UUID' in os.environ:
        raise ValueError('a worker with a fixed GPU assignment cannot coordinate the pool')
    if 'CUDA_VISIBLE_DEVICES' in os.environ:
        visible = {_full_uuid(u) for u in os.environ['CUDA_VISIBLE_DEVICES'].split(',')}
        if None in visible or not set(uuids) <= visible:
            raise ValueError('GPU pool is outside the inherited CUDA visibility restriction')
    for plan in native.values():
        if not set(plan['gpu_uuids']) <= set(uuids):
            raise ValueError('native team must be contained in --gpu-uuids')
    if check_devices:
        try:
            output = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'],
                                             text=True, timeout=15)
        except subprocess.SubprocessError as error:
            raise ValueError('cannot verify physical GPU mapping') from error
        physical = {int(i): _full_uuid(u.strip()) for i, u in (line.split(',') for line in output.splitlines())}
        if not set(uuids) <= {u for i, u in physical.items() if 1 <= i <= 7}:
            raise ValueError('5090 pool must use physical GPU 1–7 only')
    return uuids


def _dispatch(settings, root, case, resume, metrics, team, native):
    # This is a spawned CPU coordinator, never a thread in the CLI process.
    from .runner import dispatch_suite_case
    from ..inference.adapters.base import Blocked
    from ..inference.native_team_runtime import native_leases
    from contextlib import nullcontext
    os.environ.update(CUDA_VISIBLE_DEVICES=','.join(team), FLOW_LABELING_GPU_UUID=team[0])
    # Native workers acquire their own team leases after input verification.
    try:
        with nullcontext() if native else native_leases(settings.runtime_root, team):
            return dispatch_suite_case(settings, root, case, resume=resume, metrics=metrics)
    except Blocked as error:
        # Lease contention occurs outside run_one. Do not touch another owner's case directory.
        model, domain, sequence = case.key
        return dict(model=model, domain=domain, sequence=sequence, expected_sequences=case.expected,
                    kind='formal', status=error.status, reason=str(error), assigned_gpu_uuids=team)


def pool_phase(records):
    if not records or any(row.get('status') != 'success' for row in records):
        return 'incomplete'
    counts = {}
    for row in records:
        cell = row['model'], row['domain']
        counts.setdefault(cell, set()).add(row['sequence'])
    if any(len(counts[row['model'], row['domain']]) != row.get('expected_sequences') for row in records):
        return 'partial'
    return 'completed'


def run_pool(settings, root, cases, *, uuids, native, resume, metrics):
    remaining = list(enumerate(cases))
    running = {}
    records = [None] * len(cases)
    done = success = 0

    def publish(phase):
        atomic_json(root/'progress.json', {
            'phase': phase, 'updated_utc': datetime.now(timezone.utc).isoformat(),
            'total_tasks': len(cases), 'successful_tasks': success, 'failed_tasks': done-success,
            'active_cases': [{'case': cases[i].key, 'gpu_uuids': team} for i, team in running.values()],
            'pending_tasks': len(remaining), 'gpu_uuids': uuids,
        })

    try:
        with ProcessPoolExecutor(max_workers=len(uuids), mp_context=multiprocessing.get_context('spawn')) as pool:
            while remaining or running:
                busy = {u for _, team in running.values() for u in team}
                pending = []
                for i, case in remaining:
                    plan = native.get(case.model)
                    team = plan['gpu_uuids'] if plan else [u for u in uuids if u not in busy][:1]
                    if not team or busy.intersection(team):
                        pending.append((i, case))
                        continue
                    busy.update(team)
                    job = pool.submit(_dispatch, settings, root, case, resume, metrics, team, bool(plan))
                    running[job] = (i, team)
                remaining = pending
                if not running:
                    raise RuntimeError('no eligible team for pending cases')
                publish('running')
                finished, _ = wait(running, timeout=30, return_when=FIRST_COMPLETED)
                for job in finished:
                    i, team = running.pop(job)
                    row = job.result()
                    records[i] = row
                    success += row['status'] == 'success'
                    done += 1
    except BaseException:
        publish('interrupted')
        raise
    publish(pool_phase(records))
    return records
