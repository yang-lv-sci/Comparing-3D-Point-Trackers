"""Serial batch wall-time estimates, separate from prediction cost and identity."""
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
from math import isfinite
from pathlib import Path, PurePosixPath
from statistics import median
from struct import unpack
import sys
from threading import Event, RLock, Thread
from time import monotonic

from ..storage import atomic_json


def timing_group(model, domain, entry, resource_root):
    group = f'{model}/{domain}'
    if domain != 'embodied' or entry is None:
        return group
    frames = sorted(path for item in entry['source_files']
                    if (path := PurePosixPath(item['path'])).parent.name == 'frames'
                    and path.suffix.lower() == '.png' and path.stem.isdigit())
    if not frames:
        raise ValueError(f'Embodied timing group has no frozen RGB frames: {entry["path"]}')
    with (resource_root / frames[0]).open('rb') as image:
        header = image.read(24)
    if len(header) != 24 or header[:16] != b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR':
        raise ValueError(f'invalid frozen RGB PNG header: {frames[0]}')
    width, height = unpack('>II', header[16:24])
    return f'{group}/{width}x{height}-{"long" if len(frames) > 300 else "short"}'


def _seconds(value):
    return type(value) in (int, float) and isfinite(value) and value >= 0


def load_reference(path, groups):
    payload = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(payload, dict) or not isinstance(payload.get('timings'), list):
        raise ValueError('ETA reference must contain a timings list')
    rates = defaultdict(list)
    for row in payload['timings']:
        if not isinstance(row, dict):
            raise ValueError('ETA reference timing row must be an object')
        value = row.get('sample_wall_seconds')
        if row.get('status') != 'success' or not _seconds(value) or value == 0:
            continue
        fields = [row.get(field) for field in ('model', 'domain', 'sequence')]
        if not all(isinstance(field, str) and field and '/' not in field for field in fields):
            raise ValueError('ETA reference success row needs model, domain and sequence IDs')
        group = groups.get('/'.join(fields))
        if group is not None:
            rates[group].append(value)
    return dict(rates)


def _duration(seconds):
    minutes, second = divmod(round(seconds), 60)
    hours, minute = divmod(minutes, 60)
    if hours:
        return f'{hours}h{minute:02d}m'
    return f'{minute}m{second:02d}s' if minute else f'{second}s'


class RunProgress:
    """Historical durations are estimates only, never evidence to resume a prediction."""

    def __init__(self, path, groups, reference, *, previous=None, identity=None, phase='running',
                 clock=monotonic, utc_now=lambda: datetime.now(timezone.utc)):
        self.path = path
        self.identity = identity
        self.groups = groups
        self.reference = reference
        self.clock = clock
        self.utc_now = utc_now
        self.phase = phase
        self.lock = RLock()
        self.started = clock()
        self.active = None
        self.outcomes = {}
        previous = previous or {}
        self.elapsed_before = previous.get('elapsed_seconds', 0.)
        self.reused_seconds = previous.get('reused_wall_seconds', 0.)
        if not all(_seconds(value) for value in (self.elapsed_before, self.reused_seconds)):
            raise ValueError('invalid saved progress wall-clock totals')
        self.fresh_seconds = {case: value for case, value in previous.get('fresh_seconds', {}).items()
                              if case in groups and _seconds(value) and value > 0}
        # Restoring elapsed time and rates never restores completed case counts.

    def begin(self, case):
        with self.lock:
            self.active = case, self.clock(), self.utc_now()

    def finish(self, row):
        with self.lock:
            case, started, _ = self.active
            elapsed = self.clock() - started
            reused = row.get('prediction_reused', False)
            self.outcomes[case] = row['status'], reused, elapsed
            if reused:
                self.reused_seconds += elapsed
            elif row['status'] == 'success' and elapsed > 0:
                # Updating a sample for a rerun must not count the same case twice.
                self.fresh_seconds.pop(case, None)
                self.fresh_seconds[case] = elapsed
            self.active = None

    def _rates(self):
        fresh = defaultdict(list)
        for case, seconds in self.fresh_seconds.items():
            group = self.groups.get(case)
            if group is not None:
                fresh[group].append(seconds)
        rates = {}
        for group in sorted(set(self.groups.values())):
            samples = fresh[group][-5:]
            source = 'current_run' if samples else 'historical_reference'
            samples = samples or self.reference.get(group, [])
            rates[group] = {'seconds_per_task': median(samples) if samples else None,
                            'sample_count': len(samples), 'source': source if samples else None}
        return rates

    def snapshot(self):
        with self.lock:
            tick, now = self.clock(), self.utc_now()
            elapsed = self.elapsed_before + tick - self.started
            rates = self._rates()
            pending = self.groups.keys() - self.outcomes.keys()
            active = None
            known, unknown = 0., 0
            overrun_reserve = None
            if self.active is not None:
                case, started, utc_started = self.active
                model, domain, sequence = case.split('/', 2)
                active_elapsed = tick - started
                rate = rates[self.groups[case]]['seconds_per_task']
                over = rate is not None and active_elapsed >= rate
                if over:
                    # Approximate the remaining time by one more group median;
                    # do not mark the still-running case as complete.
                    overrun_reserve = rate
                if rate is None or over:
                    unknown += 1
                else:
                    known += rate - active_elapsed
                active = {'model': model, 'domain': domain, 'sequence': sequence,
                          'elapsed_seconds': active_elapsed, 'started_utc': utc_started.isoformat(),
                          'over_estimate': over}
                pending.remove(case)
            for case in pending:
                rate = rates[self.groups[case]]['seconds_per_task']
                if rate is None:
                    unknown += 1
                else:
                    known += rate
            failed = [case for case, (status, _, _) in self.outcomes.items() if status != 'success']
            eta = None if unknown else known
            # A failure prevents an all-success finish, not an estimate of the queue.
            live = self.phase in {'running', 'calibrating'}
            has_finish = eta is not None and not failed and live
            overrun_count = int(overrun_reserve is not None)
            queue_known = known + (overrun_reserve or 0.)
            queue_unknown = unknown - overrun_count
            has_work = bool(pending or active)
            queue_eta = (queue_known if live and not queue_unknown else None) if has_work else 0.
            return {'version': 1, 'identity': self.identity, 'phase': self.phase, 'updated_utc': now.isoformat(),
                    'total_tasks': len(self.groups), 'successful_tasks': len(self.outcomes) - len(failed),
                    'failed_tasks': len(failed), 'failure_cases': failed, 'pending_tasks': len(pending),
                    'reused_tasks': sum(reused for _, reused, _ in self.outcomes.values()),
                    'active': active, 'elapsed_seconds': elapsed, 'reused_wall_seconds': self.reused_seconds,
                    'known_remaining_seconds': known, 'unknown_tasks': unknown,
                    'eta_remaining_seconds': eta, 'eta_total_seconds': elapsed + eta if eta is not None else None,
                    'expected_finish_utc': (now + timedelta(seconds=eta)).isoformat() if has_finish else None,
                    'queue_eta_remaining_seconds': queue_eta,
                    'queue_expected_finish_utc': (now + timedelta(seconds=queue_eta)).isoformat()
                                                 if queue_eta is not None and has_work else None,
                    'queue_eta_known_work_seconds': queue_known, 'queue_eta_unknown_tasks': queue_unknown,
                    'queue_eta_overrun_tasks': overrun_count,
                    'timing_groups': rates, 'fresh_seconds': self.fresh_seconds.copy(),
                    'attempts': {case: {'status': status, 'prediction_reused': reused, 'wall_seconds': wall}
                                 for case, (status, reused, wall) in self.outcomes.items()}}

    @staticmethod
    def summary(state):
        text = (f"[{state['phase']}] 已成功 {state['successful_tasks']}/{state['total_tasks']}"
                f" | 失败 {state['failed_tasks']} | 已用 {_duration(state['elapsed_seconds'])}")
        if state['reused_tasks']:
            text += f" | 复用 {state['reused_tasks']}（累计校验/重评分 {_duration(state['reused_wall_seconds'])}）"
        active = state['active']
        if active:
            text += f" | 进行中 {active['model']}/{active['domain']}/{active['sequence']}"
            text += f" {_duration(active['elapsed_seconds'])}"
            if active['over_estimate']:
                text += '（超出估时）'
        queue_eta = state['queue_eta_remaining_seconds']
        live = state['phase'] in {'running', 'calibrating'}
        if queue_eta is not None:
            text += f" | 队列 ETA {_duration(queue_eta)}（不含补跑和出表）"
            if state['queue_eta_overrun_tasks']:
                text += f"（{state['queue_eta_overrun_tasks']} 段超出估时，按组中位用时预留）"
        elif live:
            text += (f" | 队列 ETA 待更新（已知剩余约 {_duration(state['queue_eta_known_work_seconds'])}"
                     f"，待计时 {state['queue_eta_unknown_tasks']} 段）")
        else:
            text += ' | 队列已停止'
        if state['queue_expected_finish_utc']:
            finish = datetime.fromisoformat(state['queue_expected_finish_utc']).astimezone()
            text += f" | 队列预计结束 {finish.strftime('%m-%d %H:%M %Z')}"
        if state['failed_tasks']:
            text += ' | 全批成功 ETA 待补跑'
        elif live and state['eta_total_seconds'] is not None:
            text += f" | 全批预计约 {_duration(state['eta_total_seconds'])}"
        if any(row['sample_count'] == 1 or row['source'] == 'historical_reference'
               for row in state['timing_groups'].values()):
            text += '（含单样本或历史估时）'
        return text

    def publish(self, phase=None, *, emit=True):
        with self.lock:
            if phase is not None:
                self.phase = phase
            state = self.snapshot()
            atomic_json(self.path, state)
            if emit:
                print(self.summary(state), file=sys.stderr, flush=True)

    @contextmanager
    def heartbeat(self, interval=30.):
        stopping = Event()

        def tick():
            while not stopping.wait(interval):
                self.publish()

        thread = Thread(target=tick, name='evaluation-eta', daemon=True)
        thread.start()
        try:
            yield
        finally:
            stopping.set()
            thread.join()
