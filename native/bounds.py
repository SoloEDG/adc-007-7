"""Declared parameter bounds and multi-step audits separating clipping from numerical failure."""
import hashlib
import json
import math

from training import NumericalFailure, projected, train_step, validate


class BoundViolation(ValueError):
    """A declared bound is unusable, or an initial parameter starts outside it."""


def _plain(value):
    return type(value) in (int, float)


def normalize_bounds(limits, size):
    """Accept a lower/upper declaration as pairs or as a mapping; return validated pairs."""
    if isinstance(limits, dict) and set(limits) == {'lower', 'upper'}:
        lower, upper = limits['lower'], limits['upper']
        if not isinstance(lower, (list, tuple)) or not isinstance(upper, (list, tuple)):
            raise BoundViolation('parameter bounds must be finite lower <= upper intervals')
        intervals = list(zip(lower, upper))
    elif isinstance(limits, (list, tuple)):
        intervals = list(limits)
    else:
        raise BoundViolation('parameter bounds must be finite lower <= upper intervals')
    if len(intervals) != size:
        raise BoundViolation('parameter bounds must match parameter length')
    for interval in intervals:
        if not isinstance(interval, (list, tuple)) or len(interval) != 2:
            raise BoundViolation('parameter bounds must be finite lower <= upper intervals')
        lo, hi = interval
        if not (_plain(lo) and _plain(hi) and math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
            raise BoundViolation('parameter bounds must be finite lower <= upper intervals')
    return [(float(lo), float(hi)) for lo, hi in intervals]


def declared_bounds(limits, size):
    """Validate a bound declaration and snapshot it in JSON-ready form with a digest."""
    intervals = normalize_bounds(limits, size)
    lower = [lo for lo, _ in intervals]
    upper = [hi for _, hi in intervals]
    digest = hashlib.sha256(json.dumps([lower, upper], separators=(',', ':')).encode()).hexdigest()
    return {'lower': lower, 'upper': upper, 'sha256': digest}


def _digest(values):
    return hashlib.sha256(json.dumps(values, separators=(',', ':')).encode()).hexdigest()


def parameter_digest(values):
    """Stable digest of one committed parameter vector for cross-run review."""
    if not all(_plain(v) and math.isfinite(v) for v in values):
        raise BoundViolation('parameters to digest must be finite')
    return _digest(values)


def _touching(values, intervals):
    return [value == lo or value == hi for value, (lo, hi) in zip(values, intervals)]


def _outside(values, intervals):
    return [index for index, (value, (lo, hi)) in enumerate(zip(values, intervals))
            if value < lo or value > hi]


def check_initial(p, intervals):
    """Fail closed when the starting parameters are already outside declared bounds."""
    violations = _outside(p['values'], intervals)
    if violations:
        raise BoundViolation('initial parameters exceed declared bounds at indices '
                             + ', '.join(map(str, violations)))
    return p['values']


def bounded_step(p, data, microbatch=16, lr=.03, limits=None):
    """One update committed only if the resulting parameters satisfy declared bounds.

    Returns the same numerical result as train_step plus:
      parameters         committed (clipped) parameters, the only next state
      trial_parameters   unclipped SGD proposal, kept for review
      bound_clipped      per-parameter flag, True when the proposal crossed a bound
      bound_touching     per-parameter flag, True when the committed value is at a bound
      clipped_indices    indices where clipping happened
      status             'committed' or 'bound_limited'
      sample_ids         input order ledger, invariant under segmentation
    A nonfinite loss/output/gradient/update raises NumericalFailure before clipping.
    """
    intervals = normalize_bounds(limits, len(p['values']))
    check_initial(p, intervals)
    result = train_step(p, data, microbatch, lr)
    trial = result['parameters']
    committed, clipped = projected(trial, intervals)
    return {**result, 'trial_parameters': trial, 'parameters': committed,
            'parameter_sha256': _digest(committed),
            'bound_clipped': clipped, 'bound_touching': _touching(committed, intervals),
            'clipped_indices': [index for index, flag in enumerate(clipped) if flag],
            'status': 'bound_limited' if any(clipped) else 'committed'}


def bounded_run(p, data, microbatch=16, lr=.03, limits=None, steps=10):
    """Run sequential bounded updates; emit one reviewable state per step.

    The next step receives only the committed state of the previous step. When a
    step raises NumericalFailure, the previous committed parameters and ledger are
    carried forward unchanged and the step is reported as 'numerical_failure'.
    Clipping is reported as 'bound_limited', never as numerical failure, and a
    numerical failure is never rescued by clipping.
    """
    if not isinstance(steps, int) or isinstance(steps, bool) or steps <= 0:
        raise BoundViolation('positive integer step count required')
    if not isinstance(microbatch, int) or isinstance(microbatch, bool) or microbatch <= 0:
        raise BoundViolation('positive integer microbatch required')
    validate(p, data, lr)
    intervals = normalize_bounds(limits, len(p['values']))
    declared = declared_bounds(intervals, len(p['values']))
    start = check_initial(p, intervals)

    ledger = [identity for identity, _, _ in data]
    ledger_digest = _digest(ledger)
    records = []
    current = list(start)
    for step_index in range(steps):
        try:
            result = bounded_step({**p, 'values': current}, data, microbatch, lr, intervals)
        except NumericalFailure as failure:
            records.append({
                'step': step_index, 'status': 'numerical_failure',
                'error': str(failure),
                'parameters': list(current), 'trial_parameters': None,
                'parameter_sha256': _digest(current),
                'bound_clipped': [False] * len(current),
                'bound_touching': _touching(current, intervals),
                'clipped_indices': [], 'sample_ids': ledger,
                'sample_ids_sha256': ledger_digest,
                'changed': False, 'loss': None, 'previous_loss': records[-1]['loss'] if records else None,
            })
            continue
        trial = result['trial_parameters']
        committed = result['parameters']
        records.append({
            'step': step_index, 'status': result['status'],
            'parameters': committed, 'trial_parameters': trial,
            'parameter_sha256': _digest(committed),
            'bound_clipped': result['bound_clipped'],
            'bound_touching': result['bound_touching'],
            'clipped_indices': result['clipped_indices'],
            'sample_ids': result['sample_ids'],
            'sample_ids_sha256': _digest(result['sample_ids']),
            'changed': committed != current,
            'loss': result['loss'],
            'previous_loss': records[-1]['loss'] if records else None,
        })
        current = committed

    for record in records:
        if record['sample_ids'] != ledger:
            raise RuntimeError('committed sample ledger diverged from input order')
    return {
        'schema': 1,
        'bounds': declared,
        'initial_parameters': start,
        'initial_within_bounds': True,
        'initial_bound_touching': _touching(start, intervals),
        'sample_ids': ledger,
        'sample_ids_sha256': ledger_digest,
        'microbatches': [[row[0] for row in data[i:i + microbatch]]
                         for i in range(0, len(data), microbatch)],
        'steps': records,
        'final_parameters': current,
        'final_parameter_sha256': _digest(current),
        'final_status': records[-1]['status'],
        'bound_limited_steps': [r['step'] for r in records if r['status'] == 'bound_limited'],
        'numerical_failure_steps': [r['step'] for r in records if r['status'] == 'numerical_failure'],
        'stalled_steps': [r['step'] for r in records
                          if r['status'] == 'bound_limited' and not r['changed']],
        'parameters_ever_clipped': sorted({i for r in records for i in r['clipped_indices']}),
        'parameters_on_bound_at_end': [i for i, flag in enumerate(_touching(current, intervals)) if flag],
    }


def bound_persistence(run):
    """Per-parameter record of every step whose committed value sat on a bound."""
    intervals = [(lo, hi) for lo, hi in zip(run['bounds']['lower'], run['bounds']['upper'])]
    persistence = []
    for index, (lo, hi) in enumerate(intervals):
        on = [record['step'] for record in run['steps']
              if record['parameters'][index] == lo or record['parameters'][index] == hi]
        persistence.append({'index': index, 'lower': lo, 'upper': hi, 'on_bound_steps': on})
    return persistence
