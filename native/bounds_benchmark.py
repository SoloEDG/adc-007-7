"""Emit a deterministic bound-audit report: commit state, clipping and failure separation."""
import argparse
import hashlib
import json
import math
import platform
from pathlib import Path

from bounds import BoundViolation, bound_persistence, bounded_run, declared_bounds
from training import initialize, samples


def summarize(run):
    return {
        'initial_within_bounds': run['initial_within_bounds'],
        'initial_bound_touching': run['initial_bound_touching'],
        'sample_ids': run['sample_ids'],
        'sample_ids_sha256': run['sample_ids_sha256'],
        'microbatch_sizes': [len(chunk) for chunk in run['microbatches']],
        'bounds_sha256': run['bounds']['sha256'],
        'steps': [{
            'step': step['step'], 'status': step['status'],
            'parameter_sha256': step['parameter_sha256'],
            'sample_ids_sha256': step['sample_ids_sha256'],
            'bound_clipped': step['bound_clipped'],
            'bound_touching': step['bound_touching'],
            'clipped_indices': step['clipped_indices'],
            'changed': step['changed'], 'loss': step['loss'],
        } for step in run['steps']],
        'final_parameters': run['final_parameters'],
        'final_parameter_sha256': run['final_parameter_sha256'],
        'final_status': run['final_status'],
        'bound_limited_steps': run['bound_limited_steps'],
        'numerical_failure_steps': run['numerical_failure_steps'],
        'stalled_steps': run['stalled_steps'],
        'parameters_ever_clipped': run['parameters_ever_clipped'],
        'parameters_on_bound_at_end': run['parameters_on_bound_at_end'],
        'bound_persistence': bound_persistence(run),
    }


def segment_invariant(p, data, limits, steps, lr):
    """Same inputs split several ways must commit the same ledger and final state."""
    runs = [bounded_run(p, data, size, lr, limits, steps) for size in (1, 8, 16, 33)]
    first = runs[0]
    for run in runs[1:]:
        if run['sample_ids_sha256'] != first['sample_ids_sha256']:
            raise RuntimeError('sample ledger changed with segmentation')
        if run['final_parameter_sha256'] != first['final_parameter_sha256']:
            raise RuntimeError('committed parameters changed with segmentation')
        if [step['bound_clipped'] for step in run['steps']] != \
                [step['bound_clipped'] for step in first['steps']]:
            raise RuntimeError('clipping report changed with segmentation')
    return runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--samples', type=int, default=129)
    parser.add_argument('--microbatch', type=int, default=16)
    parser.add_argument('--steps', type=int, default=10)
    parser.add_argument('--learning-rate', type=float, default=.3)
    parser.add_argument('--margin', type=float, default=.01)
    parser.add_argument('--output', default='public/bounds-report.json')
    args = parser.parse_args()
    if args.samples <= 0 or args.microbatch <= 0 or args.steps <= 0:
        parser.error('positive samples, microbatch and step count required')
    if not (math.isfinite(args.learning_rate) and args.learning_rate >= 0):
        parser.error('finite nonnegative learning rate required')
    if not (math.isfinite(args.margin) and 0 < args.margin < 1):
        parser.error('margin must lie strictly between zero and one')
    p = initialize()
    data = samples(args.samples)

    lower = [v - args.margin for v in p['values']]
    upper = [v + args.margin for v in p['values']]
    tight = list(zip(lower, upper))
    # Decoy bounds that contain every possible proposal: clipping could hide a failure
    # if the kernel clipped before checking, so the report proves it does not.
    unreachable = [(-1e308, 1e308)] * len(p['values'])
    wide = [(v - 5., v + 5.) for v in p['values']]
    runs = segment_invariant(p, data, tight, args.steps, args.learning_rate)
    run = runs[0]
    if not all(lo <= value <= hi for step in run['steps']
               if step['status'] != 'numerical_failure'
               for value, (lo, hi) in zip(step['parameters'], tight)):
        raise RuntimeError('committed parameters escaped declared bounds')
    wide_run = bounded_run(p, data, args.microbatch, args.learning_rate, wide, args.steps)
    if wide_run['bound_limited_steps'] or wide_run['numerical_failure_steps']:
        raise RuntimeError('wide bound case should not clip or fail')

    outside = [(v - args.margin, v + args.margin) for v in p['values']]
    moved = {**p, 'values': [v + 1. for v in p['values']]}
    try:
        bounded_run(moved, data, args.microbatch, args.learning_rate, outside, 1)
        outside_case = {'rejected': False}
    except BoundViolation as failure:
        outside_case = {'rejected': True, 'error': str(failure)}

    # An extreme but finite target makes the squared residual itself nonfinite;
    # steps 0 and 1 must be rejected without committing any tentative clip.
    extreme = [(row[0], row[1], row[2] * 1e160) for row in data[:args.microbatch]]
    overflow = bounded_run(p, extreme, len(extreme), args.learning_rate, unreachable, 2)
    if overflow['numerical_failure_steps'] != [0, 1]:
        raise RuntimeError('expected numerical failures were not separated from clipping')
    if overflow['final_parameters'] != p['values'] or any(
            step['bound_clipped'] != [False] * len(p['values']) for step in overflow['steps']):
        raise RuntimeError('a numerical failure must carry state without clipping')
    if overflow['sample_ids'] != [row[0] for row in extreme]:
        raise RuntimeError('numerical failure changed the committed sample ledger')

    report = {
        'schema': 1,
        'engine': 'Python standard library CPU float64 bounded synchronous SGD audit',
        'environment': {'python': platform.python_version(), 'platform': platform.platform(),
                        'machine': platform.machine()},
        'workload': {'samples': args.samples, 'inputs': 8, 'hidden': 12,
                     'microbatch': args.microbatch, 'steps': args.steps,
                     'learning_rate': args.learning_rate, 'bound_margin': args.margin,
                     'seed_parameters': 7, 'seed_samples': 19},
        'bound_declaration': declared_bounds(tight, len(p['values'])),
        'inside_case': summarize(wide_run),
        'bound_limited_case': summarize(run),
        'segmentation_invariance': {
            'microbatch_sizes': [1, 8, 16, 33],
            'sample_ids_sha256': run['sample_ids_sha256'],
            'final_parameter_sha256': run['final_parameter_sha256'],
            'identical_committed_states': True,
        },
        'initial_outside_case': outside_case,
        'numerical_failure_case': {
            'reason': 'finite inputs, targets scaled by 1e160; residual squared and loss overflow; '
                      'each step rejected, never clipped, ledger preserved, even though the '
                      'declared bounds could contain any finite proposal',
            'extreme_sample_ids': overflow['sample_ids'],
            'numerical_failure_steps': overflow['numerical_failure_steps'],
            'final_status': overflow['final_status'],
            'final_parameter_sha256': overflow['final_parameter_sha256'],
            'parameters_unchanged': overflow['final_parameters'] == p['values'],
        },
        'source_sha256': {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                          for name in ('training.py', 'bounds.py', 'bounds_benchmark.py')},
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: v for k, v in report.items()
                      if k not in ('inside_case', 'bound_limited_case')}, indent=2))


if __name__ == '__main__':
    main()
