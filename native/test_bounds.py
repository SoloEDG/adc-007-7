import unittest

from bounds import (BoundViolation, bound_persistence, bounded_run,
                    bounded_step, declared_bounds, parameter_digest)
from training import NumericalFailure, initialize, samples, train_step


def _inside(values, limits):
    return all(lo <= value <= hi for value, (lo, hi) in zip(values, limits))


class BoundDeclarationTests(unittest.TestCase):
    def test_declaration_snapshots_and_rejects_invalid_intervals(self):
        p = initialize(2, 3, 4)
        limits = [(v - .1, v + .1) for v in p['values']]
        declared = declared_bounds(limits, len(p['values']))
        self.assertEqual(declared['lower'], [lo for lo, _ in limits])
        self.assertEqual(declared['upper'], [hi for _, hi in limits])
        self.assertEqual(len(declared['sha256']), 64)
        # Mapping and pair forms declare the same bounds.
        self.assertEqual(declared_bounds({'lower': declared['lower'], 'upper': declared['upper']},
                                         len(p['values'])), declared)
        for bad in (
            limits[:-1],
            [(0., -1.)] + limits[1:],
            [(float('nan'), 1.)] + limits[1:],
            [(0., float('inf'))] + limits[1:],
            [(True, 1.)] + limits[1:],
            'not intervals',
        ):
            with self.assertRaises(BoundViolation):
                declared_bounds(bad, len(p['values']))

    def test_equal_lower_and_upper_is_a_single_point(self):
        p = initialize(1, 1, 3)
        limits = [(v, v) for v in p['values']]
        self.assertEqual(len(declared_bounds(limits, len(p['values']))['lower']), len(p['values']))
        step = bounded_step(p, samples(2, 1, 1), 2, .1, limits)
        self.assertEqual(step['parameters'], p['values'])
        self.assertEqual(step['status'], 'bound_limited')
        self.assertTrue(all(step['bound_clipped']))


class BoundedStepTests(unittest.TestCase):
    # tanh(0)=0, derivative=1: proposal is [-4, -1, 2, .5] exactly.
    p = {'inputs': 1, 'hidden': 1, 'values': [0., 0., 2., 1.]}
    data = [(0, [3.], 0.), (1, [5.], 0.)]

    def test_within_bounds_matches_unbounded_update(self):
        limits = [(-10., 10.)] * 4
        for size in (1, 2, 5):
            bounded = bounded_step(self.p, self.data, size, .25, limits)
            unbounded = train_step(self.p, self.data, size, .25)
            self.assertEqual(bounded['parameters'], unbounded['parameters'])
            self.assertEqual(bounded['status'], 'committed')
            self.assertEqual(bounded['bound_clipped'], [False] * 4)
            self.assertEqual(bounded['bound_touching'], [False] * 4)
            self.assertTrue(_inside(bounded['parameters'], limits))

    def test_exactly_touching_a_bound_is_not_clipped(self):
        # Proposal[0] is exactly -4; declare that bound and expect no clipping.
        limits = [(-4., 4.), (-10., 10.), (-10., 10.), (-10., 10.)]
        step = bounded_step(self.p, self.data, 1, .25, limits)
        self.assertEqual(step['parameters'], [-4., -1., 2., .5])
        self.assertEqual(step['status'], 'committed')
        self.assertEqual(step['bound_clipped'], [False] * 4)
        self.assertEqual(step['bound_touching'], [True, False, False, False])
        self.assertEqual(step['clipped_indices'], [])

    def test_crossing_a_bound_clips_and_commits(self):
        # Index 2 starts and stays exactly on its upper bound: touching, not clipped.
        limits = [(-3., 3.), (-10., 10.), (1.5, 2.), (.1, 2.)]
        step = bounded_step(self.p, self.data, 2, .25, limits)
        self.assertEqual(step['trial_parameters'], [-4., -1., 2., .5])
        self.assertEqual(step['parameters'], [-3., -1., 2., .5])
        self.assertEqual(step['status'], 'bound_limited')
        self.assertEqual(step['bound_clipped'], [True, False, False, False])
        self.assertEqual(step['clipped_indices'], [0])
        self.assertEqual(step['bound_touching'], [True, False, True, False])
        self.assertTrue(_inside(step['parameters'], limits))
        # The committed state, not the proposal, is what a next step must consume.
        nxt = bounded_step({**self.p, 'values': step['parameters']}, self.data, 2, .25, limits)
        self.assertTrue(_inside(nxt['parameters'], limits))
        self.assertNotEqual(nxt['parameters'], step['trial_parameters'])

    def test_initial_state_outside_bounds_fails_closed(self):
        limits = [(-1., 1.)] * 4
        p = {**self.p, 'values': [2., 0., 2., 1.]}
        for run in (lambda: bounded_step(p, self.data, 1, .25, limits),
                    lambda: bounded_run(p, self.data, 1, .25, limits, 3)):
            with self.assertRaises(BoundViolation):
                run()
        # An unusable declaration is rejected before any arithmetic runs.
        with self.assertRaises(BoundViolation):
            bounded_step(p, self.data, 1, .25, [(-3., 3.)] * 3)

    def test_numerical_failure_is_not_rescued_by_clipping(self):
        limits = [(-1., 1.)] * 4
        wide = [(-3., 3.)] * 4
        with self.assertRaises(NumericalFailure):
            bounded_step(self.p, self.data, 1, 1e308, wide)
        # Finite loss, finite gradients, nonfinite SGD proposal: rejected, not clipped.
        finite_start = {'inputs': 1, 'hidden': 1, 'values': [0., 0., 2., 1.]}
        with self.assertRaises(NumericalFailure):
            bounded_step(finite_start, [(0, [3.], 0.)], 1, 5e307, wide)


class BoundedRunTests(unittest.TestCase):
    def test_long_run_reports_states_ledger_and_bound_persistence(self):
        p = initialize(2, 3, 1)
        data = samples(5, 2, 1)
        limits = [(v - .1, v + .1) for v in p['values']]
        run = bounded_run(p, data, 2, .5, limits, 12)
        self.assertEqual(run['initial_within_bounds'], True)
        self.assertEqual(run['numerical_failure_steps'], [])
        self.assertTrue(run['bound_limited_steps'])
        ledger = [identity for identity, _, _ in data]
        self.assertEqual(run['sample_ids'], ledger)
        for step in run['steps']:
            self.assertEqual(step['sample_ids'], ledger)
            self.assertEqual(step['sample_ids_sha256'], run['sample_ids_sha256'])
            self.assertTrue(_inside(step['parameters'], limits))
        # Every step's committed state is the only input to the following step.
        replay = p['values']
        for step in run['steps']:
            again = bounded_step({**p, 'values': replay}, data, 2, .5, limits)
            self.assertEqual(again['parameters'], step['parameters'])
            self.assertEqual(again['parameter_sha256'], step['parameter_sha256'])
            replay = again['parameters']
        self.assertEqual(replay, run['final_parameters'])
        self.assertEqual(run['final_parameter_sha256'],
                         parameter_digest(run['final_parameters']))
        self.assertEqual([len(mb) for mb in run['microbatches']], [2, 2, 1])
        persistence = bound_persistence(run)
        self.assertEqual(len(persistence), len(p['values']))
        for item in persistence:
            self.assertEqual(
                item['on_bound_steps'],
                [s['step'] for s in run['steps']
                 if s['parameters'][item['index']] in (item['lower'], item['upper'])])
        self.assertEqual(run['parameters_on_bound_at_end'],
                         [i['index'] for i in persistence if i['on_bound_steps']])

    def test_segmentation_does_not_change_committed_ledger_or_state(self):
        p = initialize(3, 5, 7)
        data = samples(11, 3, 9)
        limits = [(v - .002, v + .002) for v in p['values']]
        runs = [bounded_run(p, data, size, .5, limits, 6) for size in (1, 3, 7, 11, 20)]
        for run in runs[1:]:
            self.assertEqual(run['sample_ids_sha256'], runs[0]['sample_ids_sha256'])
            self.assertEqual(run['final_parameter_sha256'], runs[0]['final_parameter_sha256'])
            self.assertEqual(run['final_status'], runs[0]['final_status'])
            self.assertEqual([s['bound_clipped'] for s in run['steps']],
                             [s['bound_clipped'] for s in runs[0]['steps']])
            self.assertEqual([step['loss'] for step in run['steps']],
                             [step['loss'] for step in runs[0]['steps']])
            self.assertEqual(sum(map(len, run['microbatches'])), 11)
        self.assertEqual(runs[0]['sample_ids'], list(range(11)))

    def test_numerical_failure_carries_state_and_separates_from_clipping(self):
        p = {'inputs': 1, 'hidden': 1, 'values': [0., 0., 2., 1.]}
        data = [(0, [3.], 0.), (1, [5.], 0.)]
        # Step 0 clips only the bias proposal .5 up to .6 and commits.
        touched = bounded_run(p, data, 2, .25, [(-4., 4.), (-4., 4.), (1.5, 2.), (.6, 1.)], 2)
        self.assertEqual(touched['steps'][0]['status'], 'bound_limited')
        self.assertEqual(touched['steps'][0]['parameters'], [-4., -1., 2., .6])
        self.assertEqual(touched['numerical_failure_steps'], [])
        # A finite setting can still overflow; each attempt is rejected, not clipped.
        wide = [(-3., 3.)] * 4
        failed = bounded_run(p, data, 2, 1e308, wide, 3)
        self.assertEqual(failed['numerical_failure_steps'], [0, 1, 2])
        for step in failed['steps']:
            self.assertEqual(step['parameters'], p['values'])
            self.assertEqual(step['bound_clipped'], [False] * 4)
            self.assertEqual(step['sample_ids'], [row[0] for row in data])
            self.assertEqual(step['trial_parameters'], None)
        self.assertEqual(failed['final_status'], 'numerical_failure')
        # Failure is distinct from a step that clips but cannot improve.
        stalled = bounded_run(p, data, 2, .25, [(v, v) for v in p['values']], 3)
        self.assertEqual(stalled['numerical_failure_steps'], [])
        self.assertEqual(stalled['bound_limited_steps'], [0, 1, 2])
        self.assertEqual(stalled['stalled_steps'], [0, 1, 2])
        self.assertEqual(stalled['final_parameters'], p['values'])

    def test_invalid_run_arguments_do_not_start_training(self):
        p = initialize(2, 3, 1)
        data = samples(2, 2, 1)
        limits = [(-1., 1.)] * len(p['values'])
        for kwargs in (
            {'steps': 0}, {'steps': -1}, {'steps': True},
            {'microbatch': 0}, {'microbatch': 1.5},
        ):
            with self.assertRaises(BoundViolation):
                bounded_run(p, data, limits=limits, **kwargs)


if __name__ == '__main__':
    unittest.main()
