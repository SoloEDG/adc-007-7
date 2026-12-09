import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class BoundsBenchmarkTests(unittest.TestCase):
    def test_report_covers_inside_touching_outside_and_failure_cases(self):
        script = Path(__file__).with_name('bounds_benchmark.py')
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'bounds.json'
            run = subprocess.run([
                sys.executable, str(script), '--samples', '11', '--microbatch', '3',
                '--steps', '6', '--output', str(output),
            ], capture_output=True, text=True, cwd=script.parent)
            self.assertEqual(run.returncode, 0, run.stderr)
            report = json.loads(output.read_text())
        self.assertEqual(report['workload']['samples'], 11)
        self.assertGreater(report['bound_limited_case']['bound_limited_steps'], [],
                           'tight bounds should limit at least one update')
        self.assertEqual(report['bound_limited_case']['numerical_failure_steps'], [])
        self.assertEqual(report['inside_case']['bound_limited_steps'], [])
        self.assertEqual(report['inside_case']['numerical_failure_steps'], [])
        self.assertTrue(report['initial_outside_case']['rejected'])
        self.assertEqual(report['numerical_failure_case']['numerical_failure_steps'], [0, 1])
        self.assertTrue(report['numerical_failure_case']['parameters_unchanged'])
        self.assertEqual(report['numerical_failure_case']['final_status'], 'numerical_failure')
        self.assertTrue(report['segmentation_invariance']['identical_committed_states'])
        case = report['bound_limited_case']
        self.assertEqual(case['sample_ids'], list(range(11)))
        for step in case['steps']:
            self.assertEqual(step['sample_ids_sha256'], case['sample_ids_sha256'])
            self.assertTrue(step['parameter_sha256'])
        self.assertEqual(len(case['bound_persistence']), 121)
        self.assertIn('bounds.py', report['source_sha256'])
        self.assertIn('training.py', report['source_sha256'])


if __name__ == '__main__':
    unittest.main()
