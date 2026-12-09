import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from experiment.compatibility import PROBE_SOURCE, parse_probe, candidate_identity, execution_feedback
from experiment.broker import fixed_command, valid_request
from utils.security import Security


class LibraryCompatibilityTests(unittest.TestCase):
    def probe(self, code):
        # Run the fixed probe on trusted test fixtures only, not generated code.
        with TemporaryDirectory() as directory:
            script = Path(directory) / 'experiment.py'
            script.write_text(code)
            result = subprocess.run([sys.executable, '-I', '-c', PROBE_SOURCE, str(script)],
                                    cwd=directory, capture_output=True, text=True, timeout=30)
            return result, parse_probe(result.stdout)

    def test_generic_unsupported_argument(self):
        result, report = self.probe('from statistics import mean as avg\nprint(avg([1, 2], invented=True))\n')
        self.assertEqual(result.returncode, 2)
        self.assertIn('invented', report['issues'][0])
        self.assertIn('avg(data)', report['issues'][0])
        self.assertTrue(report['versions'])

    def test_valid_call_without_running_candidate(self):
        result, report = self.probe('import statistics as stats\nprint(stats.mean([1, 2]))\nraise RuntimeError("must not execute")\n')
        self.assertEqual(result.returncode, 0)
        self.assertEqual(report['issues'], [])
        self.assertGreater(report['checked'], 0)

    def test_shadowed_alias_and_dynamic_arguments_are_not_guessed(self):
        result, report = self.probe('from statistics import mean\ndef main(mean):\n    mean([1], invented=True)\nimport statistics\nstatistics.mean(**kwargs)\n')
        self.assertEqual(result.returncode, 0)
        self.assertFalse(report['issues'])

    def test_actual_sklearn_signature(self):
        try:
            from sklearn.metrics import mean_squared_error
            import inspect
        except ImportError:
            self.skipTest('scikit-learn unavailable')
        result, report = self.probe('from sklearn.metrics import mean_squared_error as error\nerror([1], [2], squared=False)\n')
        supported = 'squared' in inspect.signature(mean_squared_error).parameters
        self.assertEqual(result.returncode, 0 if supported else 2)
        self.assertEqual(bool(report['issues']), not supported)
        if not supported:
            self.assertIn('squared', report['issues'][0])
        self.assertTrue(any(v.lower().startswith('scikit-learn==') for v in report['versions']))
        # Corrected example is a test fixture, not a production rewrite rule.
        corrected = 'import math\nfrom sklearn.metrics import mean_squared_error as error\nprint(math.sqrt(error([1, 3], [2, 5])))\n'
        result, report = self.probe(corrected)
        self.assertEqual(result.returncode, 0)
        self.assertFalse(report['issues'])
        result = subprocess.run([sys.executable, '-I', '-c', corrected], capture_output=True, text=True, timeout=30, check=True)
        self.assertAlmostEqual(float(result.stdout), 2.5 ** 0.5)

    def test_semantic_identity_and_feedback(self):
        self.assertEqual(candidate_identity('x=1', ['numpy','pandas']), candidate_identity('x = 1 # comment', ['pandas','numpy']))
        self.assertNotEqual(candidate_identity('x=1', ['numpy']), candidate_identity('x=2', ['numpy']))
        self.assertNotEqual(candidate_identity('x=1', ['numpy']), candidate_identity('x=1', ['numpy==1.0']))
        feedback = execution_feedback('warning\nTraceback (most recent call last):\nTypeError: wrong keyword\nInstalled experiment packages: package==1', '')
        self.assertTrue(feedback.startswith('Execution failure:\nTraceback'))
        self.assertIn('package==1', feedback)

    def test_probe_is_fixed_offline_operation(self):
        identifier = 'a'*32
        with TemporaryDirectory() as directory:
            security = Security(Path(directory))
            cwd, command, network = fixed_command(security, identifier, 'compatibility')
            self.assertFalse(network)
            self.assertIn('-I', command)
            self.assertEqual(command[-2], PROBE_SOURCE)
            self.assertTrue(cwd.is_relative_to(security.experiment_directory(identifier)))
        request = {'action':'execute','id':identifier,'step':'compatibility','timeout':60}
        self.assertTrue(valid_request(request))
        self.assertFalse(valid_request(request | {'command':'arbitrary'}))


if __name__ == '__main__':
    unittest.main()
