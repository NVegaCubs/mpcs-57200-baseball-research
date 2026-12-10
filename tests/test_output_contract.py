import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiment.execution import ExperimentExecutor
from experiment.output_contract import complete_dependencies, inspect_metrics, read_metrics, source_output_issues
from experiment.storage import ExperimentStorage
from utils.enums import AgentType, Status
from utils.log import Log
from utils.security import Security
from utils.workflow import execution_destination


class OutputContractTests(unittest.TestCase):
    def test_missing_output_and_chained_assignment_detected(self):
        issues = source_output_issues('df[col].fillna(0, inplace=True)\nprint(42)')
        self.assertEqual(len(issues), 2)
        self.assertEqual(source_output_issues('df[col] = df[col].fillna(0)\nname = "metrics.json"'), [])

    def test_repair_preserves_requirements_and_recovers_known_imports(self):
        self.assertEqual(complete_dependencies('import numpy as np\nfrom sklearn.linear_model import Ridge\nimport json',
                                              [], ['pandas>=2']),
                         ['numpy', 'pandas>=2', 'scikit-learn'])
        self.assertEqual(complete_dependencies('import numpy', ['numpy>=2'], ['numpy>=1']), ['numpy>=2'])
        self.assertIn('invalid requirement!', complete_dependencies('import numpy', ['invalid requirement!'], []))

    def test_nonfinite_empty_and_invalid_metrics(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'metrics.json'
            for content in ('{}', '[]', 'null', '{"a": NaN}', '{"a": 1e400}', '{"a": [Infinity]}', '{'):
                path.write_text(content)
                self.assertEqual(read_metrics(path), {})
            path.write_text('{"estimate": 0.5, "sample_size": 20}')
            self.assertEqual(read_metrics(path), {'estimate': 0.5, 'sample_size': 20})

    def test_precise_nonfinite_path(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'metrics.json'
            self.assertIn('missing', inspect_metrics(path)[1])
            path.write_text('{"folds": [{"score": NaN}]}')
            self.assertIn('$["folds"][0]["score"]', inspect_metrics(path)[1])
            path.write_text('{')
            self.assertIn('invalid JSON', inspect_metrics(path)[1])

    def test_output_contract_end_to_end_fixture(self):
        # Only the hand-written trusted test fixture is executed here. Broker
        # calls are mocked because macOS confinement is unavailable on Linux.
        with TemporaryDirectory() as directory:
            security = Security(Path(directory))
            storage = ExperimentStorage(security)
            record = storage.create('Compare observations')
            files = storage.files(record.experiment_id)
            (files / 'requirements.txt').write_text('numpy\n')
            script = files / 'experiment.py'
            executor = ExperimentExecutor(SimpleNamespace(execution_timeout=60), Log(), security, Event())
            script.write_text('print("Model fit finished")\n')
            def broker_fixture(identifier, step, timeout, log, cancel):
                if step != 'run':
                    return {'code': 0, 'stdout': 'pip installation chatter', 'stderr': 'pip notice', 'blocked': False}
                result = subprocess.run([sys.executable, str(script)], cwd=files, capture_output=True, text=True, check=False)
                return {'code': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr, 'blocked': False}
            with patch('experiment.broker.execute_via_broker', side_effect=broker_fixture):
                result = executor.execute(record.experiment_id)
                self.assertEqual(result.status, Status.FAILED)
                self.assertIn('Output contract failed', result.stderr)
                self.assertNotIn('pip notice', result.stderr)
                self.assertNotIn('pip installation chatter', result.stdout)
                script.write_text("from pathlib import Path\nPath('metrics.json').write_text('{\"score\": NaN}')\n")
                result = executor.execute(record.experiment_id)
                self.assertEqual(result.status, Status.FAILED)
                self.assertIn('nonfinite number', result.stderr)
                self.assertNotIn('metrics.json', result.artifacts)
                script.write_text('import json\nfrom pathlib import Path\nvalues = [2, 4, 6]\nPath("metrics.json").write_text(json.dumps({"mean": sum(values)/len(values), "n": len(values)}, allow_nan=False))\n')
                result = executor.execute(record.experiment_id)
                self.assertEqual(result.status, Status.COMPLETED)
                self.assertEqual(result.metrics, {'mean': 4.0, 'n': 3})
                self.assertEqual(execution_destination(result), AgentType.RESULTS_EVALUATOR.value)


if __name__ == '__main__':
    unittest.main()
