import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from experiment.runtime_debug import RUN_SOURCE, apply_edits
from experiment.compatibility import execution_feedback
from utils.models import CodeEdit


class RuntimeDebugTests(unittest.TestCase):
    def test_exact_edits_reject_ambiguous_and_missing(self):
        self.assertEqual(apply_edits('a = 1\nb = 2\n', [CodeEdit(before='a = 1', after='a = 3')]), 'a = 3\nb = 2\n')
        for fragment in ('', 'missing', 'a'):
            with self.assertRaises(ValueError):
                apply_edits('a a', [CodeEdit(before=fragment, after='b')])

    def test_runtime_schema_contains_no_row_values(self):
        try:
            import pandas
        except ImportError:
            self.skipTest('pandas unavailable')
        with TemporaryDirectory() as directory:
            script = Path(directory) / 'experiment.py'
            script.write_text('import pandas as pd\nframe = pd.DataFrame({"actual": ["PRIVATE_ROW_VALUE"]})\nframe["absent"]\n')
            result = subprocess.run([sys.executable, '-u', '-c', RUN_SOURCE, str(script)], cwd=directory, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 1)
            feedback = execution_feedback(result.stderr, result.stdout)
            records = [json.loads(line.partition(': ')[2]) for line in feedback.splitlines() if line.startswith('RUNTIME_SCHEMA: ')]
            self.assertEqual(records[0]['columns'], ['actual'])
            self.assertEqual(records[0]['shape'], [1, 1])
            self.assertNotIn('PRIVATE_ROW_VALUE', feedback)
            self.assertIn("KeyError: 'absent'", feedback)

    def test_successful_script_preserves_main_and_file(self):
        with TemporaryDirectory() as directory:
            script = Path(directory) / 'experiment.py'
            script.write_text('from pathlib import Path\nif __name__ == "__main__":\n    Path(__file__).with_name("metrics.json").write_text("{\\"result\\": 1}")\n')
            result = subprocess.run([sys.executable, '-u', '-c', RUN_SOURCE, str(script)], cwd=directory, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(script.with_name('metrics.json').read_text()), {'result': 1})

    def test_empty_numeric_warning_reports_metadata_without_values(self):
        with TemporaryDirectory() as directory:
            script = Path(directory) / 'experiment.py'
            script.write_text('import numpy as np\nprivate = ["PRIVATE_ROW_VALUE"]\nscores = []\nnp.mean(scores)\n')
            result = subprocess.run([sys.executable, '-u', '-c', RUN_SOURCE, str(script)], cwd=directory, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            records = [json.loads(line.partition(': ')[2]) for line in result.stderr.splitlines() if line.startswith('RUNTIME_SCHEMA: ')]
            self.assertTrue(any({'variable': 'scores', 'length': 0} in record['objects'] for record in records))
            self.assertNotIn('PRIVATE_ROW_VALUE', result.stderr)

    def test_missing_required_argument(self):
        from experiment.compatibility import PROBE_SOURCE, parse_probe
        with TemporaryDirectory() as directory:
            script = Path(directory) / 'experiment.py'
            script.write_text('from statistics import mean\nmean()\n')
            result = subprocess.run([sys.executable, '-I', '-c', PROBE_SOURCE, str(script)], cwd=directory, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 2)
            self.assertIn('missing a required argument', parse_probe(result.stdout)['issues'][0])


if __name__ == '__main__':
    unittest.main()
