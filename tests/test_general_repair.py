import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from experiment.compatibility import (PROBE_SOURCE, candidate_identity, compatible_source,
                                      parse_probe, repair_stage)


class GeneralRepairTests(unittest.TestCase):
    def probe(self, source):
        with TemporaryDirectory() as directory:
            script = Path(directory) / 'experiment.py'
            script.write_text(source)
            result = subprocess.run([sys.executable, '-I', '-c', PROBE_SOURCE, str(script)],
                                    capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 2, result.stderr)
            report = parse_probe(result.stdout)
            feedback = '\n'.join('COMPATIBILITY_EDIT: ' + json.dumps(edit)
                                 for edit in report['edits'])
            return report, compatible_source(source, feedback)

    def test_signature_proven_repair(self):
        source = 'from math import sqrt\nresult = sqrt(x=9)\n'
        report, fixed = self.probe(source)
        self.assertTrue(report['issues'])
        self.assertEqual(fixed, 'from math import sqrt\nresult = sqrt(9)\n')
        self.assertNotEqual(candidate_identity(source, []), candidate_identity(fixed, []))

    def test_unknown_keyword_not_silently_removed(self):
        source = 'from statistics import mean\nresult = mean([1, 2], unknown=True)\n'
        report, fixed = self.probe(source)
        self.assertTrue(report['issues'])
        self.assertEqual(fixed, source)

    def test_ambiguous_edit_not_applied(self):
        source = 'sqrt(x=9)\nsqrt(x=9)\n'
        feedback = 'COMPATIBILITY_EDIT: ' + json.dumps({'before': 'sqrt(x=9)', 'after': 'sqrt(9)'})
        self.assertEqual(compatible_source(source, feedback), source)

    def test_rejected_repairs_keep_original_stage(self):
        for stage, error in [('output', 'Output contract failed: missing JSON'),
                             ('compatibility', 'Execution setup failed during compatibility.'),
                             ('execution', 'ValueError: invalid data')]:
            self.assertEqual(repair_stage('Repair returned previously failed code\nExecution failure:\n' + error), stage)


if __name__ == '__main__':
    unittest.main()
