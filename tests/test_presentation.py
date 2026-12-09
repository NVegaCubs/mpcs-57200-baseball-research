import unittest
from datetime import datetime, timezone

from utils.enums import Status, WorkflowPhase
from utils.models import ExperimentMetadata, ExecutionResult, ResearchState
from utils.presentation import metric_rows, results_ready, stage_views


class PresentationTests(unittest.TestCase):
    def test_decision_tabs(self):
        for phase in WorkflowPhase:
            for pending in (False, True):
                expected = phase in (WorkflowPhase.PLANNING, WorkflowPhase.METHODOLOGY) or (
                    pending and phase in (WorkflowPhase.RESEARCH, WorkflowPhase.DATA, WorkflowPhase.EVALUATION))
                self.assertEqual('Research decisions' in stage_views(phase, pending), expected)

    def test_results_require_execution(self):
        record = ExperimentMetadata(experiment_id='0' * 32, question='Study baseball outcomes', created_at=datetime.now(timezone.utc))
        self.assertFalse(results_ready(record, {}))
        record.visited_phases = [WorkflowPhase.EXECUTION]
        self.assertFalse(results_ready(record, {'execution_result': ExecutionResult(status=Status.COMPLETED)}))
        self.assertFalse(results_ready(record, {}))
        self.assertTrue(results_ready(record, {'execution_result': ExecutionResult(status=Status.COMPLETED, metrics={'score': 1})}))
        self.assertFalse(results_ready(record, {'execution_result': ExecutionResult(status=Status.FAILED)}))
        record.status = Status.FAILED
        self.assertTrue(results_ready(record, {'execution_result': ExecutionResult(status=Status.COMPLETED, metrics={'score': 1})}))

    def test_metrics_are_not_topic_specific(self):
        self.assertEqual(metric_rows({'simulation': {'wins': 83}, 'unknown': float('nan'), 'method': 'observed'}),
                         [{'Metric': 'simulation / wins', 'Value': '83'}, {'Metric': 'method', 'Value': 'observed'}])

    def test_decision_history_round_trip(self):
        state = ResearchState(research_question='Study baseball outcomes', decision_history=[{'stage': 'data_decision', 'decision': 'proceed', 'feedback': 'Use verified coverage'}])
        restored = ResearchState.model_validate_json(state.model_dump_json())
        self.assertEqual(restored.decision_history, state.decision_history)
        self.assertEqual(ResearchState(research_question='Older run').decision_history, [])
