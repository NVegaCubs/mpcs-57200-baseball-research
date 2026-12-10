import json
import unittest
from pydantic import ValidationError
from model.response_validation import (failed_source, failed_synthesis, saved_evaluation,
                                       source_accepted, validation_details)
from utils.enums import AgentType, EvaluationDecision
from utils.models import EvaluationResponse, ResearchState
from utils.workflow import evaluation_approved


class ResponseValidationTests(unittest.TestCase):
    def test_provenance_assigned_by_application(self):
        result = saved_evaluation({'decision': 'approve', 'summary': 'Evidence supports objective',
                                   'agent': 'untrusted', 'source_id': 'untrusted'}, AgentType.RESEARCH_EVALUATOR)
        self.assertEqual(result.agent, AgentType.RESEARCH_EVALUATOR)
        self.assertEqual(result.source_id, '')
        self.assertTrue(source_accepted(result))

    def test_invalid_response_reports_only_schema_details(self):
        with self.assertRaises(ValidationError) as caught:
            EvaluationResponse.model_validate({'decision': 'private-value', 'summary': 'valid'})
        detail = validation_details(caught.exception, EvaluationResponse)
        self.assertIn('decision', detail)
        self.assertNotIn('private-value', detail)

    def test_unavailable_is_not_approval(self):
        for result in (failed_source(AgentType.RESEARCH_EVALUATOR, 'schema error'),
                       failed_synthesis(AgentType.RESEARCH_EVALUATOR, 'schema error')):
            self.assertEqual(result.decision, EvaluationDecision.NOT_EVALUATED)
            self.assertFalse(source_accepted(result))
            self.assertFalse(evaluation_approved(result))

    def test_successful_assessment_survives_unavailable_synthesis(self):
        result = saved_evaluation({'decision': 'approve', 'summary': 'Useful evidence'}, AgentType.RESEARCH_EVALUATOR)
        result.source_id = 'source-1'
        state = ResearchState(research_question='Compare defensive positioning', source_evaluations=[result],
                              accepted_source_ids=['source-1'], research_evaluation=failed_synthesis(AgentType.RESEARCH_EVALUATOR, 'schema error'))
        restored = ResearchState.model_validate_json(state.model_dump_json())
        self.assertEqual(restored.accepted_source_ids, ['source-1'])
        self.assertTrue(source_accepted(restored.source_evaluations[0]))
        self.assertFalse(evaluation_approved(restored.research_evaluation))

    def test_unrelated_or_blocked_source_not_accepted(self):
        for fields in ({'evidence_role': 'not relevant'}, {'blocking_issues': ['Unverifiable evidence']}):
            result = saved_evaluation({'decision': 'approve', 'summary': 'Assessment', **fields}, AgentType.RESEARCH_EVALUATOR)
            self.assertFalse(source_accepted(result))

    def test_structured_dimensions_preserve_content_and_blocking_decision(self):
        dimensions = {'robustness': {'status': 'failed', 'issues': ['Leakage']},
                      'fairness': ['Limited coverage'], 'transparency': 'Documented'}
        result = saved_evaluation({'decision': 'revise', 'summary': 'Review',
                                   'blocking_issues': ['Leakage'], 'dimensions': dimensions},
                                  AgentType.EXPERIMENT_EVALUATOR)
        self.assertEqual(json.loads(result.dimensions['robustness']), dimensions['robustness'])
        self.assertEqual(json.loads(result.dimensions['fairness']), dimensions['fairness'])
        self.assertEqual(result.dimensions['transparency'], 'Documented')
        self.assertFalse(evaluation_approved(result))

    def test_invalid_decision_is_not_normalized(self):
        with self.assertRaises(ValidationError):
            saved_evaluation({'decision': {'approve': True}, 'summary': 'Review',
                              'dimensions': {'robustness': {'status': 'pass'}}},
                             AgentType.EXPERIMENT_EVALUATOR)

    def test_invalid_dimensions_container_is_rejected(self):
        with self.assertRaises(ValidationError):
            EvaluationResponse.model_validate({'decision': 'approve', 'summary': 'Review',
                                               'dimensions': ['unkeyed']})
