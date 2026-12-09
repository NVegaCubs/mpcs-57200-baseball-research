import unittest
from utils.enums import AgentType, EvaluationDecision, Stage, WorkflowPhase
from utils.models import Evaluation, ResearchState
from utils.workflow import independent_review_destination, phase_for


class IndependentReviewTests(unittest.TestCase):
    def test_approved_path_with_limitations(self):
        assessment = Evaluation(agent=AgentType.RESPONSIBLE_AI_EVALUATOR,
                                decision=EvaluationDecision.APPROVE, limitations=['Limited coverage'])
        for node, target in ((Stage.EVIDENCE_AUDIT, AgentType.DATA_SCIENTIST),
                             (Stage.DESIGN_REVIEW, Stage.METHODOLOGY_AUDIT),
                             (Stage.METHODOLOGY_AUDIT, Stage.DESIGN_APPROVAL)):
            self.assertEqual(independent_review_destination(node, assessment, 0, 3), target.value)

    def test_explicit_blocking_issue_is_not_approved(self):
        assessment = Evaluation(agent=AgentType.RESPONSIBLE_AI_EVALUATOR,
                                decision=EvaluationDecision.APPROVE, blocking_issues=['Invalid source'],
                                correction_area='data')
        self.assertEqual(independent_review_destination(Stage.EVIDENCE_AUDIT, assessment, 0, 3), AgentType.DATA_RESEARCHER.value)
        self.assertEqual(independent_review_destination(Stage.EVIDENCE_AUDIT, assessment, 3, 3), Stage.FAILURE.value)

    def test_evidence_repair_routes_to_responsible_agent(self):
        assessment = Evaluation(agent=AgentType.RESPONSIBLE_AI_EVALUATOR, decision=EvaluationDecision.REVISE, correction_area='research')
        self.assertEqual(independent_review_destination(Stage.EVIDENCE_AUDIT, assessment, 0, 3), AgentType.LITERATURE_RESEARCHER.value)
        assessment.correction_area = ''
        self.assertEqual(independent_review_destination(Stage.EVIDENCE_AUDIT, assessment, 0, 3), Stage.FAILURE.value)

    def test_design_repair_is_bounded(self):
        assessment = Evaluation(agent=AgentType.EXPERIMENT_EVALUATOR, decision=EvaluationDecision.REVISE)
        for stage in (Stage.DESIGN_REVIEW, Stage.METHODOLOGY_AUDIT):
            self.assertEqual(independent_review_destination(stage, assessment, 1, 3), AgentType.DATA_SCIENTIST.value)
            self.assertEqual(independent_review_destination(stage, assessment, 3, 3), Stage.METHODOLOGY_DECISION.value)

    def test_reviews_have_distinct_stage_and_checkpoint_fields(self):
        self.assertEqual(phase_for(Stage.EVIDENCE_AUDIT), WorkflowPhase.DATA)
        for stage in (Stage.DESIGN_REVIEW, Stage.METHODOLOGY_AUDIT):
            self.assertEqual(phase_for(stage), WorkflowPhase.METHODOLOGY)
        state = ResearchState(research_question='Compare team-level travel schedules')
        state.evidence_audit = Evaluation(agent=AgentType.RESPONSIBLE_AI_EVALUATOR, decision=EvaluationDecision.APPROVE, dimensions={'transparency': 'satisfied'})
        restored = ResearchState.model_validate_json(state.model_dump_json())
        self.assertEqual(restored.evidence_audit.dimensions['transparency'], 'satisfied')
        self.assertIsNone(restored.design_review)
