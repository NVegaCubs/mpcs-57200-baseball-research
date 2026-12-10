import unittest
from unittest.mock import Mock
from experiment.report_citations import citation_catalog, render_citations, citation_issues
from utils.models import ResearchState, ResearchPaper, Dataset, Evaluation, ExecutionResult
from utils.enums import ResearchSource, DatasetSource, AgentType, EvaluationDecision, Stage, Status
from test_pipeline_stability import production_methods


class ReportCitationTests(unittest.TestCase):
    def setUp(self):
        self.state = ResearchState(research_question='Compare measurements',
            accepted_source_ids=['a'], research_sources=[
                ResearchPaper(id='a', title='Accepted paper', source=ResearchSource.OTHER,
                              url='https://example.org/article?version=1', abstract='Observed evidence.'),
                ResearchPaper(id='b', title='Rejected paper', source=ResearchSource.OTHER,
                              url='https://example.org/rejected')], datasets=[
                Dataset(name='Verified table', source=DatasetSource.OTHER,
                        url='https://example.org/data.csv', verified=True),
                Dataset(name='Unverified table', source=DatasetSource.OTHER,
                        url='https://example.org/bad.csv', attribution_url='https://example.org/bad', verified=False)])

    def test_render_exact_accepted_identifiers(self):
        catalog = citation_catalog(self.state)
        self.assertEqual(set(catalog), {'source-a', 'dataset-1'})
        self.state.final_report = render_citations('See [[cite:source-a]] and [[cite:dataset-1]].', catalog)
        self.assertIn('https://example.org/article?version=1', self.state.final_report)
        self.assertFalse(citation_issues(self.state))

    def test_unknown_and_modified_links_remain_blocked(self):
        self.state.final_report = render_citations('[[cite:source-b]] https://example.org/article https://example.org/bad', citation_catalog(self.state))
        issues = citation_issues(self.state)
        self.assertEqual(len(issues), 2)
        self.assertIn('https://example.org/article', issues[0])
        self.assertIn('https://example.org/bad', issues[0])
        self.assertIn('source-b', issues[1])

    def test_writer_actual_method_uses_catalog_and_filters_evidence(self):
        writer = production_methods('model/agents.py', 'ResearchWriter', {'run'})
        writer.context = lambda _: {'datasets': [{'profile': {'large': True}}]}
        writer.evidence = lambda _: [{'chunk': {'source_id': 'a', 'text': 'Accepted'}, 'similarity': .9},
                                      {'chunk': {'source_id': 'b', 'text': 'Rejected'}, 'similarity': .8}]
        writer.text = Mock(return_value='Result [[cite:source-a]].')
        output = writer.run(self.state)
        context, task = writer.text.call_args.args
        self.assertEqual(len(context['evidence']), 1)
        self.assertNotIn('profile', context['datasets'][0])
        self.assertIn('Observed evidence.', context['research_sources'][0]['abstract'])
        self.assertIn('https://example.org/article?version=1', output['final_report'])
        self.state.final_report = output['final_report']
        self.assertFalse(citation_issues(self.state))

    def test_actual_audit_routes_unverified_then_accepts_correction(self):
        router = production_methods('orchestrator.py', 'Orchestrator', {'_report_evaluation', '_approved'})
        router._enter = Mock()
        evaluator = Mock()
        evaluator.audit.return_value = Evaluation(agent=AgentType.RESPONSIBLE_AI_EVALUATOR,
                                                   decision=EvaluationDecision.APPROVE, summary='Reviewed')
        router.agents = {AgentType.RESPONSIBLE_AI_EVALUATOR: evaluator}
        self.state.execution_result = ExecutionResult(status=Status.COMPLETED, metrics={'score': 1.0})
        self.state.final_report = 'Unverified https://example.org/article'
        first = router._report_evaluation(self.state)
        self.assertEqual(first['next_node'], AgentType.RESEARCH_WRITER.value)
        self.state.final_report = render_citations('Verified [[cite:source-a]]', citation_catalog(self.state))
        second = router._report_evaluation(self.state)
        self.assertEqual(second['next_node'], Stage.FINISH.value)


if __name__ == '__main__':
    unittest.main()
