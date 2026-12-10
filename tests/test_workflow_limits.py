import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from experiment.design import design_contract_issues, design_requirements
from utils.constants import Constants
from utils.enums import AgentType, Stage, DatasetSource
from utils.models import ResearchState, ExperimentDesign, Dataset, FeatureMapping
from utils.workflow import bounded_retry, design_digest, code_digest


class WorkflowLimitTests(unittest.TestCase):
    def setUp(self):
        # Exercise the real routing method bodies without requiring LangGraph.
        tree = ast.parse((Path(__file__).resolve().parents[1] / 'orchestrator.py').read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Orchestrator')
        names = {'_bounded_node', '_revise_methodology', '_request_data', '_repair'}
        methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
        unit = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), ast.ClassDef(name='RoutingHarness', bases=[], keywords=[], body=methods, decorator_list=[])], type_ignores=[])
        scope = dict(globals())
        exec(compile(ast.fix_missing_locations(unit), '<orchestrator routing methods>', 'exec'), scope)
        self.router = scope['RoutingHarness']()
        self.router.log = Mock()
        self.router._enter = Mock()
        self.state = ResearchState(research_question='Compare baseball outcomes')

    def test_repeated_methodology_feedback_stops(self):
        result = self.router._revise_methodology(self.state, 'Missing essential field')
        state = self.state.model_copy(update=result)
        self.assertEqual(state.methodology_revisions, 1)
        result = self.router._revise_methodology(state, ' missing  ESSENTIAL field ')
        self.assertEqual(result['next_node'], Stage.METHODOLOGY_DECISION.value)

    def test_cumulative_limits_survive_serialization(self):
        state = self.state
        for i in range(Constants.MAX_METHODOLOGY_REVISIONS):
            state = ResearchState.model_validate_json(state.model_copy(update=self.router._revise_methodology(state, str(i))).model_dump_json())
        self.assertEqual(self.router._revise_methodology(state, 'different')['next_node'], Stage.METHODOLOGY_DECISION.value)

    def test_discovery_limit(self):
        action = Mock()
        state = self.state.model_copy(update={'data_attempts': Constants.MAX_DATA_ATTEMPTS})
        result = self.router._bounded_node(AgentType.DATA_RESEARCHER, action, state)
        self.assertEqual(result['next_node'], Stage.FAILURE.value)
        action.assert_not_called()

    def test_workflow_limit(self):
        action = Mock(return_value={'next_node': AgentType.DATA_SCIENTIST.value})
        state = self.state
        for _ in range(Constants.MAX_WORKFLOW_TRANSITIONS):
            state = state.model_copy(update=self.router._bounded_node(AgentType.DATA_SCIENTIST, action, state))
        self.assertEqual(self.router._bounded_node(AgentType.DATA_SCIENTIST, action, state)['next_node'], Stage.FAILURE.value)
        self.assertEqual(action.call_count, Constants.MAX_WORKFLOW_TRANSITIONS)

    def test_repeated_repair(self):
        state = self.state.model_copy(update=self.router._repair(self.state, 'bad output'))
        self.assertEqual(self.router._repair(state, 'bad output')['next_node'], Stage.FAILURE.value)

    def test_changed_candidate_can_receive_same_error_feedback(self):
        state = self.state.model_copy(update={'generated_code': 'x=1'})
        state = state.model_copy(update=self.router._repair(state, 'bad output'))
        state = state.model_copy(update={'generated_code': 'x=2'})
        result = self.router._repair(state, 'bad output')
        self.assertEqual(result['next_node'], AgentType.PYTHON_DEVELOPER.value)
        self.assertEqual(result['repair_attempts'], 2)

    def test_distinct_repair_stages_get_bounded_opportunities(self):
        state = self.state
        compatibility = 'Execution failure:\nExecution setup failed during compatibility.'
        runtime = 'Execution failure:\nKeyError: missing column'
        output = 'Execution failure:\nOutput contract failed: nonfinite metric'
        for i, feedback in enumerate([compatibility, compatibility, runtime, output, output, output]):
            state = state.model_copy(update={'generated_code': f'x={i}'})
            result = self.router._repair(state, feedback)
            self.assertEqual(result['next_node'], AgentType.PYTHON_DEVELOPER.value)
            state = state.model_copy(update=result)
        self.assertEqual(self.router._repair(state.model_copy(update={'generated_code': 'x=99'}), runtime)['next_node'], Stage.FAILURE.value)

    def test_same_stage_limit_remains_three(self):
        state = self.state
        for i in range(Constants.MAX_REPAIR_ATTEMPTS):
            state = state.model_copy(update={'generated_code': f'x={i}'})
            state = state.model_copy(update=self.router._repair(state, 'Execution failure:\nOutput contract failed: bad data'))
        self.assertEqual(self.router._repair(state.model_copy(update={'generated_code': 'x=99'}), 'Execution failure:\nOutput contract failed: another bad result')['next_node'], Stage.FAILURE.value)

    def test_essential_data_route(self):
        result = self.router._request_data(self.state, 'missing observation keys')
        self.assertEqual(result['next_node'], AgentType.DATA_RESEARCHER.value)
        state = self.state.model_copy(update=result | {'data_attempts': Constants.MAX_DATA_ATTEMPTS})
        self.assertNotEqual(self.router._request_data(state, 'missing observation keys')['next_node'], AgentType.DATA_RESEARCHER.value)

    def design(self, analysis_type='predictive'):
        dataset = Dataset(name='Team results', source=DatasetSource.OTHER, url='https://example.org/teams.csv', verified=True, profile={'columns': ['team','payroll','wins']})
        return ExperimentDesign(objective='Study team results', analysis_type=analysis_type, datasets=[dataset], features=['team','payroll','wins'], feature_mapping=[FeatureMapping(feature=x, dataset_url=dataset.url, columns=[x]) for x in ['team','payroll','wins']], observation_unit='team', eligibility='complete observations', missing_data_policy='report exclusions', predictor_features=['payroll'], key_features=['team'], target_feature='wins', baseline='mean', temporal_alignment='cross-sectional', candidate_models=['linear'], validation_method='held-out observations', evaluation_metrics=['MAE'])

    def test_nonessential_data_does_not_block(self):
        design = self.design()
        design.beneficial_data = ['Extra covariate']
        design.optional_data = ['Additional seasons']
        self.assertEqual(design_requirements(design), [])
        self.assertEqual(design_contract_issues(design), [])
        design.essential_data = ['Required missing table']
        self.assertEqual(design_requirements(design), ['Required missing table'])

    def test_predictor_roles(self):
        design = self.design()
        design.predictor_features += ['team','wins']
        self.assertTrue(any('disjoint' in x for x in design_contract_issues(design)))

    def test_nonpredictive_designs(self):
        for kind in ['descriptive','causal','historical','optimization','simulation']:
            design = self.design(kind)
            design.predictor_features = []
            design.target_feature = ''
            self.assertEqual(design_contract_issues(design), [])

    def test_approval_fingerprints(self):
        design = self.design()
        digest = design_digest(design)
        design.eligibility = 'changed population'
        self.assertNotEqual(digest, design_digest(design))
        self.assertNotEqual(code_digest('print(1)', []), code_digest('print(2)', []))
        self.assertNotEqual(code_digest('print(1)', []), code_digest('print(1)', ['numpy']))
