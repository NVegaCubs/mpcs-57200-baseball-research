import ast
import hashlib
import json
import unittest
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

from experiment.catalog import (catalog_context, complete_roles, mapping_schema,
                                resolve_mappings, verified_catalog, dataset_id,
                                complete_direct_mappings, omit_unmapped_optional)
from experiment.design import (design_contract_issues, design_requirements,
                               verified_metric_options)
from model.request_policy import compact_design_context
from utils.constants import Constants
from utils.exceptions import StructuredResponseError
from utils.enums import AgentType, DatasetSource, EvaluationDecision, Stage, Status, UserDecision
from utils.models import Approval, Dataset, DesignOutline, Evaluation, ExperimentDesign, ResearchState
from utils.workflow import (execution_succeeded, design_digest, normalize_approved_findings,
                            evaluation_approved, independent_review_destination, bounded_retry, phase_for)


def method_harness(filename, class_name, methods):
    tree = ast.parse((Path(__file__).resolve().parents[1] / filename).read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in methods]
    module = ast.Module(body=[ast.ClassDef(name='Harness', bases=[], keywords=[], body=body, decorator_list=[])], type_ignores=[])
    scope = dict(globals())
    scope['interrupt'] = lambda payload: {'decision': 'approve'}
    exec(compile(ast.fix_missing_locations(module), filename, 'exec'), scope)
    return scope['Harness']()


class MethodologyRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.table = Dataset(name='Season table', source=DatasetSource.OTHER,
            url='https://example.org/table.csv', verified=True,
            profile={'rows': 100, 'columns': ['entity', 'season', 'measure', 'outcome', 'partial', 'empty'],
                     'missing': {'partial': 20, 'empty': 100}})
        self.outline = DesignOutline(objective='Forecast team performance', analysis_type='exploratory and predictive regression',
            features=['entity','season','measure','outcome','partial','empty','future_outcome'],
            predictor_features=['measure','partial','empty'], key_features=['entity','season'],
            target_feature='future_outcome', essential_data=['entity','season','measure','outcome'],
            beneficial_data=['partial','empty'], candidate_models=['linear'], baseline='prior outcome',
            observation_unit='team-season', eligibility='observed teams', missing_data_policy='exclude missing outcomes; train-fold imputation',
            temporal_alignment='exact consecutive seasons', validation_method='chronological', evaluation_metrics=['MAE'])

    def run_agent(self, table, outline, initial, recovered):
        agent = method_harness('model/agents.py', 'DataScientist', {'run'})
        agent.config = SimpleNamespace(model_name='test')
        agent.log = Mock()
        agent.agent_type = AgentType.DATA_SCIENTIST
        agent.context = lambda state: {'datasets': [table.model_dump()]}
        calls = []
        def step(schema, key, context, task, **kwargs):
            calls.append(schema.__name__)
            if schema is DesignOutline:
                return outline.model_copy(deep=True)
            items = recovered if len(calls) == 3 else initial
            if len(calls) == 3:
                self.assertIn(outline.target_feature, context['missing_mappings'])
                self.assertEqual(context['outline']['features'], context['missing_mappings'])
                if isinstance(items, Exception):
                    raise items
            return schema.model_validate({'feature_mapping': items, 'essential_data': outline.essential_data})
        agent._design_step = step
        state = ResearchState(research_question=outline.objective, datasets=[table])
        return state, agent.run(state)['experiment_design'], calls

    def mapping(self, feature, columns=None, derivation=''):
        return {'feature':feature,'dataset_id':dataset_id(self.table),'columns':columns or [feature], 'derivation':derivation}

    def test_recover_mapping_and_pass_actual_routing(self):
        state, design, calls = self.run_agent(self.table, self.outline,
            [self.mapping('measure'), self.mapping('empty')],
            [self.mapping('future_outcome',['entity','season','outcome'],'join on entity and season+1')])
        self.assertEqual(calls, ['DesignOutline','CatalogMappings','CatalogMappings'])
        self.assertEqual(design_requirements(design), [])
        self.assertEqual(design_contract_issues(design), [])
        self.assertIn('partial', design.predictor_features)
        self.assertNotIn('empty', design.features)
        # Exercise production routing, including actual human approval gate; reviewers are simulated.
        router = method_harness('orchestrator.py', 'Orchestrator', {'_run_agent','_review_checkpoint','_approved','_gate','_gate_payload'})
        router.log = Mock(); router._enter = Mock(); router.config = SimpleNamespace(cancel=Mock())
        router.config.cancel.is_set.return_value = False
        review = Evaluation(agent=AgentType.EXPERIMENT_EVALUATOR, decision=EvaluationDecision.APPROVE, summary='Simulated approval')
        router.agents = {AgentType.DATA_SCIENTIST: Mock(), AgentType.EXPERIMENT_EVALUATOR: Mock(), AgentType.RESPONSIBLE_AI_EVALUATOR: Mock(), AgentType.PYTHON_DEVELOPER: Mock()}
        router.agents[AgentType.DATA_SCIENTIST].run.return_value = {'experiment_design':design}
        router.agents[AgentType.EXPERIMENT_EVALUATOR].review_design.return_value = review
        router.agents[AgentType.RESPONSIBLE_AI_EVALUATOR].audit.return_value = review
        router.agents[AgentType.PYTHON_DEVELOPER].run.return_value = {'generated_code':'print(1)'}
        router._request_data = Mock(side_effect=AssertionError('Do not rediscover existing data'))
        router._revise_methodology = Mock(side_effect=AssertionError('Do not revise a valid contract'))
        state.evidence_audit = review
        update = router._run_agent(AgentType.DATA_SCIENTIST, state)
        self.assertEqual(update['next_node'], Stage.DESIGN_REVIEW.value)
        state = state.model_copy(update=update)
        for step, dest in [(Stage.DESIGN_REVIEW, Stage.METHODOLOGY_AUDIT), (Stage.METHODOLOGY_AUDIT, Stage.DESIGN_APPROVAL)]:
            update = router._review_checkpoint(step, state)
            self.assertEqual(update['next_node'], dest.value)
            state = state.model_copy(update=update)
        update = router._gate(Stage.DESIGN_APPROVAL, state)
        self.assertEqual(update['next_node'], AgentType.PYTHON_DEVELOPER.value)
        state = state.model_copy(update=update)
        self.assertEqual(state.approved_design_digest, design_digest(design))
        self.assertEqual(router._run_agent(AgentType.PYTHON_DEVELOPER, state)['next_node'], AgentType.EXPERIMENT_EVALUATOR.value)

    def test_essential_gap_stays_blocking(self):
        state, design, _ = self.run_agent(self.table, self.outline, [self.mapping('measure')], [])
        self.assertTrue(any('future_outcome' in issue for issue in design_contract_issues(design)))
        design.essential_data.append('unavailable population table')
        self.assertEqual(design_requirements(design), ['unavailable population table'])

    def test_recovery_ignores_out_of_scope_and_invalid_rows(self):
        _, design, _ = self.run_agent(self.table, self.outline, [self.mapping('measure')], [
            self.mapping('measure'), self.mapping('invented', ['measure']),
            {'feature':'empty','dataset_id':'unknown','columns':['empty']},
            self.mapping('future_outcome',['entity','season','outcome'],'join on entity and season+1')])
        self.assertEqual(design_contract_issues(design), [])
        self.assertEqual(len([m for m in design.feature_mapping if m.feature == 'measure']), 1)
        self.assertNotIn('invented', [m.feature for m in design.feature_mapping])

    def test_failed_recovery_preserves_valid_mapping_and_blocks_missing_target(self):
        _, design, _ = self.run_agent(self.table, self.outline, [self.mapping('measure')],
            StructuredResponseError('CatalogMappings: feature_mapping: literal_error'))
        self.assertIn('measure', [m.feature for m in design.feature_mapping])
        self.assertTrue(any('future_outcome' in issue for issue in design_contract_issues(design)))

    def test_empty_and_ambiguous_sources_not_inferred(self):
        duplicate = self.table.model_copy(update={'url':'https://example.org/other.csv'})
        result = complete_direct_mappings(self.outline, [], [self.table, duplicate])
        self.assertFalse(result)
        self.assertNotIn('empty', catalog_context([self.table])[0]['columns'])

    def test_essential_input_outside_declared_features(self):
        outline = self.outline.model_copy(deep=True)
        outline.features.remove('outcome')
        _, design, _ = self.run_agent(self.table, outline, [self.mapping('measure')],
            [self.mapping('future_outcome', ['entity','season','outcome'], 'join on entity and season+1')])
        self.assertIn('outcome', design.features)
        self.assertNotIn('outcome', design.predictor_features)
        self.assertEqual(design_requirements(design), [])
        self.assertEqual(design_contract_issues(design), [])

    def test_essential_input_empty_or_ambiguous_remains_unresolved(self):
        outline = self.outline.model_copy(update={'essential_data': ['empty', 'absent', 'outcome']})
        duplicate = self.table.model_copy(update={'url': 'https://example.org/other.csv'})
        mappings = complete_direct_mappings(outline, [], [self.table, duplicate])
        self.assertFalse(mappings)
        design = ExperimentDesign(**outline.model_dump(), datasets=[self.table, duplicate], feature_mapping=mappings)
        self.assertEqual(set(design_requirements(design)), {'empty', 'absent', 'outcome'})

    def test_mixed_predictive_label_still_validates_roles(self):
        design = ExperimentDesign(**self.outline.model_dump(), datasets=[self.table])
        design.predictor_features.append('entity')
        self.assertTrue(any('disjoint' in issue for issue in design_contract_issues(design)))


if __name__ == '__main__':
    unittest.main()
