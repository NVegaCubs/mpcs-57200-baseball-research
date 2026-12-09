import ast
import hashlib
import json
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

from pydantic import ValidationError
from experiment.catalog import (catalog_context, complete_roles, dataset_id, mapping_schema,
                                resolve_mappings, verified_catalog, complete_direct_mappings, omit_unmapped_optional)
from experiment.design import design_contract_issues, verified_metric_options, design_requirements
from experiment.diagnostics import error_report
from model.request_policy import compact_design_context
from utils.enums import DatasetSource, Status, WorkflowPhase
from utils.models import Dataset, DesignOutline, ExperimentDesign, ExperimentMetadata, ResearchState
from utils.presentation import stage_views


class CatalogHandoffTests(unittest.TestCase):
    def setUp(self):
        self.table = Dataset(name='Observed seasonal table', source=DatasetSource.OTHER,
                             url='https://example.org/seasons.csv', verified=True,
                             profile={'columns': ['entity', 'season', 'measure', 'outcome'], 'rows': 120})
        self.outline = DesignOutline(objective='Predict an outcome', analysis_type='predictive',
                                     features=['measure'], predictor_features=['measure'],
                                     key_features=['entity', 'season'], target_feature='future_outcome',
                                     candidate_models=['linear regression'], baseline='prior outcome',
                                     validation_method='chronological', evaluation_metrics=['MAE'],
                                     observation_unit='entity-season', eligibility='observed entities',
                                     missing_data_policy='exclude missing outcomes', temporal_alignment='consecutive seasons')

    def response(self, schema, catalog):
        ref = next(iter(catalog))
        return schema.model_validate({'feature_mapping': [
            {'feature': feature, 'dataset_id': ref, 'columns': [column], 'derivation': derivation}
            for feature, column, derivation in [('measure', 'measure', ''), ('entity', 'entity', ''),
                                                ('season', 'season', ''), ('future_outcome', 'outcome', 'join next season')]],
            'essential_data': []})

    def test_actual_agent_handoff(self):
        # Exercise the production run method, replacing only the external model call.
        tree = ast.parse((Path(__file__).resolve().parents[1] / 'model/agents.py').read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'DataScientist')
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'run')
        scope = dict(globals())
        exec(compile(ast.Module(body=[method], type_ignores=[]), '<agent method>', 'exec'), scope)
        state = ResearchState(research_question=self.outline.objective, datasets=[self.table])
        calls = []
        def step(schema, key, context, task, **kwargs):
            calls.append(schema.__name__)
            if schema is DesignOutline:
                return self.outline
            self.assertEqual(context['verified_catalog'][0]['dataset_id'], dataset_id(self.table))
            return self.response(schema, verified_catalog(state.datasets))
        agent = SimpleNamespace(config=SimpleNamespace(model_name='test'), log=Mock(), agent_type='test',
                                context=lambda _: {'datasets': [self.table.model_dump()]}, _design_step=step)
        design = scope['run'](agent, state)['experiment_design']
        self.assertEqual(calls, ['DesignOutline', 'CatalogMappings'])
        self.assertEqual(design_contract_issues(design), [])
        self.assertEqual({m.dataset_url for m in design.feature_mapping}, {self.table.url})
        self.assertIn('future_outcome', design.features)

    def test_arbitrary_url_and_unverified_dataset_rejected(self):
        schema = mapping_schema(complete_roles(self.outline), [self.table])
        for ref in ['https://example.org/alternate.csv', 'ds_unverified']:
            response = schema.model_validate({'feature_mapping': [{'feature': 'measure', 'dataset_id': ref,
                                                                    'columns': ['measure']}], 'essential_data': []})
            mappings, issues = resolve_mappings(response, [self.table], ['measure'])
            self.assertFalse(mappings)
            self.assertTrue(issues)

    def test_missing_columns_and_additional_sources(self):
        schema = mapping_schema(complete_roles(self.outline), [self.table])
        ref = dataset_id(self.table)
        response = schema.model_validate({'feature_mapping': [{'feature': 'measure', 'dataset_id': ref,
                                      'columns': ['measure'], 'additional_sources': [{'dataset_id': ref,
                                      'columns': ['not_observed']}]}], 'essential_data': []})
        mappings, issues = resolve_mappings(response, [self.table])
        self.assertFalse(mappings)
        self.assertIn('not_observed', issues[0])

    def test_dynamic_catalog_changes_with_discovery(self):
        second = self.table.model_copy(update={'url': 'https://other.example/data', 'name': 'New data'})
        pending = second.model_copy(update={'verified': False})
        self.assertEqual(len(verified_catalog([self.table, pending])), 1)
        self.assertEqual(len(verified_catalog([self.table, second])), 2)
        self.assertNotEqual(dataset_id(second), dataset_id(self.table))

    def test_error_report_contains_checks_and_redacts(self):
        record = ExperimentMetadata(experiment_id='test', question='Compare teams', created_at=datetime.now(),
                                    status=Status.FAILED)
        state = {'experiment_design': ExperimentDesign(objective='test', features=['missing']),
                 'datasets': [self.table.model_copy(update={'profile': {'columns': ['measure'], 'sample': ['PRIVATE_ROW']}})],
                 'generated_code': 'PRIVATE_CODE', 'user_feedback': 'Bearer test-secret-token',
                 'api_key': 'PRIVATE_KEY'}
        report = error_report(record, state, [{'message': 'timeout test-secret-token'}], {'used': 9}, ('test-secret-token',))
        self.assertIn('no verified source-column mapping', report)
        self.assertIn('timeout', report)
        for secret in ('PRIVATE_ROW', 'PRIVATE_CODE', 'PRIVATE_KEY', 'test-secret-token'):
            self.assertNotIn(secret, report)
        self.assertEqual(json.loads(report)['request_budget']['used'], 9)
        for phase in WorkflowPhase:
            self.assertIn('Errors', stage_views(phase, False))


if __name__ == '__main__':
    unittest.main()
