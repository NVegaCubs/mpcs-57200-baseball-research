import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import TypeVar, Any
from unittest.mock import Mock

from pydantic import BaseModel, ValidationError
from model.request_policy import request_timeout, transient_failure, compact_design_context
from utils.enums import AgentType
from utils.models import DesignOutline, DesignMappings, ExperimentDesign, FeatureMapping

T = TypeVar('T', bound=BaseModel)


class RequestPolicyTests(unittest.TestCase):
    def test_timeouts(self):
        self.assertEqual(request_timeout(AgentType.DATA_SCIENTIST, 'DesignOutline'), 180)
        self.assertEqual(request_timeout(AgentType.DATA_SCIENTIST, 'DesignMappings'), 180)
        self.assertEqual(request_timeout(AgentType.PYTHON_DEVELOPER), 240)
        self.assertEqual(request_timeout(AgentType.LITERATURE_RESEARCHER, 'SearchQueries'), 60)
        self.assertEqual(request_timeout(AgentType.RESEARCH_EVALUATOR, 'Evaluation'), 120)

    def test_wrapped_timeout(self):
        error = RuntimeError('wrapper')
        error.__cause__ = type('OpenAITimeoutError', (Exception,), {})()
        self.assertTrue(transient_failure(error))
        self.assertFalse(transient_failure(ValueError('invalid design')))

    def test_compaction_preserves_verified_schema(self):
        dataset = {'name': 'teams', 'url': 'https://example.org/teams.csv', 'verified': True,
                   'profile': {'columns': ['team', 'wins'], 'missing': {'wins': 2},
                               'sample': [{'team': 'A', 'wins': '9'}], 'rows': 20,
                               'types': {'wins': 'int64'}, 'coverage': {'year': [2000, 2025]}}}
        source = {'datasets': [dataset, {'verified': False}], 'join_profiles': [{'keys': ['team']}],
                  'experiment_design': {'datasets': [dataset], 'features': ['wins']}}
        result = compact_design_context(source)
        self.assertEqual(result['datasets'][0]['profile']['columns'], ['team', 'wins'])
        self.assertEqual(result['datasets'][0]['profile']['missing'], {'wins': 2})
        self.assertEqual(result['join_profiles'], source['join_profiles'])
        self.assertNotIn('sample', result['datasets'][0]['profile'])
        self.assertNotIn('datasets', result['experiment_design'])
        self.assertEqual(len(result['datasets']), 1)
        self.assertIn('sample', dataset['profile'])

    def test_two_schemas_assemble_without_losing_roles(self):
        outline = DesignOutline(objective='Estimate team wins', features=['team', 'wins'], key_features=['team'], target_feature='wins')
        self.assertNotIn('datasets', DesignOutline.model_fields)
        self.assertNotIn('feature_mapping', DesignOutline.model_fields)
        mappings = DesignMappings(feature_mapping=[FeatureMapping(feature='wins', dataset_url='https://example.org', columns=['wins'])])
        design = ExperimentDesign(**outline.model_dump(), feature_mapping=mappings.feature_mapping)
        self.assertEqual(design.key_features, ['team'])
        self.assertEqual(design.feature_mapping[0].columns, ['wins'])

    def test_completed_suboperation_is_reused_after_failure(self):
        # Execute the actual method body without network dependencies.
        tree = ast.parse((Path(__file__).resolve().parents[1] / 'model/agents.py').read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'DataScientist')
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_design_step')
        scope = dict(globals())
        exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])), '<design step>', 'exec'), scope)
        step = scope['_design_step']
        cache = {}
        agent = SimpleNamespace(config=SimpleNamespace(load_design_step=cache.get, save_design_step=cache.__setitem__),
                                log=Mock(), agent_type=AgentType.DATA_SCIENTIST, evidence=Mock(return_value=[]),
                                invoke=Mock(side_effect=[DesignOutline(objective='Study fielding'), TimeoutError(), DesignMappings()]))
        first = step(agent, DesignOutline, 'key', {}, 'outline', 'query')
        with self.assertRaises(TimeoutError):
            step(agent, DesignMappings, 'key', {}, 'mapping')
        restored = step(agent, DesignOutline, 'key', {}, 'outline', 'query')
        self.assertEqual(first, restored)
        agent.evidence.assert_called_once_with('query')
        step(agent, DesignMappings, 'key', {}, 'mapping')
        self.assertEqual(agent.invoke.call_count, 3)
        self.assertEqual(len(cache), 2)


if __name__ == '__main__':
    unittest.main()
