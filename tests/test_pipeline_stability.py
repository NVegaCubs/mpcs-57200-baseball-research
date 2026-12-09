import ast
import hashlib
import json
import shutil
import subprocess
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

from experiment.catalog import (catalog_context, complete_roles, mapping_schema,
                                resolve_mappings, verified_catalog, dataset_id,
                                complete_direct_mappings, omit_unmapped_optional, recoverable_candidates)
from experiment.design import design_contract_issues, design_requirements, verified_metric_options
from experiment.execution import ExperimentExecutor
from experiment.storage import ExperimentStorage
from experiment.output_contract import source_output_issues
from model.request_policy import compact_design_context
from utils.constants import Constants
from utils.enums import AgentType, DatasetSource, EvaluationDecision, Stage, Status, UserDecision, WorkflowPhase
from utils.exceptions import StructuredResponseError
from utils.log import Log
from utils.models import (Approval, CheckResult, Dataset, DatasetSelection, DatasetAssessment,
                          DesignOutline, ExperimentDesign, Evaluation, ResearchPlan, ResearchState)
from utils.security import Security
from utils.workflow import (bounded_retry, code_digest, design_digest, evaluation_approved,
                            execution_destination, execution_succeeded, independent_review_destination,
                            normalize_approved_findings, phase_for)
import re

END = '__end__'
ROOT = Path(__file__).resolve().parents[1]


def production_methods(filename, class_name, names, scope=None):
    """Use actual method bodies when optional application packages are unavailable."""
    tree = ast.parse((ROOT / filename).read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    namespace = dict(globals()) | (scope or {})
    exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.ClassDef(name='Harness', bases=[], keywords=[], body=body, decorator_list=[])], type_ignores=[])), filename, 'exec'), namespace)
    return namespace['Harness']()


class PipelineStabilityTests(unittest.TestCase):
    def setUp(self):
        self.table = Dataset(name='Observed season data', source=DatasetSource.OTHER,
            url='https://example.org/observations.csv', verified=True,
            profile={'rows': 9355, 'columns': ['entity','season','measure','outcome','workload'],
                     'missing': {'entity':0,'season':0,'measure':0,'outcome':0,'workload':0}})
        self.complement = Dataset(name='Participation', source=DatasetSource.OTHER,
            url='https://example.org/participation.csv', verified=True,
            profile={'rows': 9355, 'columns': ['entity','season','eligible']})
        self.cancel = Event()
        self.agent = production_methods('model/agents.py', 'DataResearcher', {'run'})
        self.agent.agent_type = AgentType.DATA_RESEARCHER
        self.agent.log = Log()
        self.agent.config = SimpleNamespace(cancel=self.cancel)
        self.agent.evidence = lambda _: []
        self.agent.baseball_data = Mock()
        self.agent.baseball_data.candidates.return_value = [self.table.model_copy(update={'verified':False}), self.complement.model_copy(update={'verified':False})]
        self.agent.baseball_data.inspect.side_effect = lambda d, _: {self.table.url:self.table,self.complement.url:self.complement}[d.url]
        self.agent.baseball_data.join_profiles.return_value = []
        self.router = production_methods('orchestrator.py', 'Orchestrator', {'_bounded_node','_run_agent','_review_checkpoint','_approved','_gate_payload','_gate','_request_data','_revise_methodology','_repair','_file','_prepare_data','_execution','_report_evaluation','_finish','_failure','current_node','_code_evaluation','_safety_evaluation'}, {'interrupt':lambda _: {'decision':'approve'}})
        self.router.log = Log(); self.router.config = SimpleNamespace(cancel=self.cancel)
        self.router._enter = lambda node: setattr(self.router,'_current_node',node.value)
        self.router.agents = {kind:Mock() for kind in AgentType}
        self.router.agents[AgentType.DATA_RESEARCHER] = self.agent
        self.state = ResearchState(research_question='Forecast observed outcomes', experiment_id='a'*32)

    def assess(self, selection, assessment):
        self.agent.invoke = Mock(side_effect=[selection, assessment])

    def test_partial_dataset_reaches_audit_without_retry(self):
        self.assess(DatasetSelection(urls=[self.table.url]), DatasetAssessment(urls=[], missing='workload, subsequent outcome and eligibility'))
        result = self.router._run_agent(AgentType.DATA_RESEARCHER,self.state)
        self.assertEqual(result['datasets'], [self.table]); self.assertEqual(result['next_node'],Stage.EVIDENCE_AUDIT.value)
        self.assertEqual(result['data_attempts'],1); self.assertTrue(result['data_gap'])
        self.assertEqual(self.agent.baseball_data.inspect.call_count,1)

    def test_explicit_rejection_is_not_overridden(self):
        self.assess(DatasetSelection(urls=[self.table.url]), DatasetAssessment(urls=[self.table.url],rejected=[{'url':self.table.url,'reason':'Different competition'}]))
        result = self.router._run_agent(AgentType.DATA_RESEARCHER,self.state)
        self.assertEqual(result['datasets'],[]); self.assertIn(self.table.url,result['dataset_rejection_reasons'])
        self.assertNotEqual(result['next_node'],Stage.EVIDENCE_AUDIT.value)

    def test_complement_selection_does_not_download_same_table(self):
        self.state.datasets=[self.table]; self.state.inspected_datasets=[self.table]; self.state.data_gap='eligibility'
        self.agent.invoke=Mock(side_effect=[DatasetSelection(urls=[self.table.url]),DatasetSelection(urls=[self.table.url,self.complement.url]),DatasetAssessment(urls=[self.complement.url])])
        result=self.router._run_agent(AgentType.DATA_RESEARCHER,self.state)
        self.assertEqual({d.url for d in result['datasets']},{self.table.url,self.complement.url})
        self.agent.baseball_data.inspect.assert_called_once()
        self.assertEqual(self.agent.baseball_data.inspect.call_args.args[0].url,self.complement.url)

    def test_data_gate_does_not_restart_literature(self):
        self.state.datasets=[self.table]; self.state.data_attempts=3; self.state.data_gap='Review missing eligibility'
        self.assertIn('revise',self.router._gate_payload(Stage.DATA_DECISION,self.state)['options'])
        router=production_methods('orchestrator.py','Orchestrator',{'_gate','_gate_payload'}, {'interrupt':lambda _: {'decision':'revise'}})
        router.log=Log(); router.config=SimpleNamespace(cancel=Event()); router._current_node=''
        result=router._gate(Stage.DATA_DECISION,self.state)
        self.assertEqual(result['next_node'],AgentType.DATA_SCIENTIST.value)
        self.assertNotIn('data_attempts',result); self.assertNotIn('research_attempts',result)
        self.assertNotIn('datasets',result)

    def test_no_verified_data_never_passes(self):
        self.agent.invoke=Mock(return_value=DatasetSelection(urls=['https://unknown.example/table.csv']))
        result=self.router._run_agent(AgentType.DATA_RESEARCHER,self.state.model_copy(update={'data_attempts':2}))
        self.assertEqual(result['next_node'],Stage.DATA_DECISION.value)
        self.assertEqual(self.router._gate_payload(Stage.DATA_DECISION,self.state.model_copy(update=result))['options'],['cancel'])

    def test_legacy_recovery_rechecks_cached_file_and_explicit_rejection(self):
        with TemporaryDirectory() as directory:
            security = Security(Path(directory)); storage = ExperimentStorage(security)
            record = storage.create('Forecast observations'); self.state.experiment_id = record.experiment_id
            path = security.validate_experiment_path(record.experiment_id, Path('data') / 'cached.csv')
            path.parent.mkdir(exist_ok=True); path.write_text('measure,outcome\n1,2\n')
            table = self.table.model_copy(update={'local_path':'data/cached.csv', 'profile':self.table.profile | {'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}})
            self.state.inspected_datasets=[table]; self.state.rejected_dataset_urls=[table.url]
            self.assertEqual(recoverable_candidates(self.state,security),[table])
            self.state.dataset_rejection_reasons={table.url:'Explicit incompatible source'}
            self.assertEqual(recoverable_candidates(self.state,security),[])
            self.state.dataset_rejection_reasons={}; path.write_text('changed')
            self.assertEqual(recoverable_candidates(self.state,security),[])

    def test_full_pipeline_with_trusted_statistical_fixture(self):
        self._full_pipeline(False)

    def test_actual_langgraph_pipeline(self):
        try:
            from orchestrator import Orchestrator  # noqa: F401
            from langgraph.types import Command  # noqa: F401
        except ModuleNotFoundError as error:
            self.skipTest(f'Application dependency unavailable: {error.name}')
        self._full_pipeline(True)

    def test_pipeline_repairs_incompatible_call_without_rediscovery(self):
        self._full_pipeline(False, repair=True)

    def test_pipeline_repairs_runtime_schema_with_actual_developer(self):
        self._full_pipeline(actual_graph=False, repair="runtime")

    def _full_pipeline(self, actual_graph, repair=False):
        try:
            import numpy  # noqa: F401
            import pandas  # noqa: F401
        except ImportError:
            self.skipTest('Requires pandas and NumPy for real statistical fixture')
        # Actual production routing, state serialization, staging, execution output
        # collection and report finalization. Model responses are deterministic fixtures.
        # Only this hand-written fixture is executed outside the macOS sandbox in tests.
        with TemporaryDirectory() as directory:
            security=Security(Path(directory)); storage=ExperimentStorage(security)
            record=storage.create(self.state.research_question)
            identifier=record.experiment_id; self.state.experiment_id=identifier
            cached=security.validate_experiment_path(identifier,Path('data')/'observations.csv'); cached.parent.mkdir(exist_ok=True)
            cached.write_text('entity,season,measure,outcome,workload\n'+'\n'.join(f'{entity},{year},{entity+year-2020},{2*(entity+year-2020)+1},100' for year in range(2020,2025) for entity in range(1,21))+'\n')
            table=self.table.model_copy(update={'local_path':'data/observations.csv','profile': self.table.profile | {'rows':100,'sha256':hashlib.sha256(cached.read_bytes()).hexdigest()}})
            self.table=table
            self.agent.baseball_data.candidates.return_value=[table.model_copy(update={'verified':False})]
            self.agent.baseball_data.inspect.side_effect=None; self.agent.baseball_data.inspect.return_value=table
            self.assess(DatasetSelection(urls=[table.url]),DatasetAssessment(urls=[],missing='subsequent outcome must be derived'))
            r=self.router; r.security=security; r.storage=storage
            r.config.execution_timeout=60
            r.executor=ExperimentExecutor(r.config,r.log,security,self.cancel)
            review=Evaluation(agent=AgentType.EXPERIMENT_EVALUATOR,decision=EvaluationDecision.APPROVE,summary='Fixture approval')
            r.agents[AgentType.RESEARCH_PLANNER].run.return_value={'research_plan':ResearchPlan(objective=self.state.research_question,approach='Compare observations over time')}
            r.agents[AgentType.LITERATURE_RESEARCHER].run.return_value={'research_attempts':1}
            r.agents[AgentType.RESEARCH_EVALUATOR].run.return_value={'research_evaluation':review}
            r.agents[AgentType.EXPERIMENT_EVALUATOR].review_design.return_value=review
            r.agents[AgentType.RESPONSIBLE_AI_EVALUATOR].audit.return_value=review
            r.agents[AgentType.EXPERIMENT_EVALUATOR].run.return_value={'experiment_evaluation':review}
            r.agents[AgentType.RESULTS_EVALUATOR].run.return_value={'results_evaluation':review}
            r.agents[AgentType.RESPONSIBLE_AI_EVALUATOR].run.return_value={'responsible_ai_evaluation':review}
            r.agents[AgentType.RESEARCH_WRITER].run.return_value={'final_report':'# Fixture report\nComputed observations and forecast error are in metrics.json.'}
            scientist=production_methods('model/agents.py','DataScientist',{'run'})
            scientist.config=SimpleNamespace(model_name='fixture'); scientist.log=r.log; scientist.agent_type=AgentType.DATA_SCIENTIST
            scientist.context=lambda state: {'datasets':[d.model_dump(mode='json') for d in state.datasets], 'data_gap':state.data_gap}
            outline=DesignOutline(objective=self.state.research_question,analysis_type='predictive', features=['measure','outcome','entity','season','next_outcome'], predictor_features=['measure'], key_features=['entity','season'], target_feature='next_outcome',essential_data=['workload'], candidate_models=['linear regression'],baseline='prior outcome',validation_method='hold out final predictor season',evaluation_metrics=['MAE'],observation_unit='entity-season',eligibility='positive workload',missing_data_policy='exclude missing outcomes',temporal_alignment='exact consecutive seasons')
            def step(schema,key,context,task,**kwargs):
                if schema is DesignOutline:
                    return outline.model_copy(deep=True)
                return schema.model_validate({'feature_mapping':[{'feature':'next_outcome','dataset_id':dataset_id(table),'columns':['entity','season','outcome'],'derivation':'Join exact season+1 by entity'}], 'essential_data':['workload']})
            scientist._design_step=step; r.agents[AgentType.DATA_SCIENTIST]=scientist
            code='''import json
from pathlib import Path
import pandas as pd
import numpy as np

def main():
    root = Path(__file__).resolve().parent
    frame = pd.read_csv(root / "data" / "observations.csv")
    following = frame[["entity", "season", "outcome"]].rename(columns={"outcome": "next_outcome"})
    following["season"] -= 1
    paired = frame.merge(following, on=["entity", "season"], validate="one_to_one")
    train = paired[paired.season < paired.season.max()]
    test = paired[paired.season == paired.season.max()]
    # Fit the same ordinary least squares model using NumPy, which pandas requires.
    x_train = np.column_stack([np.ones(len(train)), train.measure])
    coefficients = np.linalg.lstsq(x_train, train.next_outcome, rcond=None)[0]
    prediction = np.column_stack([np.ones(len(test)), test.measure]) @ coefficients
    mae = np.mean(np.abs(test.next_outcome - prediction))
    baseline = np.mean(np.abs(test.next_outcome - test.outcome))
    (root / "metrics.json").write_text(json.dumps({"observations": len(paired), "mae": float(mae), "baseline_mae": float(baseline)}, allow_nan=False))

if __name__ == "__main__":
    main()
'''
            r.agents[AgentType.PYTHON_DEVELOPER].run.return_value={'generated_code':code,'dependencies':['pandas','numpy']}
            if repair == 'runtime':
                from utils.models import CodeSection, CodeRepair, CodeEdit
                # Real merge collision from a hand-written trusted fixture.
                code = code.replace('    train = paired', '    paired = paired.merge(frame[["entity", "season", "workload"]], on=["entity", "season"], suffixes=("_observed", "_copy"))\n    paired = paired[paired["workload_observed"] > 0]\n    train = paired', 1)
                bad = code.replace('paired["workload_observed"]', 'paired["workload"]')
                dev = production_methods('model/agents.py', 'PythonDeveloper', {'run'}, {'CodeSection': CodeSection})
                dev.agent_type = AgentType.PYTHON_DEVELOPER
                base = production_methods('model/agents.py', 'BaseAgent', {'context'})
                base.agent_type = dev.agent_type
                dev.context = base.context
                dev.evidence = Mock(return_value=[])
                responses = []
                def invoke(schema, context, task):
                    responses.append(context)
                    if len(responses) == 1:
                        self.assertIs(schema, CodeSection)
                        return CodeSection(code=bad, dependencies=['pandas','numpy'])
                    self.assertIs(schema, CodeRepair)
                    self.assertIn('RUNTIME_SCHEMA:', context['repair_feedback'])
                    self.assertIn('workload_observed', context['repair_feedback'])
                    self.assertNotIn('evidence', context)
                    self.assertNotIn('datasets', context['experiment_design'])
                    self.assertNotIn('season_retrieval', str(context['data_manifest']))
                    self.assertIn('previous_code', context)
                    if len(responses) == 2:
                        return CodeRepair(edits=[CodeEdit(before='nonexistent fragment', after='anything')])
                    self.assertIn('Invalid targeted edit', context['repair_feedback'])
                    return CodeRepair(edits=[CodeEdit(before='paired["workload"]', after='paired["workload_observed"]')], dependencies=['pandas','numpy'])
                dev.invoke = invoke
                r.agents[AgentType.PYTHON_DEVELOPER] = dev
            elif repair:
                # A generic stdlib API error, followed by a cosmetic repair and a real correction.
                code = code.replace('import json', 'import json\nfrom statistics import mean', 1).replace('    root = Path', '    assert mean([1, 2]) == 1.5\n    root = Path', 1)
                bad = code.replace('mean([1, 2])', 'mean([1, 2], unsupported=True)')
                r.agents[AgentType.PYTHON_DEVELOPER].run.side_effect=[
                    {'generated_code':bad,'dependencies':['pandas','numpy']},
                    {'generated_code':bad+'\n# cosmetic repair\n','dependencies':['numpy','pandas']},
                    {'generated_code':code,'dependencies':['pandas','numpy']}]
            launched = []
            # The application quality step is real; external format/lint dependencies are simulated only for this fixture.
            def quality(source,deps,path):
                compile(source,str(path),'exec'); self.assertFalse(source_output_issues(source)); path.write_text(source)
                return source,CheckResult(passed=True)
            r.quality=SimpleNamespace(evaluate=quality)
            def broker_fixture(identifier,step,timeout,log,cancel):
                if step not in ('compatibility','run'): return {'code':0,'stdout':'','stderr':'','blocked':False}
                script=storage.files(identifier)/'experiment.py'
                if step == 'compatibility':
                    if not repair: return {'code':0,'stdout':'','stderr':'','blocked':False}
                    from experiment.compatibility import PROBE_SOURCE
                    command=[sys.executable,'-I','-c',PROBE_SOURCE,str(script)]
                else:
                    from experiment.runtime_debug import RUN_SOURCE
                    if repair != 'runtime':
                        self.assertEqual(script.read_text(),code)
                    command=[sys.executable,'-u','-c',RUN_SOURCE,str(script)]
                launched.append(step)
                completed=subprocess.run(command,cwd=script.parent,capture_output=True,text=True,timeout=30)
                return {'code':completed.returncode,'stdout':completed.stdout,'stderr':completed.stderr,'blocked':False}
            services={Stage.EVIDENCE_AUDIT:r._review_checkpoint,Stage.DESIGN_REVIEW:r._review_checkpoint,Stage.METHODOLOGY_AUDIT:r._review_checkpoint,
                      Stage.RESEARCH_APPROVAL:r._gate,Stage.DESIGN_APPROVAL:r._gate}
            state=self.state; node=AgentType.RESEARCH_PLANNER.value; visited=[]
            with patch('experiment.broker.execute_via_broker',side_effect=broker_fixture):
                if actual_graph:
                    from orchestrator import Orchestrator
                    from langgraph.types import Command
                    from model.agents import DataResearcher, DataScientist
                    real = Orchestrator.__new__(Orchestrator)
                    real.__dict__.update(r.__dict__)
                    real.__dict__.pop('_enter', None)
                    real.config.max_requests = 100
                    real.config.reserved_for_later = 0
                    real._checkpoint = None
                    real_data = DataResearcher.__new__(DataResearcher)
                    real_data.__dict__.update(self.agent.__dict__)
                    real_scientist = DataScientist.__new__(DataScientist)
                    real_scientist.__dict__.update(scientist.__dict__)
                    real.agents[AgentType.DATA_RESEARCHER] = real_data
                    real.agents[AgentType.DATA_SCIENTIST] = real_scientist
                    graph = real._build_graph()
                    config = {'configurable': {'thread_id': identifier}, 'recursion_limit': 200}
                    request = state.model_dump()
                    for _ in range(5):
                        for event in graph.stream(request, config, stream_mode='updates'):
                            visited.extend(key for key in event if key != '__interrupt__')
                        snapshot = graph.get_state(config)
                        if not snapshot.next:
                            break
                        gates = [item for task in snapshot.tasks for item in task.interrupts]
                        self.assertEqual(len(gates), 1)
                        self.assertIn('approve', gates[0].value['options'])
                        request = Command(resume={'decision': 'approve'})
                    state = ResearchState.model_validate(graph.get_state(config).values)
                else:
                    for _ in range(40):
                        if node==END: break
                        visited.append(node)
                        if node in AgentType._value2member_map_:
                            kind=AgentType(node); update=r._bounded_node(kind,lambda st:r._run_agent(kind,st),state)
                        else:
                            stage=Stage(node)
                            if stage in services: action=lambda st:services[stage](stage,st)
                            else: action={Stage.CODE_EVALUATION:r._code_evaluation,Stage.SAFETY_EVALUATION:r._safety_evaluation,Stage.EXECUTION:r._execution,Stage.REPORT_EVALUATION:r._report_evaluation,Stage.FINISH:r._finish,Stage.FAILURE:r._failure}[stage]
                            update=r._bounded_node(stage,action,state)
                        state=ResearchState.model_validate_json(state.model_copy(update=update).model_dump_json()); node=state.next_node
            self.assertEqual(state.status,Status.COMPLETED, (visited,state.error))
            self.assertEqual(visited.count(AgentType.DATA_RESEARCHER.value),1)
            if repair == 'runtime':
                self.assertEqual(launched, ['compatibility', 'run', 'compatibility', 'run'])
                self.assertEqual(visited.count(AgentType.PYTHON_DEVELOPER.value), 3)
                self.assertIn('RUNTIME_SCHEMA:', state.repair_feedback_history[0])
                self.assertIn('Invalid targeted edit', state.repair_feedback_history[1])
            elif repair:
                self.assertEqual(launched, ['compatibility', 'compatibility', 'run'])
                self.assertEqual(visited.count(AgentType.PYTHON_DEVELOPER.value), 3)
                self.assertIn('unsupported', state.repair_feedback_history[0])
                self.assertIn('previously failed code', state.repair_feedback_history[1])
            self.assertEqual(state.execution_result.metrics['observations'],80)
            self.assertLess(state.execution_result.metrics['mae'],1e-8)
            self.assertEqual(state.execution_result.metrics['baseline_mae'],2.0)
            self.assertTrue((storage.files(identifier)/Constants.MARKDOWN_FILENAME).is_file())

if __name__=='__main__': unittest.main()
