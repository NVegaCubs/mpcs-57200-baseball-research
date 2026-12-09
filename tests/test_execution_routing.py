import json
import os
import socket
import unittest
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import patch

from experiment import broker
from experiment.checkpoints import execution_lease
from experiment.execution import ExperimentExecutor
from experiment.storage import ExperimentStorage
from utils.enums import AgentType, EvaluationDecision, Stage, Status, WorkflowPhase
from utils.log import Log
from utils.models import Evaluation, ExecutionResult, ExperimentMetadata
from utils.presentation import approval_questions, primary_error, stage_status
from utils.security import Security
from utils.workflow import execution_destination, evaluation_approved, normalize_approved_findings


class ExecutionRoutingTests(unittest.TestCase):
    def test_only_successful_execution_routes_to_evaluation(self):
        for status in Status:
            for has_output in (False, True):
                result = ExecutionResult(status=status, metrics={'observed': 1} if has_output else {})
                self.assertEqual(execution_destination(result) == AgentType.RESULTS_EVALUATOR.value,
                                 status == Status.COMPLETED and has_output)
        self.assertEqual(execution_destination(ExecutionResult(status=Status.BLOCKED)), Stage.FAILURE.value)
        self.assertEqual(execution_destination(ExecutionResult(status=Status.FAILED)), AgentType.PYTHON_DEVELOPER.value)

    def test_approval_with_limitations_does_not_block_results(self):
        assessment = Evaluation(agent=AgentType.RESULTS_EVALUATOR, decision=EvaluationDecision.APPROVE,
                                issues=['Limited sample'], limitations=['Selection bias'])
        self.assertFalse(evaluation_approved(assessment))
        normalized = normalize_approved_findings(assessment)
        self.assertTrue(evaluation_approved(normalized))
        self.assertEqual(normalized.limitations, ['Selection bias', 'Limited sample'])
        assessment.blocking_issues = ['Invalid calculation']
        self.assertFalse(evaluation_approved(normalize_approved_findings(assessment)))
        assessment.blocking_issues = []
        assessment.decision = EvaluationDecision.REVISE
        self.assertFalse(evaluation_approved(normalize_approved_findings(assessment)))

    def test_blocked_execution_is_not_evaluation_failure(self):
        record = ExperimentMetadata(experiment_id='a'*32, question='Study baseball',
            created_at=datetime.now(timezone.utc), status=Status.FAILED,
            visited_phases=list(WorkflowPhase)[:5], error='Wrong downstream error')
        values = {'execution_result': ExecutionResult(status=Status.BLOCKED, stderr='sandbox failed')}
        self.assertEqual(stage_status(record, WorkflowPhase.EXECUTION, WorkflowPhase.EVALUATION, False, values), 'Blocked')
        self.assertEqual(stage_status(record, WorkflowPhase.EVALUATION, WorkflowPhase.EVALUATION, False, values), 'Pending')
        self.assertEqual(primary_error(record, values), 'sandbox failed')

    def test_clarifications_only_at_clarification_gate(self):
        plan = {'clarifications': [{'id': 'q1', 'question': 'Which population?'}]}
        self.assertEqual(approval_questions({'stage': 'clarification', 'plan': plan}), plan['clarifications'])
        for stage in ('research_approval', 'design_approval', 'data_decision'):
            self.assertEqual(approval_questions({'stage': stage, 'plan': plan}), [])

    def test_legacy_blocked_checkpoint_is_eligible(self):
        with TemporaryDirectory() as directory:
            security = Security(Path(directory))
            storage = ExperimentStorage(security)
            record = storage.create('Study baseball')
            root = security.root / '.checkpoints' / record.experiment_id
            root.mkdir(parents=True)
            for name in ('graph.sqlite', 'settings.json', 'budget.json', 'rag.json', 'events.jsonl', 'terminal.json'):
                (root / name).touch()
            self.assertFalse(storage.has_checkpoint(record.experiment_id))
            (root / 'view.json').write_text(json.dumps({'execution_result': {'status': 'blocked'}}))
            self.assertTrue(storage.has_checkpoint(record.experiment_id))
            (root / 'view.json').write_text(json.dumps({'execution_result': {'status': 'completed'}}))
            self.assertFalse(storage.has_checkpoint(record.experiment_id))

    def test_execution_lease_prevents_parallel_runs(self):
        with TemporaryDirectory() as directory:
            security = Security(Path(directory))
            identifier = 'b'*32
            with execution_lease(security, identifier):
                with self.assertRaises(ValueError):
                    with execution_lease(security, identifier):
                        self.fail('second lock acquired')
            with execution_lease(security, identifier):
                pass

    def test_broker_accepts_fixed_requests_only(self):
        request = {'action': 'execute', 'id': 'a'*32, 'step': 'run', 'timeout': 600}
        self.assertTrue(broker.valid_request(request))
        for change in ({'id': '../outside'}, {'step': 'shell'}, {'timeout': True},
                       {'timeout': 3601}, {'command': ['anything']}, {'path': '/tmp'}):
            self.assertFalse(broker.valid_request(request | change))
        with TemporaryDirectory() as directory:
            security = Security(Path(directory))
            for step in ('venv', 'dependencies', 'run'):
                cwd, command, network = broker.fixed_command(security, request['id'], step)
                self.assertTrue(cwd.is_relative_to(security.experiment_directory(request['id'])))
                self.assertEqual(network, step != 'run')
                if step == 'run':
                    from experiment.runtime_debug import RUN_SOURCE
                    self.assertEqual(command[-4:], ['-u', '-c', RUN_SOURCE, 'experiment.py'])

    def test_broker_handshake_and_blocked_preflight(self):
        with TemporaryDirectory() as directory:
            security = Security(Path(directory))
            storage = ExperimentStorage(security)
            record = storage.create('Study baseball')
            runtime = security.experiment_directory(record.experiment_id) / '.runtime'
            security.runtime_environment(runtime)
            parent, child = socket.socketpair()
            service = broker.ExecutionBroker(security, parent)
            thread = Thread(target=service.serve, daemon=True)
            thread.start()
            try:
                with patch.dict(os.environ, {'BASEBALL_EXECUTION_FD': str(child.detach())}):
                    self.assertTrue(broker.broker_ready())
                from utils.exceptions import SecurityError
                with patch.object(security, 'verify_confinement', side_effect=SecurityError('sandbox denied')):
                    result = broker.execute_via_broker(record.experiment_id, 'preflight', 60, Log(), Event())
                    self.assertTrue(result['blocked'])
                    self.assertIn('sandbox denied', result['stderr'])
            finally:
                if broker._CLIENT:
                    broker._CLIENT.close()
                    broker._CLIENT = None
                thread.join(5)
                self.assertFalse(thread.is_alive())

    def test_executor_does_not_launch_when_probe_fails(self):
        with TemporaryDirectory() as directory:
            security = Security(Path(directory))
            storage = ExperimentStorage(security)
            record = storage.create('Study baseball')
            files = storage.files(record.experiment_id)
            (files / 'requirements.txt').write_text('')
            (files / 'experiment.py').write_text('print(1)')
            executor = ExperimentExecutor(SimpleNamespace(execution_timeout=60), Log(), security, Event())
            with patch('experiment.broker.execute_via_broker', return_value={
                    'code': 1, 'stdout': '', 'stderr': 'sandbox denied', 'blocked': True}) as request:
                result = executor.execute(record.experiment_id)
                self.assertEqual(result.status, Status.BLOCKED)
                self.assertEqual(request.call_count, 1)
                self.assertEqual(request.call_args.args[1], 'preflight')

    def test_success_requires_nonempty_artifacts(self):
        with TemporaryDirectory() as directory:
            security = Security(Path(directory))
            storage = ExperimentStorage(security)
            record = storage.create('Study baseball')
            files = storage.files(record.experiment_id)
            (files / 'requirements.txt').write_text('')
            (files / 'experiment.py').write_text('print(1)')
            executor = ExperimentExecutor(SimpleNamespace(execution_timeout=60), Log(), security, Event())
            def simulate(identifier, step, timeout, log, cancel):
                if step == 'run':
                    (files / 'metrics.json').write_text('{}')
                    (files / 'empty.csv').write_text('header\n')
                return {'code': 0, 'stdout': '', 'stderr': '', 'blocked': False}
            with patch('experiment.broker.execute_via_broker', side_effect=simulate):
                self.assertEqual(executor.execute(record.experiment_id).status, Status.FAILED)
            def success(identifier, step, timeout, log, cancel):
                if step == 'run':
                    (files / 'metrics.json').write_text('{"observations": 10}')
                return {'code': 0, 'stdout': '', 'stderr': '', 'blocked': False}
            with patch('experiment.broker.execute_via_broker', side_effect=success):
                result = executor.execute(record.experiment_id)
                self.assertEqual(result.status, Status.COMPLETED)
                self.assertEqual(result.metrics, {'observations': 10})


if __name__ == '__main__':
    unittest.main()
