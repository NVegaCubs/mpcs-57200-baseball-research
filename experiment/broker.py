from pathlib import Path
from socket import socket
from threading import Event, Lock, Thread
from time import monotonic
from types import SimpleNamespace
from typing import Any
import json
import os
import re
import sys

from experiment.checkpoints import execution_lease
from utils.exceptions import SecurityError
from utils.log import Log
from utils.security import Security


_CLIENT_LOCK = Lock()
_CLIENT: socket | None = None
_STEPS = frozenset(('preflight', 'venv', 'dependencies', 'compatibility', 'run'))


def _send(channel: socket, payload: dict[str, Any]) -> None:
    channel.sendall((json.dumps(payload, allow_nan=False) + '\n').encode('utf-8'))


def _blocked(message: str) -> dict[str, Any]:
    return {'code': 1, 'stdout': '', 'stderr': message, 'blocked': True}


def valid_request(request: Any) -> bool:
    """Validate the closed execution protocol; commands and paths are not accepted."""
    return (isinstance(request, dict) and set(request) == {'action', 'id', 'step', 'timeout'}
            and request['action'] == 'execute'
            and isinstance(request['id'], str) and re.fullmatch('[0-9a-f]{32}', request['id']) is not None
            and isinstance(request['step'], str) and request['step'] in _STEPS
            and type(request['timeout']) is int and 1 <= request['timeout'] <= 3600)


def fixed_command(security: Security, identifier: str, step: str) -> tuple[Path, list[str], bool]:
    """Construct a fixed trusted command, never a command supplied over IPC."""
    files = security.validate_experiment_path(identifier, Path('files'))
    runtime = security.validate_experiment_path(identifier, Path('.runtime'))
    venv = security.validate_experiment_path(identifier, Path('.venv'))
    if step == 'venv':
        return runtime, [str(Path(sys._base_executable).resolve()), '-I', '-m', 'venv', '--copies', str(venv)], True
    python = security.validate_experiment_path(identifier, venv / 'bin' / 'python')
    if step == 'dependencies':
        requirements = security.validate_experiment_path(identifier, files / 'requirements.txt')
        return runtime, [str(python), '-I', '-m', 'pip', '--isolated', 'install', '--no-cache-dir',
                         '--only-binary=:all:', '--index-url', 'https://pypi.org/simple', '-r', str(requirements)], True
    if step == 'compatibility':
        from experiment.compatibility import PROBE_SOURCE
        script = security.validate_experiment_path(identifier, files / 'experiment.py')
        return runtime, [str(python), '-I', '-c', PROBE_SOURCE, str(script)], False
    if step == 'run':
        security.validate_experiment_path(identifier, files / 'experiment.py')
        from experiment.runtime_debug import RUN_SOURCE
        return files, [str(python), '-u', '-c', RUN_SOURCE, 'experiment.py'], False
    raise SecurityError('Unknown execution operation.')


class ExecutionBroker:
    """Trusted launcher-side service; launches only fixed, separately confined processes."""

    def __init__(self, security: Security, channel: socket) -> None:
        self.security = security
        self.channel = channel
        self.cancel = Event()
        self.worker: Thread | None = None
        self.send_lock = Lock()

    def send(self, value: dict[str, Any]) -> None:
        with self.send_lock:
            try:
                _send(self.channel, value)
            except OSError:
                self.cancel.set()

    def execute(self, identifier: str, step: str, timeout: int) -> None:
        # The parent never parses or reads generated datasets, scripts or output files.
        # File preparation and artifact inspection remain inside confined Streamlit.
        log = Log()
        log.persist_entry = lambda entry: self.send({'event': entry.model_dump(mode='json')})
        try:
            scope = self.security.experiment_directory(identifier)
            if not scope.is_dir():
                raise SecurityError('Experiment directory does not exist.')
            runtime = self.security.validate_experiment_path(identifier, Path('.runtime'))
            environment = self.security.runtime_environment(runtime, create=False)
            with execution_lease(self.security, identifier):
                if self.cancel.is_set():
                    result = {'code': 124, 'stdout': '', 'stderr': 'Execution cancelled before launch.', 'blocked': False}
                elif step == 'preflight':
                    for network in (True, False):
                        self.security.verify_confinement(scope, environment, self.security.root / 'run.py', network)
                    result = {'code': 0, 'stdout': '', 'stderr': '', 'blocked': False}
                else:
                    from experiment.execution import ExperimentExecutor
                    executor = ExperimentExecutor(SimpleNamespace(execution_timeout=timeout), log,
                                                  self.security, self.cancel)
                    cwd, command, network = fixed_command(self.security, identifier, step)
                    code, stdout, stderr = executor._run(scope, cwd, command, environment, network, monotonic() + timeout)
                    blocked = 'sandbox-exec: sandbox_apply:' in stderr
                    result = {'code': code, 'stdout': stdout, 'stderr': stderr, 'blocked': blocked}
        except SecurityError as error:
            result = _blocked(str(error))
        except Exception as error:
            result = _blocked('Execution broker failed: ' + Log.describe_exception(error))
        self.send({'result': result})

    def serve(self) -> None:
        try:
            with self.channel.makefile('rb') as stream:
                while True:
                    raw = stream.readline(4097)
                    if not raw or len(raw) > 4096:
                        break
                    try:
                        request = json.loads(raw)
                        if not isinstance(request, dict):
                            break
                        action = request.get('action')
                        if action == 'cancel' and set(request) == {'action'}:
                            self.cancel.set()
                        elif action == 'ping' and set(request) == {'action'}:
                            self.send({'ready': True})
                        elif valid_request(request):
                            if self.worker and self.worker.is_alive():
                                self.worker.join(timeout=.2)
                            if self.worker and self.worker.is_alive():
                                self.send({'result': _blocked('Execution broker is busy.')})
                                continue
                            self.cancel.clear()
                            self.worker = Thread(target=self.execute,
                                args=(request['id'], request['step'], request['timeout']), daemon=True)
                            self.worker.start()
                        else:
                            self.send({'result': _blocked('Invalid execution request.')})
                    except (ValueError, TypeError):
                        break
        finally:
            self.cancel.set()
            if self.worker:
                self.worker.join()
            self.channel.close()


def execute_via_broker(identifier: str, step: str, timeout: int, log: Log, cancel: Event) -> dict[str, Any]:
    """Submit a fixed execution request over the inherited private channel."""
    global _CLIENT
    with _CLIENT_LOCK:
        try:
            if _CLIENT is None:
                return _blocked('Trusted execution channel unavailable. Restart with python run.py.')
            channel = _CLIENT
            if cancel.is_set():
                return {'code': 124, 'stdout': '', 'stderr': 'Execution cancelled before launch.', 'blocked': False}
            _send(channel, {'action': 'execute', 'id': identifier, 'step': step, 'timeout': timeout})
            done = Event()

            def watch() -> None:
                while not done.wait(.1):
                    if cancel.is_set():
                        try:
                            _send(channel, {'action': 'cancel'})
                        except OSError:
                            pass
                        return
            watcher = Thread(target=watch, daemon=True)
            watcher.start()
            try:
                with channel.makefile('rb') as stream:
                    while True:
                        raw = stream.readline(1_000_001)
                        if not raw or len(raw) > 1_000_000:
                            raise OSError('Execution channel closed or response exceeded limit.')
                        message = json.loads(raw)
                        if 'event' in message:
                            from utils.models import LogEntry
                            entry = LogEntry.model_validate(message['event'])
                            log.write(entry.level, entry.component, entry.message)
                        elif 'result' in message:
                            result = message['result']
                            if (not isinstance(result, dict) or set(result) != {'code', 'stdout', 'stderr', 'blocked'}
                                    or type(result['code']) is not int or type(result['blocked']) is not bool
                                    or not isinstance(result['stdout'], str) or not isinstance(result['stderr'], str)):
                                raise ValueError('Invalid execution response.')
                            return result
                        else:
                            raise ValueError('Invalid execution response.')
            finally:
                done.set()
                watcher.join()
        except (OSError, ValueError, KeyError) as error:
            if _CLIENT is not None:
                _CLIENT.close()
                _CLIENT = None
            return _blocked('Trusted execution channel unavailable: ' + Log.describe_exception(error))


def broker_ready() -> bool:
    """Check the inherited channel without launching code or spending API requests."""
    global _CLIENT
    if _CLIENT is not None:
        return True
    with _CLIENT_LOCK:
        if _CLIENT is not None:
            return True
        try:
            descriptor = int(os.environ.pop('BASEBALL_EXECUTION_FD'))
            channel = socket(fileno=descriptor)
            channel.set_inheritable(False)
            channel.settimeout(5)
            _send(channel, {'action': 'ping'})
            with channel.makefile('rb') as stream:
                response = json.loads(stream.readline(4097))
            if response != {'ready': True}:
                channel.close()
                return False
            channel.settimeout(None)
            _CLIENT = channel
            return True
        except (OSError, ValueError, KeyError):
            if 'channel' in locals():
                channel.close()
            return False
