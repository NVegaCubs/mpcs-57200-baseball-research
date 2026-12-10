from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
from time import monotonic
from math import ceil
from typing import TextIO
import json
import os
import signal
import subprocess
import shutil
from packaging.requirements import Requirement, InvalidRequirement

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from model.config import Config
from utils.log import Log
from utils.security import Security
from utils.enums import Status
from utils.exceptions import SecurityError
from utils.models import ExecutionResult
from experiment.output_contract import inspect_metrics


class ExperimentExecutor:
    """Creates an experiment-local venv and runs code only under OS confinement."""

    def __init__(self, config: "Config", log: Log, security: Security, cancel: Event) -> None:
        """Configures the experiment execution environment.

        @params {Config} config: Timeout and application settings.
        @params {Log} log: Live activity logger.
        @params {Security} security: Authorized filesystem and sandbox policy.
        @params {Event} cancel: Shared user cancellation signal.
        @returns {None}:
        """
        self.config = config
        self.log = log
        self.security = security
        self.cancel = cancel

    @staticmethod
    def _read_stream(stream: TextIO, name: str, queue: Queue) -> None:
        """Reads subprocess output continuously without waiting for process exit.

        @params {TextIO} stream: Standard output or error pipe.
        @params {str} name: Stream label.
        @params {Queue} queue: Thread-safe destination for lines.
        @returns {None}:
        """
        with stream:
            for line in iter(stream.readline, ''):
                queue.put((name, line[:4000]))

    def _run(self, scope: Path, cwd: Path, command: list[str], environment: dict[str, str],
             network: bool, deadline: float) -> tuple[int, str, str]:
        """Streams a confined subprocess and terminates its process group on cancellation.

        @params {Path} scope: Active experiment directory.
        @params {Path} cwd: Validated working directory inside the scope.
        @params {list[str]} command: Trusted executable with explicit arguments.
        @params {dict[str, str]} environment: Credential-free process environment.
        @params {bool} network: Whether this stage permits network access.
        @params {float} deadline: Monotonic deadline shared by all execution stages.
        @returns {tuple[int, str, str]}: Exit status and bounded output tails.
        """
        if self.cancel.is_set() or monotonic() >= deadline:
            return 124, '', 'Execution cancelled or timed out before launch.'
        process = subprocess.Popen(self.security.confinement_command(scope, command, network),
                                   cwd=cwd, env=environment, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True, errors='replace',
                                   bufsize=1, start_new_session=True,
                                   close_fds=True)
        queue: Queue = Queue(maxsize=2000)
        threads = [Thread(target=self._read_stream, args=(stream, name, queue), daemon=True)
                   for stream, name in ((process.stdout, 'stdout'), (process.stderr, 'stderr'))]
        for thread in threads:
            thread.start()
        output = {'stdout': '', 'stderr': ''}
        forced = False
        while process.poll() is None or any(thread.is_alive() for thread in threads) or not queue.empty():
            if not forced and (self.cancel.is_set() or monotonic() >= deadline):
                forced = True
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                output['stderr'] += '\nExecution cancelled or timed out.'
            try:
                name, line = queue.get(timeout=0.1)
                output[name] = (output[name] + line)[-30000:]
                self.log.info('Execution', f'{name}: {line.rstrip()}')
            except Empty:
                continue
        return (124 if forced else process.wait(), output['stdout'], output['stderr'])

    def execute(self, experiment_id: str) -> ExecutionResult:
        """Prepare and inspect files inside Streamlit; delegate fixed launches to the broker.

        @params {str} experiment_id: Active experiment UUID.
        @returns {ExecutionResult}: Actual execution status and verified output files.
        """
        from experiment.broker import execute_via_broker
        started = monotonic()
        files = self.security.validate_experiment_path(experiment_id, Path('files'))
        runtime = self.security.validate_experiment_path(experiment_id, Path('.runtime'))
        try:
            venv = self.security.validate_experiment_path(experiment_id, Path('.venv'))
            # Never run a previous experiment's writable interpreter with network access.
            for previous in (runtime, venv):
                if previous.exists():
                    if not previous.is_dir() or not shutil.rmtree.avoids_symlink_attacks:
                        raise SecurityError('Cannot safely recreate execution environment.')
                    shutil.rmtree(previous)
            self.security.runtime_environment(runtime)
            requirements = self.security.validate_experiment_path(experiment_id, files / 'requirements.txt')
            if requirements.stat().st_size > 65536:
                raise SecurityError('Dependency specification exceeds size limit.')
            for line in requirements.read_text(encoding='utf-8').splitlines():
                if not line.strip():
                    continue
                try:
                    requirement = Requirement(line)
                except InvalidRequirement as error:
                    raise SecurityError('Invalid dependency specification.') from error
                if requirement.url:
                    raise SecurityError('Direct dependency URLs are prohibited.')
            self.security.validate_experiment_path(experiment_id, files / 'experiment.py')
            probe = execute_via_broker(experiment_id, 'preflight', self.config.execution_timeout, self.log, self.cancel)
            if self.cancel.is_set():
                return ExecutionResult(status=Status.CANCELLED, stderr=probe['stderr'])
            if probe['code'] or probe['blocked']:
                raise SecurityError(probe['stderr'] or 'Experiment confinement probe failed.')
        except (SecurityError, OSError, ValueError) as error:
            message = f'Automatic execution blocked: {error}'
            self.log.warning('Execution', message)
            return ExecutionResult(status=Status.BLOCKED, stderr=message)
        deadline = started + self.config.execution_timeout
        steps = [('Creating experiment virtual environment', 'venv')]
        if requirements.stat().st_size:
            steps.append(('Installing experiment dependencies from PyPI', 'dependencies'))
        steps.append(('Checking installed library signatures offline', 'compatibility'))
        steps.append(('Running generated experiment offline', 'run'))
        stdout, stderr = '', ''
        code = 0
        compatibility = {}
        try:
            for message, step in steps:
                remaining = ceil(deadline - monotonic())
                if remaining <= 0 or self.cancel.is_set():
                    code = 124
                    stderr += '\nExecution cancelled or timed out.'
                    break
                self.log.info('Execution', message)
                outcome = execute_via_broker(experiment_id, step, remaining, self.log, self.cancel)
                code = outcome['code']
                if step == 'compatibility':
                    from experiment.compatibility import parse_probe
                    compatibility = parse_probe(outcome['stdout'])
                    if compatibility:
                        self.log.info('Execution', f"Compatibility probe inspected {compatibility.get('checked', 0)} statically resolvable calls.")
                    elif not code:
                        self.log.warning('Execution', 'No compatibility probe report; runtime checks remain necessary.')
                    if compatibility.get('issues'):
                        code = 2
                    if code and not outcome['blocked']:
                        outcome = dict(outcome, stderr='Library compatibility preflight:\n' + '\n'.join(compatibility.get('issues', [])) + '\n' + '\n'.join('COMPATIBILITY_EDIT: ' + json.dumps(edit) for edit in compatibility.get('edits', [])) + '\n' + outcome['stderr'])
                # Successful setup logs are already recorded in the activity log.
                # Keep execution result streams focused on the program or failing step.
                if step == 'run' or code or outcome['blocked']:
                    stdout = outcome['stdout'][-30000:]
                    stderr = outcome['stderr'][-30000:]
                    if step != 'run' and code:
                        stderr = f'Execution setup failed during {step}.\n' + stderr
                if outcome['blocked']:
                    self.log.warning('Execution', 'Automatic execution blocked: ' + outcome['stderr'])
                    return ExecutionResult(status=Status.BLOCKED, stdout=stdout, stderr='Automatic execution blocked: ' + outcome['stderr'],
                                           elapsed_seconds=monotonic()-started)
                if code:
                    break
        except (OSError, SecurityError) as error:
            code = 1
            stderr += f'\nExecution setup failed ({type(error).__name__}).'
        metrics = {}
        metric_issue = "metrics.json is missing beside experiment.py."
        artifacts = []
        for path in files.rglob('*'):
            try:
                path = self.security.validate_experiment_path(experiment_id, path)
                relative = path.relative_to(files)
                if not path.is_file() or relative.parts[0] in ('data',) or any(part.startswith('.') for part in relative.parts):
                    continue
                if relative.as_posix() == 'metrics.json':
                    metrics, metric_issue = inspect_metrics(path)
                    if metrics:
                        artifacts.append(str(relative))
                    continue
                if path.name in ('metadata.json', 'data_manifest.json', 'evaluation.json') or not path.stat().st_size:
                    continue
                if path.suffix == '.json' and path.stat().st_size <= 2_000_000:
                    value = json.loads(path.read_text(encoding='utf-8'))
                    if not isinstance(value, (dict, list)) or not value:
                        continue
                    artifacts.append(str(relative))
                elif path.suffix == '.csv':
                    with path.open('rb') as stream:
                        if stream.readline(65536).strip() and stream.readline(65536).strip():
                            artifacts.append(str(relative))
                elif path.suffix in ('.png', '.jpg', '.jpeg'):
                    with path.open('rb') as stream:
                        if stream.read(8).startswith((b'\x89PNG\r\n\x1a\n', b'\xff\xd8\xff')):
                            artifacts.append(str(relative))
            except (OSError, ValueError, SecurityError):
                continue
        status = Status.CANCELLED if self.cancel.is_set() else Status.COMPLETED if code == 0 else Status.FAILED
        if status == Status.COMPLETED and not metrics:
            status = Status.FAILED
            stderr = ('Output contract failed: ' + metric_issue + '\n'
                      'Compute valid results; do not replace missing statistics with zeros or fabricated values. '
                      f'Detected output artifacts: {artifacts!r}.\n'
                      'Locate the exact serialization path and verify the computed result collection is nonempty before writing. '
                      'If valid result rows already exist, preserve the calculations and serialize their actual values; '
                      'otherwise diagnose the empty sample, joins, filters or evaluation folds. '
                      'Do not change the approved methodology or merely add an empty JSON file.\n' + stderr)
        if status == Status.FAILED and compatibility.get('versions'):
            stderr += '\nInstalled experiment packages: ' + ', '.join(compatibility['versions'])[:6000]
        self.log.info('Execution', f'Process finished with status {status.value}; {len(artifacts)} output files.')
        return ExecutionResult(status=status, stdout=stdout, stderr=stderr, metrics=metrics,
                               artifacts=artifacts, elapsed_seconds=monotonic()-started)
