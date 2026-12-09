from pathlib import Path
from contextlib import contextmanager
from typing import Any
import json
import os
import sqlite3
import fcntl

from utils.security import Security
from utils.models import LogEntry


@contextmanager
def execution_lease(security: Security, identifier: str):
    """Hold an independent lock while the trusted broker runs an experiment."""
    security.experiment_directory(identifier)
    root = security.validate_project_path(Path('.checkpoints') / identifier)
    root.mkdir(parents=True, exist_ok=True)
    with security.validate_project_path(root / 'execution.lock').open('a+b') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError('An execution process still owns this experiment.') from error
        yield


class CheckpointFiles:
    """Stores trusted workflow state outside the generated-code sandbox."""

    def __init__(self, security: Security, identifier: str) -> None:
        """Locks an experiment's checkpoint directory for one application session.

        @params {Security} security: Project path policy.
        @params {str} identifier: Experiment UUID.
        @returns {None}:
        """
        security.experiment_directory(identifier)
        self.security = security
        self.root = security.validate_project_path(Path('.checkpoints') / identifier)
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = self.path('session.lock').open('a+b')
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            self.lock.close()
            raise ValueError('Experiment is open in another application session.') from error
        try:
            with execution_lease(security, identifier):
                pass
            if not security.experiment_directory(identifier).is_dir():
                raise ValueError('Experiment no longer exists.')
            for name in ('graph.sqlite-wal', 'graph.sqlite-shm', 'graph.sqlite-journal'):
                self.path(name)
            self.connection = sqlite3.connect(self.path('graph.sqlite'), check_same_thread=False)
        except BaseException:
            self.lock.close()
            raise

    def path(self, name: str) -> Path:
        """Validates a checkpoint file path.

        @params {str} name: Internal checkpoint filename.
        @returns {Path}: Project-local path.
        """
        return self.security.validate_project_path(self.root / name)

    def write(self, name: str, value: Any) -> None:
        """Atomically replaces a JSON sidecar.

        @params {str} name: Internal filename.
        @params {Any} value: JSON-compatible state.
        @returns {None}:
        """
        target = self.path(name)
        temporary = self.path(name + '.tmp')
        with temporary.open('w', encoding='utf-8') as stream:
            json.dump(value, stream, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(target)

    def read(self, name: str) -> Any:
        """Reads a validated JSON sidecar.

        @params {str} name: Internal filename.
        @returns {Any}: Saved state.
        """
        return json.loads(self.path(name).read_text(encoding='utf-8'))

    def close(self) -> None:
        """Releases the database connection and session lock.

        @returns {None}:
        """
        self.connection.close()
        self.lock.close()

    def append_log(self, entry: LogEntry) -> None:
        """Appends one durable activity event.

        @params {LogEntry} entry: Timestamped workflow event.
        @returns {None}:
        """
        with self.path('events.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(entry.model_dump_json() + '\n')
            stream.flush()
            os.fsync(stream.fileno())

    def read_log(self) -> list[LogEntry]:
        """Reads complete events, discarding a partial final write after interruption.

        @returns {list[LogEntry]}: Saved activity events.
        """
        path = self.path('events.jsonl')
        raw = path.read_bytes()
        if raw and not raw.endswith(b'\n'):
            raw = raw[:raw.rfind(b'\n') + 1]
            with path.open('wb') as stream:
                stream.write(raw)
        return [LogEntry.model_validate_json(line) for line in raw.splitlines() if line]
