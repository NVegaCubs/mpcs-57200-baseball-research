from datetime import datetime, timezone
from io import BytesIO
import hashlib
import json
import shutil
import fcntl
from pathlib import Path
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

from utils.security import Security
from utils.constants import Constants
from utils.models import ExperimentMetadata
from utils.exceptions import SecurityError
from utils.enums import Status
from experiment.checkpoints import execution_lease


class ExperimentStorage:
    """Store only metadata and final experiment files within UUID directories."""

    def __init__(self, security: Security) -> None:
        """Configures the experiment storage directory.

        @params {Security} security: Shared project path policy.
        @returns {None}:
        """
        self.security = security
        self.root = security.validate_project_path(Path(Constants.EXPERIMENT_DIRECTORY))
        self.root.mkdir(exist_ok=True)

    def create(self, question: str) -> ExperimentMetadata:
        """Allocate a new UUID directory and initial experiment metadata.

        @params {str} question: User's baseball research question.
        @returns {ExperimentMetadata}: Newly created experiment record.
        """
        record = ExperimentMetadata(experiment_id=uuid4().hex,
                                    question=question,
                                    created_at=datetime.now(timezone.utc))
        self.files(record.experiment_id).mkdir(parents=True, exist_ok=False)
        self.save(record)
        return record

    def files(self, experiment_id: str) -> Path:
        """Locate the portable files directory for an experiment.

        @params {str} experiment_id: UUID4 hex identifier.
        @returns {Path}: Validated files directory.
        """
        return self.security.validate_experiment_path(experiment_id, Path(Constants.FILES_DIRECTORY))

    def save(self, record: ExperimentMetadata) -> None:
        """Write metadata atomically to the authorized experiment directory.

        @params {ExperimentMetadata} record: Current experiment metadata.
        @returns {None}:
        """
        path = self.security.validate_experiment_path(record.experiment_id,
                    Path(Constants.FILES_DIRECTORY) / Constants.METADATA_FILENAME)
        temporary = self.security.validate_project_path(path.with_suffix('.tmp'))
        temporary.write_text(record.model_dump_json(indent=2), encoding='utf-8')
        temporary.replace(path)

    def history(self) -> list[ExperimentMetadata]:
        """Read metadata only from valid direct UUID children of experiments.
        Invalid records and symbolic links are ignored, never followed.

        @returns {list[ExperimentMetadata]}: Most recent experiment records first.
        """
        records = []
        for item in self.root.iterdir():
            if item.is_symlink() or not item.is_dir():
                continue
            try:
                path = self.security.validate_experiment_path(item.name,
                    Path(Constants.FILES_DIRECTORY) / Constants.METADATA_FILENAME)
                if path.is_file():
                    record = ExperimentMetadata.model_validate_json(path.read_text(encoding='utf-8'))
                    if record.experiment_id == item.name:
                        records.append(record)
            except (ValueError, OSError, SecurityError):
                continue
        return sorted(records, key=lambda record: record.created_at, reverse=True)

    def artifacts(self, experiment_id: str) -> list[Path]:
        """Enumerate known exportable files without following directory symlinks.
        Virtual environments and transient files are outside the export root.

        @params {str} experiment_id: UUID4 hex identifier.
        @returns {list[Path]}: Validated portable artifact paths.
        """
        root = self.files(experiment_id)
        if not root.is_dir():
            return []
        paths = []
        authorized_data = {}
        try:
            manifest = self.security.validate_experiment_path(experiment_id, root / 'data_manifest.json')
            if manifest.is_file() and manifest.stat().st_size < 1_000_000:
                authorized_data = {item['path']: item['sha256'] for item in json.loads(manifest.read_text(encoding='utf-8')) if item.get('redistributable') is True and item.get('license') and item.get('sha256')}
        except (OSError, ValueError, KeyError, SecurityError):
            authorized_data = {}
        for path in root.rglob('*'):
            if path.is_symlink() or not path.is_file():
                continue
            try:
                safe = self.security.validate_experiment_path(experiment_id, path)
            except SecurityError:
                continue
            relative = safe.relative_to(root)
            if relative.parts[0] == 'data':
                expected = authorized_data.get(str(relative))
                if not expected or safe.stat().st_size > Constants.MAX_DOWNLOAD_BYTES:
                    continue
                if hashlib.sha256(safe.read_bytes()).hexdigest() != expected:
                    continue
            if safe.suffix != '.tmp' and not any(part.startswith('.') for part in relative.parts):
                paths.append(safe)
        return sorted(paths)

    def archive(self, experiment_id: str) -> bytes:
        """Build a ZIP of portable experiment files without including the venv.

        @params {str} experiment_id: UUID4 hex identifier.
        @returns {bytes}: In-memory ZIP archive for download.
        """
        buffer = BytesIO()
        root = self.files(experiment_id)
        with ZipFile(buffer, 'w', ZIP_DEFLATED) as archive:
            for path in self.artifacts(experiment_id):
                archive.write(path, path.relative_to(root))
        return buffer.getvalue()

    def has_checkpoint(self, experiment_id: str) -> bool:
        """Checks for a saved graph and its auxiliary state.

        @params {str} experiment_id: Experiment UUID.
        @returns {bool}: True if required files are present.
        """
        try:
            self.security.experiment_directory(experiment_id)
            root = self.security.validate_project_path(Path('.checkpoints') / experiment_id)
            if self.security.validate_project_path(root / 'terminal.json').is_file():
                # Legacy checkpoints sometimes finished evaluation after blocked execution.
                view = self.security.validate_project_path(root / 'view.json')
                if not view.is_file():
                    return False
                outcome = json.loads(view.read_text(encoding='utf-8')).get('execution_result') or {}
                if outcome.get('status') != Status.BLOCKED.value:
                    return False
            return all(self.security.validate_project_path(root / name).is_file() for name in
                       ('graph.sqlite', 'settings.json', 'budget.json', 'rag.json', 'events.jsonl'))
        except (OSError, ValueError, TypeError, SecurityError):
            return False

    def delete(self, experiment_id: str) -> None:
        """Permanently removes one validated experiment directory after UI confirmation.

        The method rejects invalid identifiers, symlink roots and paths outside
        the experiment root. It uses the platform's symlink-safe tree removal.

        @params {str} experiment_id: Validated 32-character experiment identifier.
        @returns {None}:
        """
        directory = self.security.experiment_directory(experiment_id)
        if directory.parent != self.root or not directory.is_dir():
            raise SecurityError('Invalid experiment directory.')
        if not shutil.rmtree.avoids_symlink_attacks:
            raise SecurityError('Safe directory deletion is unavailable.')
        checkpoint = self.security.validate_project_path(Path('.checkpoints') / experiment_id)
        checkpoint.mkdir(parents=True, exist_ok=True)
        # Retain the lock inode so concurrent sessions cannot acquire a replacement lock.
        with self.security.validate_project_path(checkpoint / 'session.lock').open('a+b') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise ValueError('Experiment is open in another session.') from error
            with execution_lease(self.security, experiment_id):
                shutil.rmtree(directory)
            for child in checkpoint.iterdir():
                if child.name not in ('session.lock', 'execution.lock'):
                    safe = self.security.validate_project_path(child)
                    if safe.is_dir():
                        shutil.rmtree(safe)
                    else:
                        safe.unlink()
