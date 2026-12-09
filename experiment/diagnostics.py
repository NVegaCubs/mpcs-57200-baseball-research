import json
from io import BytesIO
from pathlib import Path
import re
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

from utils.models import ExperimentMetadata
from utils.security import Security


_SECRET_KEYS = {'api_key', 'openai_api_key', 'authorization', 'password', 'secret',
                'access_token', 'refresh_token', 'cookie', 'set-cookie', 'organization'}
_OMIT_KEYS = {'sample', 'full_text', 'embedding', 'embeddings', 'api_response',
              'request_headers', 'environment', 'environ', 'generated_code', 'final_report', 'report_text', 'raw_response'}


def redact_text(value: str, secrets: tuple[str, ...] = ()) -> str:
    """Remove known credentials and common credential patterns from text."""
    for secret in secrets:
        if secret and len(secret) >= 4:
            value = value.replace(secret, '[REDACTED]')
    value = re.sub(r'\bsk-[A-Za-z0-9_-]{12,}', '[REDACTED]', value)
    value = re.sub(r'(?i)\bBearer\s+[A-Za-z0-9_.~+/=-]{8,}', 'Bearer [REDACTED]', value)
    value = re.sub(r'(?i)(\b(?:openai_api_key|api[_-]?key|password|access_token|refresh_token|secret|authorization)\b[\s"\']*[:=][\s"\']*)([^\s"\',;&}]+)',
                   r'\1[REDACTED]', value)
    value = re.sub(r'(/Users/|/home/)[^/\s"\']+', r'\1[USER]', value)
    return value


def diagnostic_value(value: Any, secrets: tuple[str, ...] = ()) -> Any:
    """Remove raw data samples, embeddings and credential fields recursively."""
    if hasattr(value, 'model_dump'):
        value = value.model_dump(mode='json')
    if isinstance(value, dict):
        return {redact_text(str(key), secrets): diagnostic_value(item, secrets)
                for key, item in value.items() if str(key).casefold() not in _SECRET_KEYS | _OMIT_KEYS}
    if isinstance(value, (list, tuple)):
        return [diagnostic_value(item, secrets) for item in value]
    if isinstance(value, str):
        return redact_text(value, secrets)
    return value


def diagnostic_json(value: Any, secrets: tuple[str, ...] = ()) -> str:
    return json.dumps(diagnostic_value(value, secrets), ensure_ascii=False, default=str, indent=2)


def archive_diagnostics(security: Security, record: ExperimentMetadata,
                        secrets: tuple[str, ...] = ()) -> bytes:
    """Export a read-only, selected-experiment diagnostic bundle, not its raw database."""
    security.experiment_directory(record.experiment_id)
    root = security.validate_project_path(Path('.checkpoints') / record.experiment_id)
    buffer = BytesIO()
    with ZipFile(buffer, 'w', ZIP_DEFLATED) as archive:
        archive.writestr('metadata.json', diagnostic_json(record, secrets))
        archive.writestr('README.txt', 'Selected experiment diagnostic export. Contains research questions, feedback, logs and available structured state. Known credentials and common credential patterns are redacted on a best-effort basis. Review before sharing. Raw datasets, environment variables, virtual environments, embeddings and checkpoint databases are excluded. Older runs may not contain the expanded diagnostic fields.\n')
        for name in ('budget.json', 'settings.json', 'diagnostics.json', 'events.jsonl'):
            path = security.validate_project_path(root / name)
            if not path.is_file():
                continue
            # Read only bounded diagnostic files, never arbitrary generated artifacts.
            if path.stat().st_size > 30_000_000:
                archive.writestr(name + '.omitted.txt', 'Diagnostic file exceeds 30 MB; omitted.\n')
                continue
            if name.endswith('.jsonl'):
                lines = []
                for line in path.read_text(encoding='utf-8').splitlines():
                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    lines.append(json.dumps(diagnostic_value(entry, secrets), ensure_ascii=False))
                archive.writestr(name, '\n'.join(lines) + '\n')
            else:
                try:
                    value = json.loads(path.read_text(encoding='utf-8'))
                except (ValueError, OSError):
                    continue
                archive.writestr(name, diagnostic_json(value, secrets))
    return buffer.getvalue()


def error_report(record: ExperimentMetadata, values: dict[str, Any], entries: list,
                 budget: Any = None, secrets: tuple[str, ...] = ()) -> str:
    """Build a copyable, experiment-wide report from recorded state and events."""
    from experiment.design import design_contract_issues, design_requirements
    from utils.models import ExperimentDesign

    excluded = {'source_catalog', 'research_sources', 'generated_code', 'final_report',
                'literature_review'}
    state = {key: value for key, value in values.items() if key not in excluded}
    state['source_counts'] = {key: len(values.get(key) or [])
                              for key in ('source_catalog', 'research_sources', 'accepted_source_ids')}
    design = values.get('experiment_design')
    checks = {}
    if design is not None:
        try:
            design = ExperimentDesign.model_validate(design)
            checks = {'contract_issues': design_contract_issues(design),
                      'essential_data': design_requirements(design)}
        except ValueError:
            checks = {'error': 'Saved methodology could not be validated.'}
    return diagnostic_json({'format_version': 1, 'experiment': record,
                            'request_budget': budget, 'methodology_checks': checks,
                            'state': state, 'events': entries}, secrets)
