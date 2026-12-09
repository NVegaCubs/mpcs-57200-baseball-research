from math import isfinite
from typing import Any

from utils.enums import Status, WorkflowPhase
from utils.models import ExperimentMetadata
from utils.workflow import execution_succeeded


def stage_views(phase: WorkflowPhase, has_decision: bool) -> list[str]:
    """Return the views relevant to a processing stage.

    @params {WorkflowPhase} phase: Processing stage.
    @params {bool} has_decision: Whether a decision exists or is pending.
    @returns {list[str]}: Available stage views.
    """
    views = ['Overview']
    if phase in (WorkflowPhase.PLANNING, WorkflowPhase.METHODOLOGY) or (
            phase in (WorkflowPhase.RESEARCH, WorkflowPhase.DATA, WorkflowPhase.EVALUATION) and has_decision):
        views.append('Research decisions')
    return views + ['Log', 'Diagnostics', 'Errors']


def results_ready(record: ExperimentMetadata, values: dict[str, Any]) -> bool:
    """Require recorded successful execution, rather than the existence of output files.

    @params {ExperimentMetadata} record: Experiment progress.
    @params {dict[str, Any]} values: Recorded workflow state.
    @returns {bool}: Whether results may be presented.
    """
    result = values.get('execution_result')
    return execution_succeeded(result) and WorkflowPhase.EXECUTION in record.visited_phases


def metric_rows(data: dict[str, Any], prefix: str = '') -> list[dict[str, str]]:
    """Flatten recorded scalar metrics without assuming a research topic.

    @params {dict[str, Any]} data: Actual metrics.
    @params {str} prefix: Parent key for nested mappings.
    @returns {list[dict[str, str]]}: Human-readable labels and values.
    """
    rows = []
    for key, value in data.items():
        label = f'{prefix} / {key}' if prefix else str(key)
        if isinstance(value, dict):
            rows.extend(metric_rows(value, label))
        elif isinstance(value, (int, float, str, bool)) and not (isinstance(value, float) and not isfinite(value)):
            rows.append({'Metric': label, 'Value': str(value)})
    return rows


def failed_phase(record: ExperimentMetadata, values: dict[str, Any], fallback: WorkflowPhase) -> WorkflowPhase:
    """Use the actual blocked execution stage even for older misrouted checkpoints."""
    result = values.get('execution_result')
    if record.status in (Status.FAILED, Status.BLOCKED, Status.CANCELLED):
        if result and result.status == Status.BLOCKED:
            return WorkflowPhase.EXECUTION
        return record.failure_phase or fallback
    return fallback


def stage_status(record: ExperimentMetadata, phase: WorkflowPhase, current: WorkflowPhase,
                 active: bool, values: dict[str, Any]) -> str:
    """Represent terminal outcomes, completed stages and pending work independently."""
    if record.status in (Status.FAILED, Status.BLOCKED, Status.CANCELLED):
        if phase == failed_phase(record, values, current):
            result = values.get('execution_result')
            if phase == WorkflowPhase.EXECUTION and result and result.status == Status.BLOCKED:
                return 'Blocked'
            return record.status.value.capitalize()
    if phase in record.visited_phases:
        return 'Completed'
    if phase == current and active:
        if record.status == Status.WAITING_FOR_USER:
            return 'Awaiting input'
        if record.status == Status.RUNNING:
            if phase == WorkflowPhase.DEVELOPMENT and values.get('repair_attempts', 0):
                return 'Repairing'
            return 'In progress'
    return 'Pending'


def primary_error(record: ExperimentMetadata, values: dict[str, Any]) -> str:
    """Prefer the original blocked execution error to misleading downstream failures."""
    result = values.get('execution_result')
    if record.status in (Status.FAILED, Status.BLOCKED) and result and result.status == Status.BLOCKED:
        return result.stderr or 'Execution security confinement could not be established.'
    return record.error


def approval_questions(gate: dict[str, Any]) -> list[dict[str, Any]]:
    """Only the clarification gate presents editable clarification questions."""
    return (gate.get('plan') or {}).get('clarifications', []) if gate.get('stage') == 'clarification' else []
