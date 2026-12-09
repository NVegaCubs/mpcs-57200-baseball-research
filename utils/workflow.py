from utils.enums import AgentType, EvaluationDecision, Stage, Status, WorkflowPhase
from utils.models import Evaluation, ExecutionResult


def phase_for(node: str) -> WorkflowPhase:
    """Map a graph node to its presentation phase.

    @params {str} node: Graph node name.
    @returns {WorkflowPhase}: Associated workflow phase.
    """
    mapping = {
        AgentType.RESEARCH_PLANNER: WorkflowPhase.PLANNING,
        Stage.CLARIFICATION: WorkflowPhase.PLANNING,
        Stage.RESEARCH_APPROVAL: WorkflowPhase.PLANNING,
        AgentType.LITERATURE_RESEARCHER: WorkflowPhase.RESEARCH,
        AgentType.RESEARCH_EVALUATOR: WorkflowPhase.RESEARCH,
        Stage.LIMITED_EVIDENCE: WorkflowPhase.RESEARCH,
        Stage.RESEARCH_DECISION: WorkflowPhase.RESEARCH,
        AgentType.DATA_RESEARCHER: WorkflowPhase.DATA,
        Stage.DATA_DECISION: WorkflowPhase.DATA,
        Stage.EVIDENCE_AUDIT: WorkflowPhase.DATA,
        Stage.DESIGN_REVIEW: WorkflowPhase.METHODOLOGY,
        Stage.METHODOLOGY_AUDIT: WorkflowPhase.METHODOLOGY,
        AgentType.DATA_SCIENTIST: WorkflowPhase.METHODOLOGY,
        Stage.DESIGN_APPROVAL: WorkflowPhase.METHODOLOGY,
        Stage.METHODOLOGY_DECISION: WorkflowPhase.METHODOLOGY,
        AgentType.PYTHON_DEVELOPER: WorkflowPhase.DEVELOPMENT,
        AgentType.EXPERIMENT_EVALUATOR: WorkflowPhase.DEVELOPMENT,
        Stage.CODE_EVALUATION: WorkflowPhase.DEVELOPMENT,
        Stage.SAFETY_EVALUATION: WorkflowPhase.DEVELOPMENT,
        Stage.EXECUTION: WorkflowPhase.EXECUTION,
        AgentType.RESULTS_EVALUATOR: WorkflowPhase.EVALUATION,
        AgentType.RESPONSIBLE_AI_EVALUATOR: WorkflowPhase.EVALUATION,
        AgentType.RESEARCH_WRITER: WorkflowPhase.EVALUATION,
        Stage.REPORT_EVALUATION: WorkflowPhase.EVALUATION,
        Stage.LIMITATION_APPROVAL: WorkflowPhase.EVALUATION,
        Stage.FINISH: WorkflowPhase.EVALUATION,
        Stage.FAILURE: WorkflowPhase.EVALUATION,
    }
    return mapping.get(node, WorkflowPhase.PLANNING)



def execution_succeeded(result: ExecutionResult | None) -> bool:
    """Require successful execution and recorded empirical output."""
    return bool(result and result.status == Status.COMPLETED and (result.metrics or result.artifacts))


def execution_destination(result: ExecutionResult) -> str:
    """Select the next action from actual execution status, never model approval."""
    if execution_succeeded(result):
        return AgentType.RESULTS_EVALUATOR.value
    if result.status in (Status.BLOCKED, Status.CANCELLED):
        return Stage.FAILURE.value
    return AgentType.PYTHON_DEVELOPER.value


def evaluation_approved(evaluation: Evaluation | None, strict: bool = True) -> bool:
    """Keep pre-execution safety strict; allow explicit approval with nonblocking findings."""
    return bool(evaluation and evaluation.decision == EvaluationDecision.APPROVE
                and not evaluation.blocking_issues and (not strict or not evaluation.issues))


def normalize_approved_findings(evaluation: Evaluation) -> Evaluation:
    """Retain ordinary findings without mistaking them for blocking errors."""
    if evaluation_approved(evaluation, strict=False):
        return evaluation.model_copy(update={'issues': [], 'limitations': list(dict.fromkeys(
            evaluation.limitations + evaluation.issues))})
    return evaluation


def independent_review_destination(stage: Stage, evaluation: Evaluation, attempts: int, limit: int) -> str:
    """Route an independent review using its decision and explicit blocking findings."""
    approved = evaluation_approved(normalize_approved_findings(evaluation))
    if approved:
        return {Stage.EVIDENCE_AUDIT: AgentType.DATA_SCIENTIST.value,
                Stage.DESIGN_REVIEW: Stage.METHODOLOGY_AUDIT.value,
                Stage.METHODOLOGY_AUDIT: Stage.DESIGN_APPROVAL.value}[stage]
    if stage == Stage.EVIDENCE_AUDIT:
        if attempts >= limit:
            return Stage.FAILURE.value
        if evaluation.correction_area == 'research':
            return AgentType.LITERATURE_RESEARCHER.value
        if evaluation.correction_area == 'data':
            return AgentType.DATA_RESEARCHER.value
        return Stage.FAILURE.value
    return Stage.METHODOLOGY_DECISION.value if attempts >= limit else AgentType.DATA_SCIENTIST.value


def feedback_key(feedback: str) -> str:
    """Canonicalize repeated feedback without domain-specific keyword rules."""
    return ' '.join(feedback.casefold().split())


def bounded_retry(feedback: str, history: list[str], attempts: int, limit: int) -> bool:
    """Reject exhausted or previously attempted corrections."""
    return attempts < limit and feedback_key(feedback) not in {feedback_key(x) for x in history}


def design_digest(design) -> str:
    """Bind approval to the exact serialized design including dataset provenance."""
    import hashlib
    import json
    if design is None:
        return ''
    return hashlib.sha256(json.dumps(design.model_dump(mode='json'), sort_keys=True).encode()).hexdigest()


def code_digest(code: str, dependencies: list[str]) -> str:
    """Bind safety approval to the exact source and dependencies."""
    import hashlib
    import json
    return hashlib.sha256(json.dumps([code, dependencies]).encode()).hexdigest()
