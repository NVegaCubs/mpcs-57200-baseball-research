import json
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator

from utils.enums import (AgentType, DatasetSource, EvaluationDecision,
                         LogLevel, QuestionType, ResearchSource, Status,
                         UserDecision, WorkflowPhase)


class ClarificationQuestion(BaseModel):
    """Question with optional predefined choices and free text."""
    id: str
    question: str
    question_type: QuestionType
    options: list[str] = Field(default_factory=list)
    allow_free_text: bool = True


class ClarificationAnswer(BaseModel):
    """Selected choices and custom response."""
    question_id: str
    selected: list[str] = Field(default_factory=list)
    text: str = ''


class Approval(BaseModel):
    """Human-in-the-loop response."""
    decision: UserDecision
    feedback: str = ''
    answers: list[ClarificationAnswer] = Field(default_factory=list)


class ResearchPlan(BaseModel):
    """Proposed research objectives and queries."""
    objective: str
    research_questions: list[str] = Field(default_factory=list)
    search_queries: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    approach: str = ''
    clarifications: list[ClarificationQuestion] = Field(default_factory=list)


class ResearchPaper(BaseModel):
    """Research item and evidence provenance."""
    id: str
    title: str
    source: ResearchSource
    url: str
    authors: list[str] = Field(default_factory=list)
    abstract: str = ''
    full_text: str | None = None
    publication_year: int | None = None
    doi: str = ''
    alternative_urls: list[str] = Field(default_factory=list)
    retrieved_url: str = ''
    retrieval_status: str = 'not_attempted'
    retrieval_attempts: list[dict[str, str]] = Field(default_factory=list)
    content_sha256: str = ''


class ResearchChunk(BaseModel):
    """An indexed passage with source metadata."""
    source_id: str
    title: str
    url: str
    text: str
    section: str = ''


class RetrievalResult(BaseModel):
    """A ranked evidence passage."""
    chunk: ResearchChunk
    similarity: float


class Dataset(BaseModel):
    """A candidate dataset; verification is explicit."""
    name: str
    source: DatasetSource
    url: str
    description: str = ''
    features: list[str] = Field(default_factory=list)
    verified: bool = False
    access_notes: str = ''
    local_path: str = ''
    license: str = ''
    attribution_url: str = ''
    redistributable: bool = False
    download_url: str = ''
    archive_member: str = ''
    profile: dict[str, Any] = Field(default_factory=dict)
    season_urls: list[str] = Field(default_factory=list)
    table_format: str = ''


class FeatureSource(BaseModel):
    """An additional inspected table used in a feature derivation."""
    dataset_url: str
    columns: list[str] = Field(default_factory=list)


class FeatureMapping(BaseModel):
    """Observed source columns supporting one proposed feature."""
    feature: str
    dataset_url: str
    columns: list[str] = Field(default_factory=list)
    derivation: str = ''
    additional_sources: list[FeatureSource] = Field(default_factory=list)
    join_keys: str = ''


class DesignOutline(BaseModel):
    """Statistical design and assumptions."""
    objective: str
    hypotheses: list[str] = Field(default_factory=list)
    features: list[str] = Field(default_factory=list)
    candidate_models: list[str] = Field(default_factory=list)
    analysis_type: str = ''
    target_feature: str = ''
    validation_method: str = ''
    evaluation_metrics: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    additional_data: str = ''
    essential_data: list[str] = Field(default_factory=list)
    beneficial_data: list[str] = Field(default_factory=list)
    optional_data: list[str] = Field(default_factory=list)
    observation_unit: str = ''
    eligibility: str = ''
    predictor_features: list[str] = Field(default_factory=list)
    key_features: list[str] = Field(default_factory=list)
    baseline: str = ''
    missing_data_policy: str = ''
    temporal_alignment: str = ''


class DesignMappings(BaseModel):
    """Verified source mappings for the selected variables."""
    feature_mapping: list[FeatureMapping] = Field(default_factory=list)


class ExperimentDesign(DesignOutline):
    """Combined statistical design and its verified data sources."""
    datasets: list[Dataset] = Field(default_factory=list)
    feature_mapping: list[FeatureMapping] = Field(default_factory=list)


class EvaluationContent(BaseModel):
    """Common fields for evaluation responses and saved assessments."""
    evidence_role: str = ""
    decision: EvaluationDecision = EvaluationDecision.NOT_EVALUATED
    summary: str = ''
    issues: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    blocking_issues: list[str] = Field(default_factory=list)
    requires_user_acknowledgment: bool = False
    acknowledgment_reason: str = ''
    correction_area: str = ''
    dimensions: dict[str, str] = Field(default_factory=dict)

    @field_validator('dimensions', mode='before')
    @classmethod
    def normalize_dimensions(cls, value: Any) -> Any:
        """Preserve structured assessment details in the saved text mapping."""
        if not isinstance(value, dict):
            return value
        return {key: item if isinstance(item, str) else json.dumps(
            item, ensure_ascii=False, sort_keys=True, allow_nan=False)
                for key, item in value.items()}


class EvaluationResponse(EvaluationContent):
    """Model output without application-controlled provenance."""
    decision: EvaluationDecision
    summary: str = Field(min_length=1)


class Evaluation(EvaluationContent):
    """Saved evaluation with application-assigned provenance."""
    agent: AgentType
    source_id: str = ""


class CheckResult(BaseModel):
    """Deterministic check result, not a safety certification."""
    passed: bool
    issues: list[str] = Field(default_factory=list)


class ExecutionResult(BaseModel):
    """Actual execution outcome, including explicitly blocked or incomplete runs."""
    status: Status = Status.PENDING
    stdout: str = ''
    stderr: str = ''
    metrics: dict[str, Any] = Field(default_factory=dict)
    artifacts: list[str] = Field(default_factory=list)
    elapsed_seconds: float = 0.0


class ExperimentFiles(BaseModel):
    """Final portable deliverables."""
    python: str = ''
    markdown: str = ''


class LogEntry(BaseModel):
    """Timestamped activity event."""
    timestamp: datetime
    level: LogLevel
    component: str
    message: str
    phase: WorkflowPhase | None = None


class ResearchState(BaseModel):
    """LangGraph state; nodes return partial dictionary updates."""
    research_question: str
    status: Status = Status.PENDING
    user_feedback: str = ''
    approval_decision: UserDecision = UserDecision.APPROVE
    decision_history: list[dict[str, Any]] = Field(default_factory=list)
    clarification_history: list[ClarificationQuestion] = Field(default_factory=list)
    literature_queries: list[str] = Field(default_factory=list)
    clarification_answers: list[ClarificationAnswer] = Field(default_factory=list)
    research_plan: ResearchPlan | None = None
    research_sources: list[ResearchPaper] = Field(default_factory=list)
    source_catalog: list[ResearchPaper] = Field(default_factory=list)
    screened_source_ids: list[str] = Field(default_factory=list)
    literature_review: str = ''
    research_evaluation: Evaluation | None = None
    datasets: list[Dataset] = Field(default_factory=list)
    inspected_datasets: list[Dataset] = Field(default_factory=list)
    experiment_design: ExperimentDesign | None = None
    generated_code: str = ''
    experiment_evaluation: Evaluation | None = None
    code_check: CheckResult | None = None
    execution_result: ExecutionResult | None = None
    results_evaluation: Evaluation | None = None
    evidence_audit: Evaluation | None = None
    design_review: Evaluation | None = None
    methodology_audit: Evaluation | None = None
    evidence_audit_attempts: int = 0
    responsible_ai_evaluation: Evaluation | None = None
    final_report: str = ''
    research_attempts: int = 0
    repair_attempts: int = 0
    error: str = ''
    experiment_id: str = ''
    skip_questions: bool = False
    allow_limited_sources: bool = False
    limited_evidence_reviewed: bool = False
    evidence_override: bool = False
    data_override: bool = False
    accepted_source_ids: list[str] = Field(default_factory=list)
    join_profiles: list[dict[str, Any]] = Field(default_factory=list)
    source_evaluations: list[Evaluation] = Field(default_factory=list)
    dependencies: list[str] = Field(default_factory=list)
    workflow_transitions: int = 0
    methodology_revisions: int = 0
    methodology_feedback_history: list[str] = Field(default_factory=list)
    data_feedback_history: list[str] = Field(default_factory=list)
    repair_feedback_history: list[str] = Field(default_factory=list)
    repair_failure_keys: list[str] = Field(default_factory=list)
    failed_code_digests: list[str] = Field(default_factory=list)
    approved_design_digest: str = ''
    approved_code_digest: str = ''
    data_attempts: int = 0
    data_gap: str = ''
    rejected_dataset_urls: list[str] = Field(default_factory=list)
    dataset_rejection_reasons: dict[str, str] = Field(default_factory=dict)
    next_node: str = ''
    gate_message: str = ''
    report_attempts: int = 0
    results_attempts: int = 0
    planner_attempts: int = 0
    safety_evaluation: Evaluation | None = None
    report_evaluation: Evaluation | None = None
    limitations_approved: bool = False
    repair_feedback: str = ''


class ExperimentMetadata(BaseModel):
    """Small persistent record used by the sidebar, not a database."""
    experiment_id: str
    question: str
    created_at: datetime
    status: Status = Status.PENDING
    visited_phases: list[WorkflowPhase] = Field(default_factory=list)
    failure_phase: WorkflowPhase | None = None
    error: str = ''


class SearchQueries(BaseModel):
    """Focused queries for external research discovery."""
    queries: list[str] = Field(default_factory=list)


class SourceSelection(BaseModel):
    """Source IDs selected from discovered metadata, never invented links."""
    ids: list[str] = Field(default_factory=list)


class CodeSection(BaseModel):
    """One syntactically complete portion of an experiment."""
    code: str
    dependencies: list[str] = Field(default_factory=list)


class CodeEdit(BaseModel):
    """Exact source fragment and its replacement."""
    before: str
    after: str


class CodeRepair(BaseModel):
    """Targeted changes to the previous approved candidate."""
    edits: list[CodeEdit] = Field(description="Exact source replacements; empty only for a substantive dependency change.")
    dependencies: list[str] = Field(description="Named package requirements, including any changed requirements.")


class DatasetSelection(BaseModel):
    """Candidate dataset identifiers and the outstanding data requirements."""
    urls: list[str] = Field(default_factory=list)
    missing: str = ''


class DatasetRejection(BaseModel):
    """Explicit reason a candidate cannot contribute to the investigation."""
    url: str
    reason: str


class DatasetAssessment(DatasetSelection):
    """Relevant inputs, including partial coverage, and explicit exclusions."""
    rejected: list[DatasetRejection] = Field(default_factory=list)
