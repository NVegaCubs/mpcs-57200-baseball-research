from enum import StrEnum


class AgentType(StrEnum):
    """Specialized AI responsibilities."""
    RESEARCH_PLANNER = 'research_planner'
    LITERATURE_RESEARCHER = 'literature_researcher'
    RESEARCH_EVALUATOR = 'research_evaluator'
    DATA_RESEARCHER = 'data_researcher'
    DATA_SCIENTIST = 'data_scientist'
    PYTHON_DEVELOPER = 'python_developer'
    EXPERIMENT_EVALUATOR = 'experiment_evaluator'
    RESULTS_EVALUATOR = 'results_evaluator'
    RESPONSIBLE_AI_EVALUATOR = 'responsible_ai_evaluator'
    RESEARCH_WRITER = 'research_writer'


class Stage(StrEnum):
    """Non-agent graph nodes."""
    EVIDENCE_AUDIT = 'evidence_integrity_review'
    DESIGN_REVIEW = 'experiment_design_review'
    METHODOLOGY_AUDIT = 'methodology_integrity_review'
    RESEARCH_APPROVAL = 'research_approval'
    DESIGN_APPROVAL = 'design_approval'
    CODE_EVALUATION = 'code_evaluation'
    EXECUTION = 'execution'
    REPORT_EVALUATION = 'report_evaluation'
    CLARIFICATION = 'clarification'
    LIMITED_EVIDENCE = 'limited_evidence'
    RESEARCH_DECISION = 'research_decision'
    DATA_DECISION = 'data_decision'
    METHODOLOGY_DECISION = 'methodology_decision'
    SAFETY_EVALUATION = 'safety_evaluation'
    LIMITATION_APPROVAL = 'limitation_approval'
    FINISH = 'finish'
    FAILURE = 'failure'


class Status(StrEnum):
    """Workflow outcomes."""
    PENDING = 'pending'
    RUNNING = 'running'
    COMPLETED = 'completed'
    FAILED = 'failed'
    WAITING_FOR_USER = 'waiting_for_user'
    NOT_IMPLEMENTED = 'not_implemented'
    CANCELLED = 'cancelled'
    BLOCKED = 'blocked'


class EvaluationDecision(StrEnum):
    """Possible evaluation decisions."""
    APPROVE = 'approve'
    REVISE = 'revise'
    REJECT = 'reject'
    NOT_EVALUATED = 'not_evaluated'


class LogLevel(StrEnum):
    """Activity severity."""
    INFO = 'info'
    SUCCESS = 'success'
    WARNING = 'warning'
    ERROR = 'error'


class ResearchSource(StrEnum):
    """Source categories; not a list of implemented integrations."""
    ARXIV = 'arxiv'
    OPENALEX = 'openalex'
    SEMANTIC_SCHOLAR = 'semantic_scholar'
    GOOGLE_SCHOLAR = 'google_scholar'
    CROSSREF = 'crossref'
    SSRN = 'ssrn'
    FANGRAPHS = 'fangraphs'
    SABR = 'sabr'
    BASEBALL_PROSPECTUS = 'baseball_prospectus'
    BASEBALL_SAVANT = 'baseball_savant'
    MLB = 'mlb'
    YOUTUBE = 'youtube'
    GITHUB = 'github'
    BLOG = 'blog'
    ACADEMIC_JOURNAL = 'academic_journal'
    UNIVERSITY = 'university'
    CONFERENCE = 'conference'
    BOOK = 'book'
    PODCAST = 'podcast'
    OTHER = 'other'


class DatasetSource(StrEnum):
    """Potential dataset providers."""
    KAGGLE = 'kaggle'
    BASEBALL_SAVANT = 'baseball_savant'
    FANGRAPHS = 'fangraphs'
    LAHMAN = 'lahman'
    RETROSHEET = 'retrosheet'
    MLB = 'mlb'
    GITHUB = 'github'
    CHADWICK = 'chadwick'
    COTS = 'cots'
    SPOTRAC = 'spotrac'
    BASEBALL_REFERENCE = 'baseball_reference'
    OTHER = 'other'


class QuestionType(StrEnum):
    """Supported clarification widgets."""
    SINGLE_CHOICE = 'single_choice'
    MULTIPLE_CHOICE = 'multiple_choice'
    FREE_TEXT = 'free_text'


class UserDecision(StrEnum):
    """Human approval gate decisions."""
    APPROVE = 'approve'
    REVISE = 'revise'
    CANCEL = 'cancel'
    SKIP = 'skip'
    SEARCH_AGAIN = 'search_again'
    PROCEED = 'proceed'


class WorkspaceTab(StrEnum):
    """Top-level experiment navigation."""
    WORKSPACE = 'Workspace'
    RESULTS = 'Results'
    FILES = 'Files'


class WorkflowPhase(StrEnum):
    """User-facing progress phases."""
    PLANNING = 'Planning'
    RESEARCH = 'Research'
    DATA = 'Data'
    METHODOLOGY = 'Methodology'
    DEVELOPMENT = 'Development'
    EXECUTION = 'Execution'
    EVALUATION = 'Evaluation'
