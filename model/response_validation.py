from pydantic import BaseModel, ValidationError

from utils.enums import AgentType, EvaluationDecision
from utils.models import Evaluation, EvaluationResponse
from utils.workflow import evaluation_approved


def validation_details(error: BaseException, schema: type[BaseModel]) -> str:
    """Report schema field names and error categories without input values."""
    visited = set()
    current = error
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        if isinstance(current, ValidationError):
            details = []
            for item in current.errors(include_url=False, include_context=False, include_input=False)[:10]:
                location = item.get('loc', ())
                field = location[0] if location and location[0] in schema.model_fields else 'response'
                details.append(f'{field}: {item["type"]}')
            return '; '.join(dict.fromkeys(details)) or 'schema validation failed'
        current = current.__cause__ or current.__context__
    return 'structured response could not be parsed'


def saved_evaluation(response: object, agent: AgentType) -> Evaluation:
    """Attach trusted provenance after validating model-supplied evaluation content."""
    content = EvaluationResponse.model_validate(response)
    return Evaluation(agent=agent, **content.model_dump())


def failed_source(agent: AgentType, detail: str) -> Evaluation:
    """Record unavailable assessment without accepting or rejecting the source."""
    return Evaluation(agent=agent, decision=EvaluationDecision.NOT_EVALUATED,
                      summary='Source evaluation unavailable after bounded response retries.',
                      limitations=[detail])


def failed_synthesis(agent: AgentType, detail: str) -> Evaluation:
    """Preserve evidence without treating an unavailable synthesis as approval."""
    return Evaluation(agent=agent, decision=EvaluationDecision.NOT_EVALUATED,
                      summary='Literature synthesis unavailable after bounded response retries. Individual source assessments have been retained.',
                      issues=['Evidence sufficiency has not been established.'],
                      recommendations=['Retry the synthesis or review the evidence limitations.'],
                      limitations=[detail])


def source_accepted(evaluation: Evaluation) -> bool:
    """Accept only explicit approvals without blocking findings or unrelated evidence."""
    return evaluation_approved(evaluation) and evaluation.evidence_role.strip().lower() not in ('unrelated', 'not relevant')
