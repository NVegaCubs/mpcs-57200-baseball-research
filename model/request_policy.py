from typing import Any

from utils.enums import AgentType


def request_timeout(agent: AgentType, schema: str = '') -> int:
    """Select a read timeout by operation complexity."""
    if schema in ('SearchQueries', 'SourceSelection', 'DatasetSelection', 'DatasetAssessment'):
        return 60
    return {
        AgentType.DATA_SCIENTIST: 180,
        AgentType.PYTHON_DEVELOPER: 240,
        AgentType.RESEARCH_WRITER: 240,
        AgentType.RESULTS_EVALUATOR: 180,
        AgentType.EXPERIMENT_EVALUATOR: 180,
        AgentType.RESPONSIBLE_AI_EVALUATOR: 180,
    }.get(agent, 120)


def transient_failure(error: BaseException) -> bool:
    """Recognize provider connectivity failures including wrapped exceptions."""
    names = {'APITimeoutError', 'OpenAITimeoutError', 'APIConnectionError',
             'RateLimitError', 'InternalServerError', 'ReadTimeout', 'ConnectTimeout'}
    seen = set()
    current = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if type(current).__name__ in names:
            return True
        current = current.__cause__ or current.__context__
    return False


def compact_design_context(context: dict[str, Any]) -> dict[str, Any]:
    """Keep exact inspected schemas and material evidence, omit redundant payloads."""
    result = dict(context)
    datasets = []
    for dataset in context.get('datasets', []):
        if not dataset.get('verified'):
            continue
        profile = dataset.get('profile', {})
        fields = ('name', 'source', 'url', 'description', 'verified', 'license', 'table_format')
        summary = {key: dataset[key] for key in fields if key in dataset}
        summary['profile'] = {key: value for key, value in profile.items()
                              if key not in ('sample', 'sha256', 'season_retrieval')}
        datasets.append(summary)
    result['datasets'] = datasets
    previous = result.get('experiment_design')
    if previous:
        result['experiment_design'] = {key: value for key, value in previous.items()
                                       if key != 'datasets'}
    return result
