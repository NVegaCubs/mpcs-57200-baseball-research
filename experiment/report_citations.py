import re
from typing import Any

from utils.models import ResearchState


TOKEN = re.compile(r'\[\[cite:([^\]\r\n]+)\]\]')
URL = re.compile(r'https?://[^\s)\]>"<]+')


def citation_catalog(state: ResearchState) -> dict[str, dict[str, Any]]:
    """Build citation identifiers from accepted evidence and verified data only."""
    catalog = {}
    for paper in state.research_sources:
        if paper.id in state.accepted_source_ids and paper.url.startswith('https://'):
            catalog['source-' + paper.id] = {'title': paper.title, 'url': paper.url}
    for index, dataset in enumerate(state.datasets, 1):
        if dataset.verified and dataset.url.startswith('https://'):
            catalog[f'dataset-{index}'] = {'title': dataset.name, 'url': dataset.url}
    return catalog


def render_citations(report: str, catalog: dict[str, dict[str, Any]]) -> str:
    """Render only known identifiers; leave unknown tokens for the audit to reject."""
    def replace(match: re.Match) -> str:
        entry = catalog.get(match.group(1))
        if not entry:
            return match.group(0)
        label = re.sub(r'[\[\]<>\r\n]', ' ', entry['title'])
        return f"[{label}]({entry['url']})"
    return TOKEN.sub(replace, report)


def citation_issues(state: ResearchState) -> list[str]:
    """Reject ungrounded URLs and unresolved identifiers; do not infer aliases."""
    allowed = {entry['url'] for entry in citation_catalog(state).values()}
    for dataset in state.datasets:
        if dataset.verified:
            allowed.update(url for url in [dataset.url, dataset.attribution_url,
                                           dataset.download_url, *dataset.season_urls] if url)
    unknown = {url.rstrip('.,;') for url in URL.findall(state.final_report)} - allowed
    issues = []
    if unknown:
        issues.append('Unverified report URLs: ' + ', '.join(sorted(unknown)))
    unresolved = TOKEN.findall(state.final_report)
    if unresolved:
        issues.append('Unresolved citation identifiers: ' + ', '.join(sorted(set(unresolved))))
    return issues
