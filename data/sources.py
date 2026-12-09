from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import monotonic
from io import BytesIO
from pathlib import Path
import hashlib
import json
import re
from itertools import combinations
from zipfile import ZipFile
import ipaddress
import socket
import unicodedata
from urllib.parse import urljoin, urlparse, urlencode, parse_qs, unquote, urlsplit, urlunsplit, parse_qsl, quote
from xml.etree import ElementTree
from typing import Any

from bs4 import BeautifulSoup
import pandas as pd
from pypdf import PdfReader
from youtube_transcript_api import YouTubeTranscriptApi
import requests

from data.season_tables import season_candidates, season_frame
from model.config import Config
from utils.log import Log
from utils.security import Security
from utils.constants import Constants
from utils.enums import DatasetSource, ResearchSource
from utils.models import Dataset, ResearchPaper


class PublicHTTP:
    """Bounded, unauthenticated retrieval of public Internet resources."""

    def __init__(self, log: Log, cancel: Event | None = None) -> None:
        """Initializes a public resource client with no local credential discovery.

        @params {Log} log: Session activity logger.
        @params {Event | None} cancel: Cooperative cancellation signal.
        @returns {None}:
        """
        self.log = log
        self.cancel = cancel

    @staticmethod
    def validate_url(url: str) -> None:
        """Rejects non-HTTPS, credential-bearing and non-public destinations.

        @params {str} url: External source URL.
        @returns {None}: Raises ValueError for a disallowed destination.
        """
        parsed = urlparse(url)
        if (parsed.scheme != 'https' or not parsed.hostname or parsed.username or
                parsed.password or parsed.port not in (None, 443)):
            raise ValueError('Only public HTTPS URLs are accepted.')
        for result in socket.getaddrinfo(parsed.hostname, 443, type=socket.SOCK_STREAM):
            if not ipaddress.ip_address(result[4][0]).is_global:
                raise ValueError('Private or non-public network destination rejected.')

    def get(self, url: str, limit: int = Constants.MAX_DOWNLOAD_BYTES) -> tuple[bytes, str, str]:
        """Downloads a bounded public response, validating every redirect.

        @params {str} url: Public HTTPS resource to download.
        @params {int} limit: Maximum decompressed response size in bytes.
        @returns {tuple[bytes, str, str]}: Response body, media type and final URL.
        """
        with requests.Session() as session:
            session.trust_env = False
            for _ in range(5):
                if self.cancel and self.cancel.is_set():
                    raise RuntimeError("Experiment cancelled.")
                self.validate_url(url)
                with session.get(url, timeout=Constants.HTTP_TIMEOUT, stream=True,
                                 allow_redirects=False,
                                 headers={'User-Agent': 'BaseballResearch/1.0 (research)'}) as response:
                    if response.is_redirect:
                        url = urljoin(url, response.headers['Location'])
                        continue
                    response.raise_for_status()
                    chunks = bytearray()
                    for chunk in response.iter_content(65536):
                        if self.cancel and self.cancel.is_set():
                            raise RuntimeError("Experiment cancelled.")
                        chunks.extend(chunk)
                        if len(chunks) > limit:
                            raise ValueError('Public resource exceeds download limit.')
                    return bytes(chunks), response.headers.get('Content-Type', ''), url
        raise ValueError('Too many redirects.')


class ResearchData:
    """Search free academic indexes and optional OpenAI web discovery."""

    def __init__(self, config: Config, log: Log) -> None:
        """Connects discovery to the shared request budget and activity logger.

        @params {Config} config: Application configuration.
        @params {Log} log: Session logger.
        @returns {None}:
        """
        self.config = config
        self.log = log
        self.http = PublicHTTP(log, config.cancel)
        self._provider_cooldown: dict[str, float] = {}

    @staticmethod
    def source_type(url: str) -> ResearchSource:
        """Classifies a source from its actual URL rather than an invented label.

        @params {str} url: Verified discovery URL.
        @returns {ResearchSource}: Best matching source category.
        """
        host = urlparse(url).hostname or ''
        mapping = {'arxiv.org': ResearchSource.ARXIV, 'fangraphs.com': ResearchSource.FANGRAPHS,
                   'sabr.org': ResearchSource.SABR, 'youtube.com': ResearchSource.YOUTUBE,
                   'youtu.be': ResearchSource.YOUTUBE, 'github.com': ResearchSource.GITHUB,
                   'baseballprospectus.com': ResearchSource.BASEBALL_PROSPECTUS,
                   'baseballsavant.mlb.com': ResearchSource.BASEBALL_SAVANT,
                   'mlb.com': ResearchSource.MLB, 'ssrn.com': ResearchSource.SSRN,
                   'semanticscholar.org': ResearchSource.SEMANTIC_SCHOLAR}
        return next((kind for domain, kind in mapping.items()
                     if host == domain or host.endswith('.' + domain)), ResearchSource.OTHER)

    @staticmethod
    def normalize_doi(value: str) -> str:
        """Extracts a DOI from metadata or a DOI resolver URL.

        @params {str} value: DOI or URL.
        @returns {str}: Normalized DOI, or an empty string.
        """
        value = unquote(value or '').strip().lower()
        match = re.fullmatch(r'(?:https?://(?:dx\.)?doi\.org/|doi:\s*)?(10\.\d{4,9}/[^\s?#]+)', value.split('?')[0].split('#')[0])
        return match.group(1) if match else ''

    @staticmethod
    def title_key(value: str) -> str:
        """Normalizes publication titles for exact metadata matching.

        @params {str} value: Publication title.
        @returns {str}: Case-folded alphanumeric words.
        """
        return ' '.join(re.findall(r'[^\W_]+', unicodedata.normalize('NFKC', value).casefold()))

    @staticmethod
    def url_key(value: str) -> str:
        """Removes tracking parameters and fragment identifiers.

        @params {str} value: Public source URL.
        @returns {str}: Comparison URL.
        """
        parts = urlsplit(value)
        query = urlencode([(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
                           if not k.lower().startswith('utm_') and k.lower() not in {'fbclid', 'gclid'}])
        return urlunsplit((parts.scheme, parts.netloc.lower(), parts.path, query, ''))

    @classmethod
    def same_paper(cls, first: ResearchPaper, second: ResearchPaper) -> bool:
        """Matches stable identifiers, URLs and unambiguous title metadata.

        @params {ResearchPaper} first: Existing publication.
        @params {ResearchPaper} second: Candidate publication.
        @returns {bool}: Whether both records describe the same publication.
        """
        a = cls.normalize_doi(first.doi or first.url)
        b = cls.normalize_doi(second.doi or second.url)
        if a and b:
            return a == b
        if first.content_sha256 and first.content_sha256 == second.content_sha256:
            return True
        if {cls.url_key(u) for u in [first.url, *first.alternative_urls]} & {cls.url_key(u) for u in [second.url, *second.alternative_urls]}:
            return True
        key = cls.title_key(first.title)
        if len(key.split()) < 5 or key != cls.title_key(second.title):
            return False
        if first.publication_year and second.publication_year and abs(first.publication_year - second.publication_year) > 1:
            return False
        if first.authors and second.authors and not ({cls.title_key(a) for a in first.authors} & {cls.title_key(a) for a in second.authors}):
            return False
        return True

    @classmethod
    def merge_papers(cls, first: ResearchPaper, second: ResearchPaper) -> ResearchPaper:
        """Combines provenance while preserving the original checkpoint identifier.

        @params {ResearchPaper} first: Existing publication record.
        @params {ResearchPaper} second: Additional metadata or retrieved evidence.
        @returns {ResearchPaper}: Combined record.
        """
        urls = list(dict.fromkeys([first.url, *first.alternative_urls, second.url, *second.alternative_urls]))
        best = first if first.full_text or not second.full_text else second
        attempts = [*first.retrieval_attempts, *second.retrieval_attempts]
        return first.model_copy(update={
            'doi': first.doi or second.doi, 'authors': first.authors or second.authors,
            'publication_year': first.publication_year or second.publication_year,
            'abstract': max([first.abstract, second.abstract], key=len),
            'alternative_urls': [u for u in urls if u != first.url],
            'full_text': best.full_text, 'retrieved_url': best.retrieved_url,
            'content_sha256': best.content_sha256,
            'retrieval_status': best.retrieval_status if best.full_text else (second.retrieval_status if second.retrieval_attempts else first.retrieval_status),
            'retrieval_attempts': [dict(items) for items in dict.fromkeys(tuple(sorted(a.items())) for a in attempts)],
        })

    @classmethod
    def deduplicate(cls, papers: list[ResearchPaper]) -> list[ResearchPaper]:
        """Combines repeated discoveries without changing existing identifiers.

        @params {list[ResearchPaper]} papers: Candidate publication records.
        @returns {list[ResearchPaper]}: Unique publication records.
        """
        unique: list[ResearchPaper] = []
        for paper in papers:
            match = next((i for i, old in enumerate(unique) if cls.same_paper(old, paper)), None)
            if match is None:
                unique.append(paper)
            else:
                unique[match] = cls.merge_papers(unique[match], paper)
        return unique

    @staticmethod
    def paper(url: str, title: str, abstract: str = '', doi: str = '',
              authors: list[str] | None = None, year: int | None = None,
              alternatives: list[str] | None = None) -> ResearchPaper:
        """Creates a provenance record for an actual discovered URL.

        @params {str} url: Source URL returned by a discovery service.
        @params {str} title: Source title.
        @params {str} abstract: Available discovery excerpt.
        @params {str} doi: Publication DOI.
        @params {list[str] | None} authors: Author names.
        @params {int | None} year: Publication year.
        @params {list[str] | None} alternatives: Additional public locations.
        @returns {ResearchPaper}: Candidate research record.
        """
        return ResearchPaper(id=hashlib.sha256(url.encode()).hexdigest()[:16],
                             title=title or url, url=url, abstract=abstract,
                             source=ResearchData.source_type(url),
                             doi=ResearchData.normalize_doi(doi or url), authors=authors or [],
                             publication_year=year, alternative_urls=list(dict.fromkeys(
                                 u for u in (alternatives or []) if u and u.startswith('https://') and u != url)))

    def search_arxiv(self, query: str) -> list[ResearchPaper]:
        """Searches arXiv's public Atom endpoint for a targeted query.

        @params {str} query: Research search phrase.
        @returns {list[ResearchPaper]}: Metadata for discovered papers.
        """
        url = 'https://export.arxiv.org/api/query?' + urlencode(
            {'search_query': 'all:' + ' AND all:'.join(query.split()[:8]), 'max_results': 5})
        body, _, _ = self.http.get(url)
        root = ElementTree.fromstring(body)
        ns = {'a': 'http://www.w3.org/2005/Atom'}
        papers = []
        for entry in root.findall('a:entry', ns):
            link = entry.findtext('a:id', '', ns).replace('http://', 'https://')
            if '/abs/' in link:
                papers.append(self.paper(link, ' '.join(entry.findtext('a:title', '', ns).split()),
                                         entry.findtext('a:summary', '', ns)))
        return papers

    def search_openalex(self, query: str) -> list[ResearchPaper]:
        """Searches OpenAlex for open-access research locations.

        @params {str} query: Research search phrase.
        @returns {list[ResearchPaper]}: Candidate open-access research records.
        """
        url = 'https://api.openalex.org/works?' + urlencode(
            {'search': query, 'per-page': 5, 'filter': 'is_oa:true'})
        body, _, _ = self.http.get(url)
        papers = []
        for work in json.loads(body).get('results', []):
            location = work.get('best_oa_location') or {}
            link = location.get('pdf_url') or location.get('landing_page_url') or work.get('doi')
            if link and link.startswith('https://'):
                index = work.get('abstract_inverted_index') or {}
                words = sorted((position, word) for word, positions in index.items() for position in positions)
                papers.append(self.openalex_paper(work, link, ' '.join(word for _, word in words)))
        return papers

    def search_crossref(self, query: str) -> list[ResearchPaper]:
        """Searches Crossref's public metadata service.

        @params {str} query: Targeted research phrase.
        @returns {list[ResearchPaper]}: Discovered DOI records.
        """
        body, _, _ = self.http.get('https://api.crossref.org/works?' + urlencode(
            {'query.bibliographic': query, 'rows': 4}))
        return [self.crossref_paper(item)
                for item in json.loads(body).get('message', {}).get('items', [])
                if item.get('URL', '').startswith('https://')]

    def crossref_paper(self, item: dict[str, Any]) -> ResearchPaper:
        """Preserves DOI metadata and publisher links from Crossref.

        @params {dict[str, Any]} item: Crossref work metadata.
        @returns {ResearchPaper}: Publication record.
        """
        year_parts = (item.get('published') or item.get('issued') or {}).get('date-parts') or [[]]
        return self.paper(item['URL'], (item.get('title') or [''])[0],
                          BeautifulSoup(item.get('abstract') or '', 'html.parser').get_text(' ', strip=True),
                          doi=item.get('DOI') or '',
                          authors=[' '.join(filter(None, [a.get('given'), a.get('family')])) for a in item.get('author', [])],
                          year=year_parts[0][0] if year_parts[0] else None,
                          alternatives=[link.get('URL') for link in item.get('link', [])])

    def openalex_paper(self, work: dict[str, Any], url: str, abstract: str = '') -> ResearchPaper:
        """Preserves all known public locations for an OpenAlex work.

        @params {dict[str, Any]} work: OpenAlex work metadata.
        @params {str} url: Primary location.
        @params {str} abstract: Reconstructed abstract.
        @returns {ResearchPaper}: Publication record.
        """
        locations = [work.get('best_oa_location') or {}, work.get('primary_location') or {}, *(work.get('locations') or [])]
        alternatives = [location.get(key) for location in locations for key in ('pdf_url', 'landing_page_url')]
        alternatives.append(work.get('doi'))
        return self.paper(url, work.get('display_name') or work.get('title') or '', abstract,
                          doi=work.get('doi') or '', year=work.get('publication_year'),
                          authors=[(a.get('author') or {}).get('display_name', '') for a in work.get('authorships', [])],
                          alternatives=alternatives)

    def search_semantic_scholar(self, query: str) -> list[ResearchPaper]:
        """Queries the public Semantic Scholar graph endpoint without credentials.

        @params {str} query: Targeted research phrase.
        @returns {list[ResearchPaper]}: Discovered paper records, subject to free rate limits.
        """
        body, _, _ = self.http.get('https://api.semanticscholar.org/graph/v1/paper/search?' + urlencode(
            {'query': query, 'limit': 4, 'fields': 'title,url,abstract,openAccessPdf,externalIds,authors,year'}))
        papers = []
        for item in json.loads(body).get('data', []):
            url = (item.get('openAccessPdf') or {}).get('url') or item.get('url')
            if url and url.startswith('https://'):
                papers.append(self.paper(url, item.get('title', ''), item.get('abstract') or '',
                                         doi=(item.get('externalIds') or {}).get('DOI') or '',
                                         authors=[a.get('name', '') for a in item.get('authors', [])],
                                         year=item.get('year'), alternatives=[item.get('url')]))
        return papers

    def search_web(self, query: str) -> list[ResearchPaper]:
        """Uses OpenAI web search and extracts only returned citation URLs.

        @params {str} query: Search instructions, never local files or credentials.
        @returns {list[ResearchPaper]}: Cited source links from the tool response.
        """
        if not self.config.web_search_enabled:
            return []
        self.config.reserve_request()
        response = self.config.client.responses.create(
            model=self.config.model_name, tools=[{'type': 'web_search'}],
            input=('Find publicly accessible primary sources for the following research '
                   'question. Search academic repositories, credible baseball sites, '
                   'research presentations and public data repositories fairly. Cite '
                   'direct source URLs. Do not invent citations. ' + query),
            max_output_tokens=1600, store=False)
        papers = []
        for item in response.output:
            for content in getattr(item, 'content', []) or []:
                for annotation in getattr(content, 'annotations', []) or []:
                    if getattr(annotation, 'type', '') == 'url_citation':
                        papers.append(self.paper(annotation.url, annotation.title))
        self.log.info('ResearchData', f'Web discovery returned {len(papers)} cited links.')
        return papers

    def alternative_metadata(self, paper: ResearchPaper) -> ResearchPaper:
        """Finds publisher and repository alternatives using exact work metadata.

        @params {ResearchPaper} paper: Publication with an unsuccessful retrieval.
        @returns {ResearchPaper}: Publication with additional candidate locations.
        """
        if self.config.cancel.is_set():
            return paper
        doi = self.normalize_doi(paper.doi or paper.url)
        try:
            if doi:
                url = 'https://api.openalex.org/works/https://doi.org/' + quote(doi, safe='/')
                body, _, _ = self.http.get(url, 2_000_000)
                works = [json.loads(body)]
            else:
                body, _, _ = self.http.get('https://api.openalex.org/works?' + urlencode(
                    {'search': paper.title, 'per-page': 3}), 2_000_000)
                works = json.loads(body).get('results', [])
            for work in works:
                location = work.get('best_oa_location') or work.get('primary_location') or {}
                url = location.get('pdf_url') or location.get('landing_page_url') or work.get('doi')
                if url and url.startswith('https://'):
                    candidate = self.openalex_paper(work, url)
                    if self.same_paper(paper, candidate):
                        paper = self.merge_papers(paper, candidate)
        except Exception as error:
            self.log.warning('ResearchData', f'OpenAlex location lookup failed ({self.log.describe_exception(error)}).')
        if self.config.cancel.is_set():
            return paper
        try:
            doi = self.normalize_doi(paper.doi or paper.url)
            if doi:
                body, _, _ = self.http.get('https://api.crossref.org/works/' + quote(doi, safe='/'), 2_000_000)
                items = [json.loads(body).get('message', {})]
            else:
                body, _, _ = self.http.get('https://api.crossref.org/works?' + urlencode(
                    {'query.title': paper.title, 'rows': 3}), 2_000_000)
                items = json.loads(body).get('message', {}).get('items', [])
            for item in items:
                if item.get('URL', '').startswith('https://'):
                    candidate = self.crossref_paper(item)
                    if self.same_paper(paper, candidate):
                        paper = self.merge_papers(paper, candidate)
        except Exception as error:
            self.log.warning('ResearchData', f'Crossref location lookup failed ({self.log.describe_exception(error)}).')
        return paper

    @classmethod
    def document_links(cls, soup: BeautifulSoup, url: str) -> list[str]:
        """Extracts article-specific links advertised by a publisher page.

        @params {BeautifulSoup} soup: Publisher landing page.
        @params {str} url: Resolved public URL.
        @returns {list[str]}: Candidate article locations.
        """
        links = [node.get('content', '') for node in soup.find_all('meta')
                 if str(node.get('name', '')).lower() in {'citation_pdf_url', 'citation_fulltext_html_url'}]
        links.extend(node.get('href', '') for node in soup.find_all('link')
                     if str(node.get('type', '')).lower() == 'application/pdf')
        return list(dict.fromkeys(urljoin(url, link) for link in links if link and urljoin(url, link).startswith('https://')))

    @classmethod
    def extract_document(cls, body: bytes, media: str, paper: ResearchPaper) -> str:
        """Extracts bounded text and checks publication identity and body coverage.

        @params {bytes} body: Public response body.
        @params {str} media: Response media type.
        @params {ResearchPaper} paper: Expected publication.
        @returns {str}: Validated article text, or raises ValueError.
        """
        identity = ''
        if body.startswith(b'%PDF') or 'application/pdf' in media:
            reader = PdfReader(BytesIO(body))
            if len(reader.pages) > 150:
                raise ValueError('Document exceeds page limit.')
            text = '\n'.join(page.extract_text() or '' for page in reader.pages)
            identity = str((reader.metadata or {}).get('/Title', ''))
        elif 'html' in media or body.lstrip().lower().startswith((b'<!doctype html', b'<html')):
            soup = BeautifulSoup(body, 'html.parser')
            meta = soup.find('meta', attrs={'name': 'citation_title'})
            identity = str(meta.get('content', '')) if meta else ''
            for node in soup(['script', 'style', 'nav', 'footer', 'header', 'aside']):
                node.decompose()
            article = (soup.select_one('article, #article-body, .article-body, .article__body, #fulltext, .fulltext, #body, [itemprop="articleBody"]') or soup.find('main'))
            if article is None:
                raise ValueError('No identifiable article body.')
            text = article.get_text(' ', strip=True)
            # A long abstract or landing page is not a full article.
            headings = ' '.join(h.get_text(' ', strip=True) for h in article.find_all(['h2', 'h3', 'h4'])).lower()
            if not re.search(r'\b(methods?|methodology|results?|discussion|conclusions?|references|materials|findings|analysis)\b', headings):
                raise ValueError('Article body sections not established.')
            if any(term in text[:4000].lower() for term in ('subscribe to read', 'sign in to read', 'purchase access')):
                raise ValueError('Article access is restricted.')
        elif media.startswith('text/plain'):
            text = body.decode('utf-8', errors='replace')
        else:
            raise ValueError('Unsupported document format.')
        if text.count('\ufffd') > max(20, len(text) // 100):
            raise ValueError('PDF or text extraction is too corrupted.')
        if len(text) < 1500:
            raise ValueError('Extracted text is too short.')
        title = cls.title_key(paper.title)
        lead = cls.title_key(identity + ' ' + text[:12000])
        words = {w for w in title.split() if len(w) > 3}
        if identity and cls.title_key(identity) == title:
            pass
        elif len(words) >= 3 and not (title in lead or len(words & set(lead.split())) / len(words) >= .85):
            raise ValueError('Document title does not match expected publication.')
        if len(words) < 3 and title not in lead:
            raise ValueError('Document identity could not be established.')
        if paper.abstract and len(text) < max(2500, len(paper.abstract) * 1.6):
            raise ValueError('Extracted content may contain only the abstract.')
        return text

    @staticmethod
    def retrieval_failure(error: Exception) -> str:
        """Classifies an unsuccessful retrieval without claiming global unavailability.

        @params {Exception} error: Retrieval or extraction failure.
        @returns {str}: Retrieval status.
        """
        status = getattr(getattr(error, 'response', None), 'status_code', None)
        if status == 429:
            return 'rate_limited'
        if status in (401, 403, 451):
            return 'access_restricted'
        if status in (404, 410):
            return 'invalid_link'
        if isinstance(error, (requests.RequestException, OSError)):
            return 'network_error'
        return 'extraction_failed'

    def fetch_document(self, paper: ResearchPaper) -> ResearchPaper:
        """Tries public article locations before recording retrieval limitations.

        @params {ResearchPaper} paper: Candidate publication.
        @returns {ResearchPaper}: Accessible evidence and retrieval provenance.
        """
        if self.config.cancel.is_set() or paper.full_text:
            return paper
        attempts = list(paper.retrieval_attempts)
        url = paper.url
        if paper.source == ResearchSource.ARXIV and '/abs/' in url:
            url = url.replace('/abs/', '/pdf/')
        if paper.source == ResearchSource.YOUTUBE:
            try:
                parsed = urlparse(url)
                video_id = (parse_qs(parsed.query).get('v', [''])[0] or parsed.path.rstrip('/').split('/')[-1])
                if not re.fullmatch(r'[A-Za-z0-9_-]{11}', video_id):
                    raise ValueError('Not a supported video URL.')
                with requests.Session() as session:
                    session.trust_env = False
                    transcript = YouTubeTranscriptApi(http_client=session).fetch(video_id)
                    text = '\n'.join(snippet.text for snippet in transcript)
                if not 1500 <= len(text) <= Constants.MAX_DOCUMENT_CHARS:
                    raise ValueError('Transcript outside text limits.')
                attempts.append({'url': url, 'status': 'transcript_retrieved'})
                return paper.model_copy(update={'full_text': text, 'retrieved_url': url, 'retrieval_status': 'transcript_retrieved', 'retrieval_attempts': attempts,
                                                'content_sha256': hashlib.sha256(text.encode()).hexdigest()})
            except Exception as error:
                attempts.append({'url': url, 'status': self.retrieval_failure(error), 'detail': self.log.describe_exception(error)})
                return paper.model_copy(update={'retrieval_status': attempts[-1]['status'], 'retrieval_attempts': attempts})
        queue = [url, *paper.alternative_urls]
        doi = self.normalize_doi(paper.doi or paper.url)
        if doi:
            queue.append('https://doi.org/' + doi)
        seen: set[str] = set()
        enriched = False
        while len(seen) < 8 and not self.config.cancel.is_set():
            if not queue or (len(seen) >= 3 and not enriched):
                if enriched and not queue:
                    break
                if not enriched:
                    enriched = True
                    paper = self.alternative_metadata(paper)
                    queue.extend(paper.alternative_urls)
                    if paper.doi:
                        queue.append('https://doi.org/' + paper.doi)
                if not queue:
                    break
            candidate = queue.pop(0)
            key = self.url_key(candidate)
            if key in seen:
                continue
            seen.add(key)
            final = candidate
            try:
                body, media, final = self.http.get(candidate, 15_000_000)
                if 'html' in media or body.lstrip().lower().startswith((b'<!doctype html', b'<html')):
                    queue[0:0] = self.document_links(BeautifulSoup(body, 'html.parser'), final)
                text = self.extract_document(body, media, paper)
                digest = hashlib.sha256(self.title_key(text).encode()).hexdigest()
                status = 'full_text_retrieved' if self.url_key(candidate) == self.url_key(paper.url) else 'alternative_retrieved'
                if len(text) > Constants.MAX_DOCUMENT_CHARS:
                    status = 'excerpt_retrieved'
                    text = text[:Constants.MAX_DOCUMENT_CHARS]
                attempts.append({'url': candidate, 'resolved_url': final, 'status': status})
                self.log.success('ResearchData', f'Retrieved article text: {paper.title} ({len(text)} chars) from {final}.')
                return paper.model_copy(update={'full_text': text, 'retrieved_url': final,
                                                'retrieval_status': status, 'retrieval_attempts': attempts,
                                                'content_sha256': digest})
            except Exception as error:
                status = self.retrieval_failure(error)
                attempts.append({'url': candidate, 'resolved_url': final, 'status': status,
                                 'detail': self.log.describe_exception(error)})
                self.log.warning('ResearchData', f'{paper.title}: {status} ({self.log.describe_exception(error)}).')
        status = 'cancelled' if self.config.cancel.is_set() else 'abstract_only' if paper.abstract else 'not_retrieved'
        return paper.model_copy(update={'retrieval_status': status, 'retrieval_attempts': attempts})

    def discover(self, queries: list[str], fetch_text: bool = True) -> list[ResearchPaper]:
        """Runs independent academic searches and web discovery, then fetches texts.

        @params {list[str]} queries: Targeted queries from the research agent.
        @params {bool} fetch_text: Whether to retrieve documents immediately.
        @returns {list[ResearchPaper]}: Deduplicated candidate records with access status.
        """
        groups: list[list[ResearchPaper]] = []
        queries = queries[:4]
        # Avoid bursts against the same provider. A rate-limited provider is paused
        # for this discovery cycle and subsequent cycles during the cooldown.
        for method in (self.search_arxiv, self.search_openalex, self.search_crossref, self.search_semantic_scholar):
            name = method.__name__
            if self._provider_cooldown.get(name, 0) > monotonic():
                self.log.info('ResearchData', f'{name}: skipped during rate-limit cooldown.')
                continue
            for query in queries:
                if self.config.cancel.is_set():
                    raise RuntimeError('Experiment cancelled.')
                self.log.info('ResearchData', f'{name}: {query}')
                try:
                    groups.append(method(query))
                except Exception as error:
                    self.log.warning('ResearchData', f'{name} unavailable ({self.log.describe_exception(error)}).')
                    if isinstance(error, requests.HTTPError) and error.response is not None and error.response.status_code == 429:
                        retry_after = error.response.headers.get('Retry-After', '60')
                        self._provider_cooldown[name] = monotonic() + (max(60, int(retry_after)) if retry_after.isdigit() else 60)
                        break
                if self.config.cancel.wait(1):
                    raise RuntimeError('Experiment cancelled.')
        try:
            groups.append(self.search_web('\n'.join(queries)))
        except Exception as error:
            self.log.warning('ResearchData', f'OpenAI web search unavailable ({type(error).__name__}).')
        # Interleave result groups so one provider cannot consume the entire source budget.
        merged = []
        for rank in range(max((len(group) for group in groups), default=0)):
            for group in groups:
                if rank < len(group):
                    merged.append(group[rank])
        unique = self.deduplicate(merged)[:self.config.max_sources * 3]
        if not fetch_text:
            return unique
        return self.fetch_selected(unique[:self.config.max_sources])

    def fetch_selected(self, papers: list[ResearchPaper]) -> list[ResearchPaper]:
        """Fetches only candidates selected by the research relevance screen.

        @params {list[ResearchPaper]} papers: Screened candidate records.
        @returns {list[ResearchPaper]}: Records with actual accessible text or limitations.
        """
        unique = self.deduplicate(papers)[:self.config.max_sources]
        with ThreadPoolExecutor(max_workers=4) as pool:
            return self.deduplicate(list(pool.map(self.fetch_document, unique)))


class BaseballData:
    """Discovers and profiles public tabular data within one experiment."""

    TABLES = ('Batting', 'Pitching', 'Salaries', 'People', 'Teams', 'Fielding',
              'Appearances', 'Managers', 'AwardsPlayers', 'BattingPost', 'PitchingPost')

    def __init__(self, research: ResearchData, log: Log, security: Security) -> None:
        """Provides bounded network access and project-local dataset storage.

        @params {ResearchData} research: Shared public discovery service.
        @params {Log} log: Session activity logger.
        @params {Security} security: Path validation service.
        @returns {None}:
        """
        self.research = research
        self.log = log
        self.security = security



    def download_seasons(self, dataset: Dataset) -> tuple[bytes, list[dict[str, Any]]]:
        """Acquire and concatenate independently verified seasonal tables.

        @params {Dataset} dataset: Provider-specific acquisition candidate.
        @returns {tuple[bytes, list[dict[str, Any]]]}: Combined CSV and retrieval provenance.
        """
        frames = []
        attempts = []
        total_bytes = 0
        for index, url in enumerate(dataset.season_urls[:20]):
            if index and self.research.http.cancel and self.research.http.cancel.wait(1.0):
                raise RuntimeError('Experiment cancelled.')
            if index and not self.research.http.cancel:
                Event().wait(1.0)
            year = int(parse_qs(urlparse(url).query).get('year', parse_qs(urlparse(url).query).get('season', ['0']))[0])
            try:
                body, _, final_url = self.research.http.get(url, limit=5_000_000)
                total_bytes += len(body)
                if total_bytes > Constants.MAX_DOWNLOAD_BYTES:
                    raise ValueError('Season downloads exceed data limit.')
                frame = season_frame(body, dataset.table_format, year)
                frames.append(frame)
                attempts.append({'year': year, 'url': url, 'final_url': final_url, 'status': 'retrieved',
                                 'rows': len(frame), 'columns': list(frame.columns),
                                 'sha256': hashlib.sha256(body).hexdigest()})
                self.log.success('BaseballData', f'{dataset.name}: {year}, {len(frame)} rows.')
            except Exception as error:
                if self.research.http.cancel and self.research.http.cancel.is_set():
                    raise
                attempts.append({'year': year, 'url': url, 'status': 'failed',
                                 'reason': type(error).__name__ + ': ' + str(error)[:200]})
                self.log.warning('BaseballData', f'{dataset.name}: {year} failed ({type(error).__name__}).')
                if total_bytes > Constants.MAX_DOWNLOAD_BYTES or (isinstance(error, requests.HTTPError) and error.response is not None and error.response.status_code == 429):
                    break
        attempted_urls = {item['url'] for item in attempts}
        for url in dataset.season_urls:
            if url not in attempted_urls:
                attempts.append({'url': url, 'status': 'not_attempted', 'reason': 'Provider rate limit or acquisition bound.'})
        if not frames:
            return b'', attempts
        combined = pd.concat(frames, ignore_index=True, sort=False).to_csv(index=False).encode('utf-8')
        if len(combined) > Constants.MAX_DOWNLOAD_BYTES:
            raise ValueError('Combined seasonal CSV exceeds data limit.')
        return combined, attempts

    def candidates(self, query: str, scope: str = '') -> list[Dataset]:
        """Combines known baseball tables with cited public dataset links.

        @params {str} query: Approved objective and outstanding data requirements.
        @params {str} scope: Approved research scope used for seasonal acquisition.
        @returns {list[Dataset]}: Candidate datasets, not yet verified.
        """
        results = [Dataset(name=f'Lahman {name}', source=DatasetSource.LAHMAN,
                           url=f'https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/Lahman/{name}.csv',
                           description=f'Historical baseball {name} table; coverage to be inspected.')
                   for name in self.TABLES]
        results.append(Dataset(name='Chadwick player register', source=DatasetSource.CHADWICK,
                               url='https://raw.githubusercontent.com/chadwickbureau/register/master/data/people-0.csv',
                               description='One shard of a public player identifier register.'))
        try:
            for paper in self.research.search_web('Find public downloadable baseball CSV/JSON datasets, '
                                                  'appropriate to the objective and observation grain. Consider league, game, event, tracking, historical, '
                                                  'roster, financial or other relevant public sources as needed. Return cited direct download URLs. ' + query):
                host = urlparse(paper.url).hostname or ''
                category = DatasetSource.KAGGLE if host.endswith('kaggle.com') else DatasetSource.OTHER
                results.append(Dataset(name=paper.title, source=category, url=paper.url,
                                       description='Web-discovered candidate; access and license unverified.'))
        except Exception as error:
            self.log.warning('BaseballData', f'Dynamic discovery unavailable ({type(error).__name__}).')
        known = season_candidates(scope or query)
        return list({item.url: item for item in results + known}.values())

    def inspect(self, dataset: Dataset, experiment_id: str) -> Dataset:
        """Downloads a public table and profiles its actual schema and coverage.

        @params {Dataset} dataset: Candidate dataset discovered from a public source.
        @params {str} experiment_id: Current UUID, used for private staging.
        @returns {Dataset}: Verified profile or explicit download failure.
        """
        season_retrieval = []
        try:
            download_url = dataset.url
            archive_member = ''
            if dataset.source == DatasetSource.KAGGLE:
                match = re.match(r'/datasets/([A-Za-z0-9_-]+)/([A-Za-z0-9_-]+)', urlparse(dataset.url).path)
                if match:
                    download_url = 'https://www.kaggle.com/api/v1/datasets/download/' + '/'.join(match.groups())
            if dataset.season_urls:
                body, season_retrieval = self.download_seasons(dataset)
                if not body:
                    return dataset.model_copy(update={'access_notes': 'No seasonal tables retrieved; see individual attempts.',
                        'profile': {'season_retrieval': season_retrieval}})
                media = 'text/csv'
            else:
                body, media, _ = self.research.http.get(download_url)
            if body.startswith(b'PK'):
                # Read a bounded CSV member without ever extracting archive paths to disk.
                with ZipFile(BytesIO(body)) as archive:
                    members = [item for item in archive.infolist() if item.filename.lower().endswith('.csv')
                               and not item.is_dir() and 0 < item.file_size <= Constants.MAX_DOWNLOAD_BYTES]
                    if not members:
                        raise ValueError('No bounded CSV member in the public dataset archive.')
                    member = max(members, key=lambda item: item.file_size)
                    archive_member = member.filename
                    with archive.open(member) as stream:
                        body = stream.read(Constants.MAX_DOWNLOAD_BYTES + 1)
                    if len(body) > Constants.MAX_DOWNLOAD_BYTES:
                        raise ValueError('Archive member exceeds data limit.')
                media = 'text/csv'
            if 'html' in media or body.lstrip().startswith(b'<'):
                raise ValueError('Direct CSV or JSON table not available.')
            if 'json' in media or dataset.url.endswith('.json'):
                frame = pd.read_json(BytesIO(body))
                suffix = '.json'
            else:
                frame = pd.read_csv(BytesIO(body), low_memory=False)
                suffix = '.csv'
            if frame.empty or len(frame.columns) < 2:
                raise ValueError('No usable tabular data.')
            relative = Path('data') / (hashlib.sha256(dataset.url.encode()).hexdigest()[:16] + suffix)
            path = self.security.validate_experiment_path(experiment_id, relative)
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(body)
            year_columns = [column for column in frame.columns if 'year' in str(column).lower() or 'season' in str(column).lower()]
            coverage = {}
            for column in year_columns[:8]:
                values = pd.to_numeric(frame[column], errors='coerce').dropna()
                if not values.empty:
                    coverage[str(column)] = [float(values.min()), float(values.max())]
            profile = {'rows': len(frame), 'columns': [str(x) for x in frame.columns],
                       'types': {str(k): str(v) for k, v in frame.dtypes.items()},
                       'missing': {str(k): int(v) for k, v in frame.isna().sum().items()},
                       'duplicates': int(frame.duplicated().sum()), 'coverage': coverage,
                       'sample': frame.head(3).astype(str).to_dict(orient='records'),
                       'sha256': hashlib.sha256(body).hexdigest()}
            if season_retrieval:
                profile['season_retrieval'] = season_retrieval
                profile['player_season_duplicate_keys'] = int(frame.duplicated(['player_id', 'year']).sum())
                profile['observed_seasons'] = sorted(int(year) for year in frame['year'].unique())
            self.log.success('BaseballData', f'{dataset.name}: {len(frame)} rows, {len(frame.columns)} columns.')
            license_name, attribution = self.redistribution_license(dataset)
            return dataset.model_copy(update={'verified': True, 'features': profile['columns'],
                                              'profile': profile, 'local_path': str(relative),
                                              'download_url': download_url, 'archive_member': archive_member,
                                              'license': license_name, 'attribution_url': attribution,
                                              'redistributable': bool(license_name),
                                              'access_notes': ('Downloaded and inspected. ' +
                                                  ('Redistribution permission verified with attribution.' if license_name else
                                                   'Redistribution license not verified; raw file excluded from exports.')) +
                                                  (' Inspected archive member: ' + archive_member if archive_member else '') +
                                                  (f' {sum(item["status"] == "retrieved" for item in season_retrieval)} of {len(dataset.season_urls)} requested seasons retrieved; inspect coverage before use.' if season_retrieval else '')})
        except Exception as error:
            self.log.warning('BaseballData', f'{dataset.name}: inspection failed ({type(error).__name__}).')
            return dataset.model_copy(update={'access_notes': f'Download or inspection failed ({type(error).__name__}): {str(error)[:200]}',
                                              'profile': {'season_retrieval': season_retrieval} if season_retrieval else {}})

    def redistribution_license(self, dataset: Dataset) -> tuple[str, str]:
        """Checks explicit redistribution permission for known public sources.

        Unknown or ambiguous licensing remains non-exportable. The public
        Chadwick register carries an attribution license; verify its source
        notice at runtime before allowing export.

        @params {Dataset} dataset: Downloaded dataset candidate.
        @returns {tuple[str, str]}: Verified license name and attribution URL, or empty values.
        """
        if dataset.source == DatasetSource.CHADWICK:
            attribution = 'https://github.com/chadwickbureau/register'
            try:
                body, _, _ = self.research.http.get(
                    'https://raw.githubusercontent.com/chadwickbureau/register/master/README.md', 200_000)
                if 'Open Data Commons Attribution License' in body.decode('utf-8', errors='replace'):
                    return 'Open Data Commons Attribution License 1.0; attribute Chadwick Baseball Bureau.', attribution
            except Exception:
                pass
        return '', ''

    def join_profiles(self, datasets: list[Dataset], experiment_id: str) -> list[dict[str, Any]]:
        """Measures actual key overlap and cardinality for identically named identifier fields.

        These are candidate joins, not proof of semantic identity. Differently
        named or incompatible identifier systems require a verified crosswalk.

        @params {list[Dataset]} datasets: Verified datasets in the current experiment.
        @params {str} experiment_id: Authorized UUID containing cached datasets.
        @returns {list[dict[str, Any]]}: Observed overlap, duplicate and coverage measurements.
        """
        frames = {}
        key_names = {'playerid', 'yearid', 'teamid', 'gameid', 'season', 'player_id',
                     'team_id', 'game_id', 'key_mlbam', 'key_bbref', 'mlbam_id', 'batter', 'pitcher', 'year'}
        for dataset in datasets:
            if not dataset.verified:
                continue
            keys = [key for key in dataset.features if key.lower() in key_names]
            if not keys:
                continue
            try:
                path = self.security.validate_experiment_path(experiment_id, Path(dataset.local_path))
                frame = pd.read_csv(path, usecols=keys, dtype=str) if path.suffix == '.csv' else pd.read_json(path)[keys].astype(str)
                frame.columns = [column.lower() for column in frame.columns]
                frames[dataset.name] = frame
            except Exception as error:
                self.log.warning('BaseballData', f'Join-key profiling failed ({type(error).__name__}).')
        profiles = []
        for (left_name, left), (right_name, right) in combinations(frames.items(), 2):
            shared = sorted(set(left.columns) & set(right.columns))
            if not shared:
                continue
            candidates = [[key] for key in shared]
            if 'playerid' in shared and 'yearid' in shared:
                candidates.append(['playerid', 'yearid'])
            if 'player_id' in shared and 'year' in shared:
                candidates.append(['player_id', 'year'])
            for keys in candidates:
                left_rows = left[keys].dropna()
                right_rows = right[keys].dropna()
                left_set = set(left_rows.itertuples(index=False, name=None))
                right_set = set(right_rows.itertuples(index=False, name=None))
                overlap = len(left_set & right_set)
                profiles.append({'left': left_name, 'right': right_name, 'keys': keys,
                                 'distinct_overlap': overlap,
                                 'left_coverage': overlap / len(left_set) if left_set else 0,
                                 'right_coverage': overlap / len(right_set) if right_set else 0,
                                 'left_duplicate_keys': len(left_rows) - len(left_set),
                                 'right_duplicate_keys': len(right_rows) - len(right_set)})
        self.log.info('BaseballData', f'Computed {len(profiles)} candidate join-key overlap profiles.')
        return profiles
