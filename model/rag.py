import math
from typing import Any, Callable

from model.config import Config
from utils.log import Log
from utils.constants import Constants
from utils.models import ResearchChunk, RetrievalResult


class RAG:
    """Retain explicit cosine similarity and ranked retrieval."""

    def __init__(self, config: Config, log: Log) -> None:
        """Initializes the component dependencies and state required by the
        application.

        @params {Config} config: Shared runtime settings and lazily constructed OpenAI
            clients.
        @params {Log} log: Session-local activity logger used by the workflow and
            services.
        @returns {None}:
        """
        self._config = config
        self._log = log
        self._vector_db: list[tuple[ResearchChunk, list[float]]] = []
        self._query_cache: dict[str, list[float]] = {}
        self.persist_index: Callable[[list[Any]], None] | None = None

    @staticmethod
    def cosine_similarity(a: list[float], b: list[float]) -> float:
        """Calculate cosine similarity, guarding zero-length vectors.

        @params {list[float]} a: First embedding vector.
        @params {list[float]} b: Second embedding vector.
        @returns {float}: The result of the documented operation.
        """
        if len(a) != len(b):
            raise ValueError('Embedding dimensions differ.')
        dot_product = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x ** 2 for x in a))
        norm_b = math.sqrt(sum(x ** 2 for x in b))
        return dot_product / (norm_a * norm_b) if norm_a and norm_b else 0.0

    def chunk_text(self, source: ResearchChunk, size: int = Constants.CHUNK_SIZE,
                   overlap: int = Constants.CHUNK_OVERLAP) -> list[ResearchChunk]:
        """Split text into overlapping character windows with provenance.

        @params {ResearchChunk} source: Source category or research passage with
            provenance.
        @params {int} size: Maximum number of characters in each chunk.
        @params {int} overlap: Number of overlapping characters between successive
            chunks.
        @returns {list[ResearchChunk]}: Overlapping passages retaining the source
            metadata.
        """
        if size <= 0 or not 0 <= overlap < size:
            raise ValueError('Require positive size and 0 <= overlap < size.')
        chunks = []
        for start in range(0, len(source.text), size - overlap):
            chunks.append(source.model_copy(update={'text': source.text[start:start + size]}))
            if start + size >= len(source.text):
                break
        return chunks

    def add_chunk_to_database(self, chunk: ResearchChunk) -> None:
        """Embed one chunk using the configured OpenAI client.

        @params {ResearchChunk} chunk: Research passage and associated source metadata.
        @returns {None}:
        """
        self._config.reserve_request()
        embedding = self._config.embeddings.embed_query(chunk.text)
        self._vector_db.append((chunk, embedding))
        self._save_index()
        self._log.info('RAG', f'Indexed source {chunk.source_id}.')

    def retrieve(self, query: str, top_n: int = Constants.TOP_K) -> list[RetrievalResult]:
        """Rank passages by cosine similarity using explicit cosine similarity.

        @params {str} query: Search or semantic retrieval query associated with the
            experiment.
        @params {int} top_n: Maximum number of ranked passages to return.
        @returns {list[RetrievalResult]}: Ranked research passages with their similarity
            scores.
        """
        if top_n < 1 or not self._vector_db:
            return []
        if query not in self._query_cache:
            self._config.reserve_request()
            self._query_cache[query] = self._config.embeddings.embed_query(query)
        query_embedding = self._query_cache[query]
        results = [RetrievalResult(chunk=chunk, similarity=self.cosine_similarity(
            query_embedding, embedding)) for chunk, embedding in self._vector_db]
        results.sort(key=lambda result: result.similarity, reverse=True)
        # Preserve cosine ranking within a source while giving other relevant sources a chance.
        diverse = []
        seen = set()
        for result in results:
            if result.similarity > 0 and result.chunk.source_id not in seen:
                diverse.append(result)
                seen.add(result.chunk.source_id)
                if len(diverse) == top_n:
                    break
        diverse.extend(result for result in results if result not in diverse)
        selected = diverse[:top_n]
        self._log.info('RAG', f'Retrieved {len(selected)} passages across {len({r.chunk.source_id for r in selected})} sources.')
        for result in selected:
            self._log.info('RAG', f'{result.chunk.source_id}: cosine similarity {result.similarity:.4f}')
        return selected

    def clear(self) -> None:
        """Clear the research-specific corpus.

        @returns {None}:
        """
        self._vector_db.clear()
        self._query_cache.clear()
        self._save_index()

    def add_chunks(self, chunks: list[ResearchChunk]) -> None:
        """Embeds bounded batches of passages to limit API requests.

        @params {list[ResearchChunk]} chunks: Provenance-bearing passages.
        @returns {None}:
        """
        for start in range(0, len(chunks), Constants.MAX_EMBEDDING_BATCH):
            batch = chunks[start:start + Constants.MAX_EMBEDDING_BATCH]
            self._config.reserve_request()
            vectors = self._config.embeddings.embed_documents([item.text for item in batch])
            self._vector_db.extend(zip(batch, vectors))
            self._save_index()
            self._log.info('RAG', f'Indexed {len(batch)} passages; total {len(self._vector_db)}.')

    def _save_index(self) -> None:
        """Persists embeddings without making additional API requests.

        @returns {None}:
        """
        if self.persist_index:
            self.persist_index([[chunk.model_dump(mode='json'), vector]
                                for chunk, vector in self._vector_db])

    def restore(self, entries: list[Any]) -> None:
        """Restores the experiment's existing research index.

        @params {list[Any]} entries: Serialized passages and vectors.
        @returns {None}:
        """
        self._query_cache.clear()
        self._vector_db = [(ResearchChunk.model_validate(chunk),
                            [float(value) for value in vector])
                           for chunk, vector in entries]
