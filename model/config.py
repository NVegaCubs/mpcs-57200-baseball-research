import os
from dataclasses import dataclass, field
from functools import cached_property
from threading import Event, Lock
from typing import Callable, Any

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from openai import OpenAI

from utils.constants import Constants
from utils.exceptions import ConfigurationError


@dataclass
class Config:
    """Shared configuration and per-experiment OpenAI request budget."""

    model_name: str = Constants.DEFAULT_MODEL
    embedding_model: str = Constants.EMBEDDING_MODEL
    temperature: float = Constants.TEMPERATURE
    max_requests: int = Constants.MAX_OPENAI_REQUESTS
    max_sources: int = Constants.MAX_RESEARCH_SOURCES
    top_k: int = Constants.TOP_K
    execution_timeout: int = Constants.EXECUTION_TIMEOUT
    web_search_enabled: bool = True
    api_key: str | None = field(default=None, repr=False)
    organization: str | None = field(default=None, repr=False)
    requests_used: int = field(default=0, init=False)
    reserved_for_later: int = field(default=0, init=False)
    persist_budget: Callable[[int], None] | None = field(default=None, init=False, repr=False)
    load_design_step: Callable[[str], Any] | None = field(default=None, init=False, repr=False)
    save_design_step: Callable[[str, Any], None] | None = field(default=None, init=False, repr=False)
    _models: dict[int, ChatOpenAI] = field(default_factory=dict, init=False, repr=False)
    _lock: Lock = field(default_factory=Lock, init=False, repr=False)
    cancel: Event = field(default_factory=Event, init=False, repr=False)

    def __post_init__(self) -> None:
        """Reads the API key and organization ID from environment variables.

        @returns {None}:
        """
        self.api_key = self.api_key or os.getenv(Constants.OPENAI_API_KEY_ENV)
        self.organization = self.organization or os.getenv(Constants.OPENAI_ORG_ENV)

    @property
    def has_key(self) -> bool:
        """Indicates whether an explicit API key was supplied.

        @returns {bool}: True when configured, not necessarily valid.
        """
        return bool(self.api_key)

    def _require_key(self) -> str:
        """Checks credentials before constructing an API client.

        @returns {str}: Configured API key.
        """
        if not self.api_key:
            raise ConfigurationError('Set OPENAI_API_KEY before starting research.')
        return self.api_key

    def reserve_request(self) -> None:
        """Reserves one client request from the shared budget, before sending it.

        @returns {None}: Raises ConfigurationError when the budget is exhausted.
        """
        with self._lock:
            if self.cancel.is_set():
                raise ConfigurationError('Experiment cancelled.')
            if self.requests_used >= min(self.max_requests, Constants.MAX_OPENAI_REQUESTS) - self.reserved_for_later:
                raise ConfigurationError(f'OpenAI request budget reached for this stage; {self.reserved_for_later} requests reserved for later stages.')
            if self.persist_budget:
                self.persist_budget(self.requests_used + 1)
            self.requests_used += 1

    def reset_budget(self) -> None:
        """Resets request counting when a distinct experiment is started.

        @returns {None}:
        """
        with self._lock:
            self.requests_used = 0
            self.cancel.clear()

    @cached_property
    def model(self) -> ChatOpenAI:
        """Constructs the shared LangChain model with automatic retries disabled.

        @returns {ChatOpenAI}: Configured language model.
        """
        return ChatOpenAI(model=self.model_name, temperature=self.temperature,
                          api_key=self._require_key(), organization=self.organization,
                          max_retries=0, timeout=90)

    def model_for_timeout(self, timeout: int) -> ChatOpenAI:
        """Use one retry owner and a bounded operation-specific read timeout."""
        if timeout == 90:
            return self.model
        if timeout not in self._models:
            self._models[timeout] = ChatOpenAI(model=self.model_name, temperature=self.temperature,
                                               api_key=self._require_key(), organization=self.organization,
                                               max_retries=0, timeout=timeout)
        return self._models[timeout]

    @cached_property
    def embeddings(self) -> OpenAIEmbeddings:
        """Constructs the shared embedding client.

        @returns {OpenAIEmbeddings}: Configured embedding model.
        """
        return OpenAIEmbeddings(model=self.embedding_model,
                                api_key=self._require_key(), organization=self.organization,
                                max_retries=0, chunk_size=Constants.MAX_EMBEDDING_BATCH,
                                check_embedding_ctx_length=False, request_timeout=120)

    @cached_property
    def client(self) -> OpenAI:
        """Provides the OpenAI Responses client for optional web discovery.

        @returns {OpenAI}: Configured API client.
        """
        return OpenAI(api_key=self._require_key(), organization=self.organization,
                      max_retries=0, timeout=90)
