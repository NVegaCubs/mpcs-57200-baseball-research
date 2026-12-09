from typing import Final


class Constants:
    """Central defaults and stable filenames."""
    APP_NAME: Final[str] = 'Baseball Research'
    DEFAULT_MODEL: Final[str] = 'gpt-4.1-mini'
    EMBEDDING_MODEL: Final[str] = 'text-embedding-3-small'
    TEMPERATURE: Final[float] = 0.3
    TOP_K: Final[int] = 5
    CHUNK_SIZE: Final[int] = 1500
    CHUNK_OVERLAP: Final[int] = 200
    MAX_RESEARCH_ATTEMPTS: Final[int] = 3
    MAX_REPAIR_ATTEMPTS: Final[int] = 3
    EXECUTION_TIMEOUT: Final[int] = 600
    OPENAI_API_KEY_ENV: Final[str] = 'OPENAI_API_KEY'
    OPENAI_ORG_ENV: Final[str] = 'OPENAI_ORG_ID'
    EXPERIMENT_DIRECTORY: Final[str] = 'experiments'
    PYTHON_FILENAME: Final[str] = 'experiment.py'
    MARKDOWN_FILENAME: Final[str] = 'experiment.md'
    SESSION_KEY: Final[str] = 'baseball_research_orchestrator'
    MAX_OPENAI_REQUESTS: Final[int] = 100
    MAX_RESEARCH_SOURCES: Final[int] = 20
    MAX_WORKFLOW_TRANSITIONS: Final[int] = 120
    MAX_METHODOLOGY_REVISIONS: Final[int] = 3
    METADATA_FILENAME: Final[str] = 'metadata.json'
    FILES_DIRECTORY: Final[str] = 'files'
    PRIMARY_COLOR: Final[str] = '#0E3386'
    ERROR_COLOR: Final[str] = '#CC3433'
    MAX_DOWNLOAD_BYTES: Final[int] = 50_000_000
    MAX_DOCUMENT_CHARS: Final[int] = 180_000
    HTTP_TIMEOUT: Final[int] = 25
    MAX_DATA_ATTEMPTS: Final[int] = 3
    MAX_EMBEDDING_BATCH: Final[int] = 128
