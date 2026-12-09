import errno
import socket
import ssl
from datetime import datetime, timezone
from threading import Lock
from typing import Callable

from utils.enums import LogLevel, WorkflowPhase
from utils.models import LogEntry


class Log:
    """Collect factual workflow events, not model reasoning or secrets."""

    def __init__(self) -> None:
        """Initializes the component dependencies and state required by the
        application.

        @returns {None}:
        """
        self._entries: list[LogEntry] = []
        self._lock = Lock()
        self._phase: WorkflowPhase | None = None
        self.persist_entry: Callable[[LogEntry], None] | None = None

    def write(self, level: LogLevel, component: str, message: str) -> None:
        """Record a timestamped event.

        @params {LogLevel} level: Enumerated severity of the activity event.
        @params {str} component: Component name identifying the source of a log event.
        @params {str} message: Human-readable activity or error description.
        @returns {None}:
        """
        with self._lock:
            entry = LogEntry(timestamp=datetime.now(timezone.utc), level=level,
                             component=component, message=message, phase=self._phase)
            if self.persist_entry:
                self.persist_entry(entry)
            self._entries.append(entry)

    def set_phase(self, phase: WorkflowPhase) -> None:
        """Associate subsequent events with the active graph phase.

        @params {WorkflowPhase} phase: Active phase.
        @returns {None}:
        """
        with self._lock:
            self._phase = phase

    def info(self, component: str, message: str) -> None:
        """Record an informational event.

        @params {str} component: Component name identifying the source of a log event.
        @params {str} message: Human-readable activity or error description.
        @returns {None}:
        """
        self.write(LogLevel.INFO, component, message)

    def success(self, component: str, message: str) -> None:
        """Record completed work.

        @params {str} component: Component name identifying the source of a log event.
        @params {str} message: Human-readable activity or error description.
        @returns {None}:
        """
        self.write(LogLevel.SUCCESS, component, message)

    def warning(self, component: str, message: str) -> None:
        """Record a limitation.

        @params {str} component: Component name identifying the source of a log event.
        @params {str} message: Human-readable activity or error description.
        @returns {None}:
        """
        self.write(LogLevel.WARNING, component, message)

    def error(self, component: str, message: str) -> None:
        """Record a failure.

        @params {str} component: Component name identifying the source of a log event.
        @params {str} message: Human-readable activity or error description.
        @returns {None}:
        """
        self.write(LogLevel.ERROR, component, message)

    @staticmethod
    def describe_exception(error: BaseException) -> str:
        """Describe nested failures without exposing provider response bodies,
        credentials, request contents or arbitrary exception messages.

        @params {BaseException} error: Failure to diagnose, including chained causes.
        @returns {str}: Safe exception categories and numeric diagnostic codes.
        """
        details: list[str] = []
        visited: set[int] = set()
        current: BaseException | None = error
        while current is not None and id(current) not in visited:
            visited.add(id(current))
            description = type(current).__name__
            if isinstance(current, ssl.SSLCertVerificationError):
                description += f': SSL certificate verification failed (code={current.verify_code})'
            elif isinstance(current, ssl.SSLError):
                description += ': SSL/TLS connection failed'
            elif isinstance(current, socket.gaierror):
                description += f': DNS resolution failed (code={current.errno})'
            elif isinstance(current, PermissionError):
                description += ': Operation denied by operating system permissions'
            elif isinstance(current, TimeoutError):
                description += ': Operation timed out'
            elif isinstance(current, OSError) and current.errno is not None:
                description += f': errno={current.errno} ({errno.errorcode.get(current.errno, "UNKNOWN")})'
            status_code = getattr(current, 'status_code', None)
            if status_code is None:
                status_code = getattr(getattr(current, 'response', None), 'status_code', None)
            if isinstance(status_code, int):
                description += f' [HTTP {status_code}]'
            details.append(description)
            current = current.__cause__ or current.__context__
        return ' -> '.join(details)

    def exception(self, component: str, message: str, error: BaseException) -> None:
        """Record a failure with safe diagnostics for each nested exception.

        @params {str} component: Component responsible for the failed operation.
        @params {str} message: Safe description of the operation that failed.
        @params {BaseException} error: Exception raised by the operation.
        @returns {None}:
        """
        self.error(component, f'{message} | {self.describe_exception(error)}')

    def get_entries(self) -> list[LogEntry]:
        """Return a snapshot of the current activity log.

        @returns {list[LogEntry]}: The result of the documented operation.
        """
        with self._lock:
            return self._entries.copy()

    def clear(self) -> None:
        """Remove prior session events.

        @returns {None}:
        """
        with self._lock:
            self._entries.clear()
            self._phase = None

    def restore(self, entries: list[LogEntry]) -> None:
        """Restores previously recorded events.

        @params {list[LogEntry]} entries: Persisted events in chronological order.
        @returns {None}:
        """
        with self._lock:
            self._entries = list(entries)
            self._phase = entries[-1].phase if entries else None
