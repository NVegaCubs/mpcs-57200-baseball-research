class ApplicationError(Exception):
    """Base application error."""


class ConfigurationError(ApplicationError):
    """Invalid configuration."""


class SecurityError(ApplicationError):
    """Operation violates the application filesystem access policy."""


class StructuredResponseError(ApplicationError):
    """A model response did not satisfy its schema after bounded retries."""
