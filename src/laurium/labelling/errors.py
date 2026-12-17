"""Exceptions raised by the labelling package.

Messages deliberately never include item text, context values or label
values so that they are safe to show and log.
"""


class LabellingError(Exception):
    """Base class for labelling errors."""


class ProjectValidationError(LabellingError, ValueError):
    """Raised when inputs for a labelling project are invalid."""


class ProjectExistsError(LabellingError):
    """Raised when creating a project where one already exists."""


class UnsupportedFieldTypeError(ProjectValidationError):
    """Raised when a schema field has a type the labeller cannot answer."""


class InvalidLabellerIdError(ProjectValidationError):
    """Raised when a labeller ID is not safe to use as a storage area."""


class LabelValidationError(LabellingError, ValueError):
    """Raised when submitted label values do not match the schema.

    Parameters
    ----------
    errors : dict[str, str]
        Mapping of field name to a description of the problem.
    """

    def __init__(self, errors: dict[str, str]):
        self.errors = dict(errors)
        details = "; ".join(f"{k}: {v}" for k, v in self.errors.items())
        super().__init__(f"Invalid label - {details}")


class StorageError(LabellingError):
    """Raised when reading or writing project storage fails."""


class StorageAccessDeniedError(StorageError):
    """Raised when the caller's credentials cannot access a storage key."""


class StorageNotFoundError(StorageError):
    """Raised when a storage key does not exist."""


class AccessDeniedError(LabellingError):
    """Raised when a labeller cannot be given access to a project."""


class NotALabellerError(AccessDeniedError):
    """Raised when a labeller ID has no area in the project."""


class LabelSaveError(LabellingError):
    """Raised when a label could not be persisted."""
