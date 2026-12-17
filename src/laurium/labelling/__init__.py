"""Human labelling of free text against a Laurium output schema.

Create a project from a DataFrame with :func:`create_project`, launch the
labelling interface with ``python -m laurium.labelling`` (needs the
``labelling`` extra), then collect results and inter-rater agreement with
:func:`open_project`.
"""

from laurium.labelling.errors import (
    AccessDeniedError,
    InvalidLabellerIdError,
    LabellingError,
    LabelSaveError,
    LabelValidationError,
    NotALabellerError,
    ProjectExistsError,
    ProjectValidationError,
    StorageError,
    UnsupportedFieldTypeError,
)
from laurium.labelling.fields import FieldSpec
from laurium.labelling.identity import open_labeller_session
from laurium.labelling.project import (
    LabellingProject,
    create_project,
    open_project,
)
from laurium.labelling.session import Item, LabellerSession

__all__ = [
    "AccessDeniedError",
    "FieldSpec",
    "InvalidLabellerIdError",
    "Item",
    "LabelSaveError",
    "LabelValidationError",
    "LabellerSession",
    "LabellingError",
    "LabellingProject",
    "NotALabellerError",
    "ProjectExistsError",
    "ProjectValidationError",
    "StorageError",
    "UnsupportedFieldTypeError",
    "create_project",
    "open_labeller_session",
    "open_project",
]
