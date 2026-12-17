"""Human labelling of free text against a Laurium Schema.

Create one Assignment per Labeller with :func:`create_assignments`, let each
Labeller work through theirs (via :func:`open_assignment` or the app started
by :func:`launch`), then combine the results with :func:`merge_assignments`.
"""

from laurium.labelling._fields import FieldSpec, LabelValidationError
from laurium.labelling.assignments import (
    Assignment,
    Record,
    Response,
    create_assignments,
    open_assignment,
)
from laurium.labelling.launch import launch
from laurium.labelling.results import Merged, merge_assignments

__all__ = [
    "Assignment",
    "FieldSpec",
    "LabelValidationError",
    "Merged",
    "Record",
    "Response",
    "create_assignments",
    "launch",
    "merge_assignments",
    "open_assignment",
]
