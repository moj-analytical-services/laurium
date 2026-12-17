"""Label text by hand against a Laurium schema.

Needs the ``labelling`` extra: ``uv add "laurium[labelling]"``.
"""

from laurium.labelling.agreement import agreement
from laurium.labelling.allocation import Allocation, allocate_rows
from laurium.labelling.export import long_table, wide_table
from laurium.labelling.schema import LabelField, load_fields
from laurium.labelling.storage import open_storage
from laurium.labelling.store import (
    Job,
    LabelRecord,
    create_job,
    latest_labels,
    load_job,
    read_labels,
    save_label,
)

__all__ = [
    "Allocation",
    "Job",
    "LabelField",
    "LabelRecord",
    "agreement",
    "allocate_rows",
    "create_job",
    "latest_labels",
    "load_fields",
    "load_job",
    "long_table",
    "open_storage",
    "read_labels",
    "save_label",
    "wide_table",
]
