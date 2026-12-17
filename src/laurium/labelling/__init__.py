"""Tools for human labelling of free text against a Laurium schema.

Create a project with `LabellingProject.create`, then each labeller runs the
web app (requires ``laurium[labelling]``)::

    laurium-label --project <root> --labeller <name>
"""

from laurium.labelling.assignment import assign_items
from laurium.labelling.project import LabellingProject
from laurium.labelling.schema import FieldSpec, parse_schema

__all__ = ["FieldSpec", "LabellingProject", "assign_items", "parse_schema"]
