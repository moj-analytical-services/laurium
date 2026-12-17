"""Human labelling of text against a Laurium schema.

Coordinators create a :class:`LabellingProject` from a DataFrame and the same
schema used for LLM extraction. Labellers label their assigned records in a
code-free app (``laurium-label``), backed by :class:`LabellingSession`.
"""


class LabellingError(ValueError):
    """Raised for invalid labelling inputs or project state problems."""


from laurium.labelling.demo import (  # noqa: E402
    DemoData,
    create_demo_project,
    load_demo,
)
from laurium.labelling.project import LabellingProject  # noqa: E402
from laurium.labelling.session import LabellingSession  # noqa: E402

__all__ = [
    "DemoData",
    "LabellingError",
    "LabellingProject",
    "LabellingSession",
    "create_demo_project",
    "load_demo",
]
