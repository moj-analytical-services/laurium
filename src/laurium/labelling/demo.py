"""Invented customer feedback for demonstrating human labelling.

Load the demo Records with :func:`load_demo_records` and label them with
:data:`DEMO_SCHEMA`, :data:`DEMO_DESCRIPTIONS` and :data:`DEMO_GUIDELINES`.
All the feedback is made up: it mentions no real people or organisations.

:func:`simulate_responses` fills in Responses for Labellers in a demo
project, so results and agreement can be shown without labelling by hand.

Run ``python -m laurium.labelling.demo`` to set up a demo project for alice,
bob and carol, simulate bob's and carol's Responses, and open the app as
alice. Pass ``--location`` to choose where the project is saved; running it
again with the same location reopens the project as it was left.
"""

import argparse
import tempfile
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Any, Callable, Literal, get_args

import numpy as np
import pandas as pd
from pydantic import Field

from laurium.labelling import _storage
from laurium.labelling._fields import parse_schema
from laurium.labelling.assignments import (
    PROJECT_FILE,
    Assignment,
    _round_half_up,
    create_assignments,
    open_assignment,
)
from laurium.labelling.launch import launch

DEMO_SCHEMA: dict[str, Any] = {
    "sentiment": Literal["positive", "negative", "neutral"],
    "urgency": Annotated[int, Field(ge=1, le=5)],
    "department": Literal["IT", "Billing", "Product", "Support"],
    "action_required": bool,
    "topics": list[
        Literal["login", "billing", "performance", "feature request", "other"]
    ],
}

DEMO_DESCRIPTIONS = {
    "sentiment": "The customer's overall feeling about the product",
    "urgency": "How soon this needs a response, from 1 (no rush) to 5 (now)",
    "department": "The team best placed to deal with it",
    "action_required": "Whether someone needs to reply or do something",
    "topics": "Every topic the feedback mentions",
}

DEMO_GUIDELINES = """\
Label each piece of customer feedback as the customer meant it.

- **Sarcasm counts as negative**, even when the words sound positive.
- If feedback mixes praise and complaint, label the **overall** sentiment.
- Use **urgency 5** only for outages or problems stopping people working.
- Pick **every** topic that applies, not just the main one.
- **Skip** anything you can't read, and say why.
"""

_SKIP_REASON = "Text is garbled"


@dataclass(frozen=True)
class _DemoRecord:
    """One demo Record and the values its author intended.

    ``intended`` is ``None`` for a Record that should be Skipped.
    ``ambiguous`` names Fields where Labellers could reasonably disagree.
    """

    feedback_id: str
    text: str
    channel: str
    intended: dict[str, Any] | None
    ambiguous: tuple[str, ...] = field(default=())


def _values(
    sentiment: str,
    urgency: int,
    department: str,
    action_required: bool,
    topics: list[str],
) -> dict[str, Any]:
    return {
        "sentiment": sentiment,
        "urgency": urgency,
        "department": department,
        "action_required": action_required,
        "topics": topics,
    }


_RECORDS = [
    _DemoRecord(
        "FB-001",
        "The login page keeps saying my password is wrong, even after I "
        "reset it twice. I can't get into my account at all.",
        "email",
        _values("negative", 4, "IT", True, ["login"]),
    ),
    _DemoRecord(
        "FB-002",
        "Really appreciate the new dark mode. It's much easier on the eyes "
        "in the evening.",
        "app review",
        _values("positive", 1, "Product", False, ["other"]),
    ),
    _DemoRecord(
        "FB-003",
        "I've been charged twice for my March subscription. Please refund "
        "the duplicate payment.",
        "email",
        _values("negative", 4, "Billing", True, ["billing"]),
    ),
    _DemoRecord(
        "FB-004",
        "Could you add an option to export my reports as PDF?",
        "web chat",
        _values("neutral", 2, "Product", True, ["feature request"]),
    ),
    _DemoRecord(
        "FB-005",
        "The dashboard takes almost a minute to load every morning. It's "
        "slowing the whole team down.",
        "phone",
        _values("negative", 3, "IT", True, ["performance"]),
    ),
    _DemoRecord(
        "FB-006",
        "Five stars. Setup took two minutes and everything just worked.",
        "app review",
        _values("positive", 1, "Product", False, ["other"]),
    ),
    _DemoRecord(
        "FB-007",
        "Our invoice shows our old address. Can this be corrected before "
        "our finance team closes the month?",
        "email",
        _values("neutral", 3, "Billing", True, ["billing"]),
    ),
    _DemoRecord(
        "FB-008",
        "Thanks for sorting out my account so quickly yesterday. The "
        "support agent was brilliant.",
        "web chat",
        _values("positive", 1, "Support", False, ["other"]),
    ),
    _DemoRecord(
        "FB-009",
        "Nobody in our office can log in and everything that does load is "
        "painfully slow. We can't serve our customers.",
        "phone",
        _values("negative", 5, "IT", True, ["login", "performance"]),
    ),
    _DemoRecord(
        "FB-010",
        "When will the mobile app work offline?",
        "email",
        _values("neutral", 2, "Product", True, ["feature request"]),
    ),
    _DemoRecord(
        "FB-011",
        "Search is so much faster than it was last month. Great work.",
        "app review",
        _values("positive", 1, "Product", False, ["performance"]),
    ),
    _DemoRecord(
        "FB-012",
        "I was promised a call back about my refund within 48 hours. It's "
        "been a week.",
        "email",
        _values("negative", 4, "Support", True, ["billing"]),
    ),
    _DemoRecord(
        "FB-013",
        "How do I change the email address on my account?",
        "web chat",
        _values("neutral", 2, "Support", True, ["other"]),
    ),
    _DemoRecord(
        "FB-014",
        "The new reporting feature is useful, but the export button is "
        "really hard to find.",
        "phone",
        _values("neutral", 2, "Product", False, ["feature request"]),
        ambiguous=("sentiment", "action_required"),
    ),
    _DemoRecord(
        "FB-015",
        "Great, another update that logs me out every five minutes. Love it.",
        "app review",
        _values("negative", 3, "IT", True, ["login"]),
        ambiguous=("sentiment",),
    ),
    _DemoRecord(
        "FB-016",
        "The payments page is a bit slow sometimes. Not a big deal, just "
        "thought you should know.",
        "email",
        _values("neutral", 2, "IT", False, ["billing", "performance"]),
        ambiguous=("urgency", "action_required"),
    ),
    _DemoRecord(
        "FB-017",
        "I love the product, but I'm cancelling because the price has gone "
        "up again.",
        "email",
        _values("negative", 3, "Billing", True, ["billing"]),
        ambiguous=("sentiment", "department"),
    ),
    _DemoRecord(
        "FB-018",
        "I couldn't log in for two days, and when I finally did I found "
        "I'd been billed for a plan I cancelled.",
        "web chat",
        _values("negative", 4, "Billing", True, ["login", "billing"]),
        ambiguous=("department",),
    ),
    _DemoRecord(
        "FB-019",
        "Keyboard shortcuts would be nice. Otherwise all good.",
        "app review",
        _values("positive", 1, "Product", False, ["feature request"]),
    ),
    _DemoRecord(
        "FB-020",
        "acc0unt ### ref 99Z@@ ?? pls hlp xx dfgk // ~~ 0x00",
        "email",
        None,
    ),
]


def load_demo_records() -> pd.DataFrame:
    """Return 20 invented pieces of customer feedback to label.

    Most are clear-cut. A few are deliberately ambiguous (such as sarcasm or
    mixed feelings), a few mention several topics, and one is garbled so
    that it should be Skipped.

    Returns
    -------
    pandas.DataFrame
        Columns ``feedback_id`` (unique), ``text`` and ``channel``.
    """
    return pd.DataFrame(
        {
            "feedback_id": [r.feedback_id for r in _RECORDS],
            "text": [r.text for r in _RECORDS],
            "channel": [r.channel for r in _RECORDS],
        }
    )


def simulate_responses(
    location: str | Path,
    labellers: list[str] | None = None,
    *,
    completion: float = 1.0,
    seed: int | None = None,
) -> None:
    """Fill in Simulated Responses for Labellers in a demo project.

    Each simulated Labeller labels their Records with the values the demo
    author intended, changed now and then as a person might: rarely on clear
    Records, often on ambiguous ones. They label the Overlap Subset first,
    so agreement can be measured early, then the rest in Assignment order.
    The garbled Record is always Skipped. Existing Responses are never
    replaced, so running this again does nothing more.

    Parameters
    ----------
    location : str or pathlib.Path
        The project location passed to
        :func:`~laurium.labelling.create_assignments`. The project must use
        :func:`load_demo_records` and some or all of :data:`DEMO_SCHEMA`.
    labellers : list of str, optional
        The Labellers to simulate. Defaults to every Labeller.
    completion : float, default 1.0
        The share of each Assignment that should have a Response
        afterwards, counting Responses that already exist.
    seed : int, optional
        Seed for reproducible Simulated Responses.

    Raises
    ------
    ValueError
        If ``completion`` is not between 0 and 1, a Labeller is unknown, or
        the project uses Fields or Records that are not from the demo data.
    """
    if not 0 <= completion <= 1:
        raise ValueError("completion must be between 0 and 1.")
    project = _storage.read_json(_storage.join(location, PROJECT_FILE))
    everyone = project["labellers"]
    assignments = [
        open_assignment(location, name)
        for name in (everyone if labellers is None else labellers)
    ]
    _check_demo_project(project, assignments)
    by_text = {r.text: r for r in _RECORDS}
    streams = np.random.SeedSequence(seed).spawn(len(everyone))
    overlap_ids = set(project["overlap_ids"])
    for assignment in assignments:
        rng = np.random.default_rng(
            streams[everyone.index(assignment.labeller)]
        )
        fields = [f.name for f in assignment.fields]
        # Shared Records first, so partly done Labellers still give
        # agreement data.
        records = sorted(
            assignment.records, key=lambda r: r.id not in overlap_ids
        )
        target = _round_half_up(Decimal(str(completion)) * len(records))
        done = sum(assignment.response(r.id) is not None for r in records)
        for record in records:
            if done >= target:
                break
            if assignment.response(record.id) is not None:
                continue
            demo = by_text[record.text]
            if demo.intended is None:
                assignment.skip(record.id, reason=_SKIP_REASON)
            else:
                values = _with_noise(demo, rng)
                assignment.submit(record.id, {f: values[f] for f in fields})
            done += 1


def _check_demo_project(
    project: dict[str, Any], assignments: list[Assignment]
) -> None:
    """Raise unless every Field and Record comes from the demo data."""
    demo_fields = {
        f.name: _ignoring_description(f.to_json())
        for f in parse_schema(DEMO_SCHEMA, DEMO_DESCRIPTIONS)
    }
    unknown = [
        f["name"]
        for f in project["fields"]
        if demo_fields.get(f["name"]) != _ignoring_description(f)
    ]
    if unknown:
        raise ValueError(
            f"Fields not in the demo Schema: {', '.join(unknown)}. "
            "Simulated Responses only work with demo Fields, with the same "
            "types as in DEMO_SCHEMA."
        )
    texts = {r.text for r in _RECORDS}
    for assignment in assignments:
        others = [r.id for r in assignment.records if r.text not in texts]
        if others:
            raise ValueError(
                f"Records in {assignment.labeller}'s Assignment are not demo "
                f"Records: {', '.join(map(str, others))}. Simulated "
                "Responses only work with demo Records."
            )


def _ignoring_description(field_json: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in field_json.items() if k != "description"}


def _with_noise(demo: _DemoRecord, rng: np.random.Generator) -> dict:
    """Return the intended values, each sometimes changed as a person might."""
    assert demo.intended is not None
    values = {}
    for name, value in demo.intended.items():
        rate = _AMBIGUOUS_NOISE if name in demo.ambiguous else _CLEAR_NOISE
        changed = rng.random() < rate
        values[name] = _NUDGES[name](value, rng) if changed else value
    return values


def _other_option(options: tuple[str, ...]) -> Callable:
    def nudge(value: str, rng: np.random.Generator) -> str:
        return str(rng.choice([o for o in options if o != value]))

    return nudge


def _nudge_urgency(value: int, rng: np.random.Generator) -> int:
    if value == 1:
        return 2
    if value == 5:
        return 4
    return value + int(rng.choice([-1, 1]))


def _nudge_topics(value: list[str], rng: np.random.Generator) -> list[str]:
    unused = [t for t in _TOPICS if t not in value]
    if len(value) > 1 and (not unused or rng.random() < 0.5):
        dropped = value[rng.integers(len(value))]
        return [t for t in value if t != dropped]
    return value + [str(rng.choice(unused))]


_CLEAR_NOISE = 0.05
_AMBIGUOUS_NOISE = 0.4
_TOPICS = get_args(get_args(DEMO_SCHEMA["topics"])[0])
_NUDGES: dict[str, Callable] = {
    "sentiment": _other_option(get_args(DEMO_SCHEMA["sentiment"])),
    "urgency": _nudge_urgency,
    "department": _other_option(get_args(DEMO_SCHEMA["department"])),
    "action_required": lambda value, rng: not value,
    "topics": _nudge_topics,
}


_MERGE_SNIPPET = """\
To see the results so far, in Python:

    from laurium.labelling import merge_assignments

    merged = merge_assignments({location!r})
    merged.progress
    merged.agreement()

agreement() compares Records that every Labeller has done, so label some
of alice's Records first.
"""


def main(argv: list[str] | None = None) -> None:
    """Set up a part-labelled demo project and open it as alice."""
    parser = argparse.ArgumentParser(
        prog="python -m laurium.labelling.demo",
        description="Try the labelling app on invented customer feedback.",
    )
    parser.add_argument(
        "--location",
        help="Where to save the project. Defaults to a new temporary folder.",
    )
    parser.add_argument("--port", type=int, help="Port for the app.")
    args = parser.parse_args(argv)
    location = args.location or tempfile.mkdtemp(prefix="laurium-demo-")

    if _storage.exists(_storage.join(location, PROJECT_FILE)):
        print(f"Reopening the demo project at {location}")
    else:
        create_assignments(
            load_demo_records(),
            DEMO_SCHEMA,
            DEMO_DESCRIPTIONS,
            labellers=["alice", "bob", "carol"],
            location=location,
            text_column="text",
            id_column="feedback_id",
            context_columns=["channel"],
            guidelines=DEMO_GUIDELINES,
            overlap=0.25,
            seed=0,
        )
        simulate_responses(location, ["bob"], seed=0)
        simulate_responses(location, ["carol"], completion=0.6, seed=0)
        print(
            f"Created a demo project at {location}\n"
            "bob has labelled all his Records and carol most of hers."
        )
    print(_MERGE_SNIPPET.format(location=str(location)), flush=True)
    launch(location, "alice", port=args.port)


if __name__ == "__main__":
    main()
