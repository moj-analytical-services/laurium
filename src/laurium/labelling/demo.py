"""Demo data for trying out the labelling app.

Create a demo project with simulated labels and print how to open it::

    python -m laurium.labelling.demo --root ./labelling-demo

The customer feedback is entirely synthetic: it is generated from templates,
and any names or products in it are made up.
"""

import argparse
import random
from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Literal, NamedTuple, get_args

import pandas as pd

from laurium.labelling.project import LabellingProject

SCHEMA = {
    "sentiment": Literal["positive", "negative", "neutral"],
    "urgency": Literal[1, 2, 3, 4, 5],
    "department": Literal["IT", "Support", "Product", "Sales", "Other"],
    "action_required": Literal["yes", "no"],
}
DESCRIPTIONS = {
    "sentiment": "Customer's emotional tone",
    "urgency": "How quickly this needs attention (1=low, 5=urgent)",
    "department": "Which department should handle this",
    "action_required": "Whether immediate action is needed",
}
INSTRUCTIONS = """\
Read each piece of customer feedback and fill in every field.

- **Sentiment**: the customer's overall tone.
- **Urgency**: 1 = no rush, 5 = needs attention today.
- **Department**: the team best placed to handle it.
- **Action required**: whether someone needs to do something now.

Skip feedback you can't judge (e.g. not in English) and say why.
"""
LABELLERS = ("alice", "bob", "carol")
CHANNELS = ("email", "phone", "web form", "app review")
TRUE_PREFIX = "true_"

# How often each simulated labeller strays from the true label, per field
_ERROR_RATES = (0.05, 0.15, 0.1)
# Share of their items each simulated labeller has done; the last one is
# part-way through so there is still something to label in the app
_COMPLETION = (1.0, 1.0, 0.6)
_SKIP_RATE = 0.03
_SKIP_COMMENTS = (
    "Not in English",
    "Not sure what this is about",
    "Feedback is about a different company",
)


class _Scenario(NamedTuple):
    department: str
    sentiment: str
    urgency: int
    action_required: str
    templates: tuple[str, ...]


_SCENARIOS = (
    _Scenario(
        "IT",
        "negative",
        5,
        "yes",
        (
            "The {product} login page has been down for {hours} hours and "
            "I can't get into my account.",
            "{product} crashed and I lost all of my work from this morning!",
            "Every time I upload a file to {product} I get a server error.",
        ),
    ),
    _Scenario(
        "IT",
        "negative",
        3,
        "yes",
        (
            "{product} has been really slow since the last update.",
            "I keep getting logged out of {product} every few minutes.",
            "The password reset email for {product} never arrives.",
        ),
    ),
    _Scenario(
        "IT",
        "neutral",
        2,
        "no",
        (
            "Is there any planned maintenance on {product} this weekend?",
            "Which browsers does {product} officially support?",
        ),
    ),
    _Scenario(
        "Support",
        "negative",
        4,
        "yes",
        (
            "I've been waiting {days} days for a reply to my support ticket.",
            "I was on hold for {minutes} minutes and then got cut off.",
            "Nobody has answered my question about {product} after "
            "{days} days.",
        ),
    ),
    _Scenario(
        "Support",
        "positive",
        1,
        "no",
        (
            "{agent} on the support team sorted my problem out in minutes. "
            "Thank you!",
            "Really helpful support call with {agent} today.",
            "Quick and friendly answer from support, much appreciated.",
        ),
    ),
    _Scenario(
        "Product",
        "positive",
        1,
        "no",
        (
            "Love the new {feature} in {product}.",
            "The {feature} makes my job so much easier, great work.",
            "{product} keeps getting better, the {feature} is brilliant.",
        ),
    ),
    _Scenario(
        "Product",
        "neutral",
        2,
        "no",
        (
            "It would be great if {product} had a {feature}.",
            "Can we get a {feature} in {product} soon?",
            "Any plans to add a {feature}? I'd use it every day.",
        ),
    ),
    _Scenario(
        "Product",
        "negative",
        2,
        "no",
        (
            "I don't like the new layout of {product}, it's harder to find "
            "things.",
            "The {feature} was more useful before the redesign.",
        ),
    ),
    _Scenario(
        "Sales",
        "negative",
        4,
        "yes",
        (
            "I was charged twice this month, £{amount} each time. Please "
            "refund me.",
            "My invoice says £{amount} but I was quoted much less.",
            "I cancelled {product} but you've still taken £{amount}.",
        ),
    ),
    _Scenario(
        "Sales",
        "neutral",
        2,
        "yes",
        (
            "Can you send me a quote for {seats} more {product} licences?",
            "What discounts are available for a team of {seats}?",
        ),
    ),
    _Scenario(
        "Other",
        "neutral",
        1,
        "no",
        (
            "Where can I find your privacy policy?",
            "Do you have an office in {city}?",
            "Just wanted to say I filled in your survey.",
        ),
    ),
    _Scenario(
        "Other",
        "positive",
        1,
        "no",
        (
            "Great to meet your team at the {city} event last week.",
            "Thanks for the newsletter, always an interesting read.",
        ),
    ),
)

_OPENERS = ("", "", "", "Hi. ", "Hello. ", "Hi team. ", "Morning! ")
_CLOSERS = ("", "", "", " Thanks.", " Cheers", " Regards, a customer.")
_PRODUCTS = ("Ledgerly", "TaskNest", "Brightdesk", "the portal", "the app")
_FEATURES = (
    "dark mode",
    "bulk export",
    "calendar view",
    "offline mode",
    "shortcut menu",
)
_AGENTS = ("Priya", "Tom", "Ade", "Morgan", "Sam")
_CITIES = ("Leeds", "Cardiff", "Glasgow", "Bristol", "Belfast")


def _fill(template: str, rng: random.Random) -> str:
    return template.format(
        product=rng.choice(_PRODUCTS),
        feature=rng.choice(_FEATURES),
        agent=rng.choice(_AGENTS),
        city=rng.choice(_CITIES),
        hours=rng.randint(2, 12),
        days=rng.randint(3, 14),
        minutes=rng.randint(20, 90),
        amount=rng.choice((19.99, 49, 120, 240)),
        seats=rng.randint(5, 50),
    )


def _vary(text: str, rng: random.Random) -> str:
    text = rng.choice(_OPENERS) + text[0].upper() + text[1:]
    text += rng.choice(_CLOSERS)
    if text[0].isupper() and rng.random() < 0.1:
        text = text[0].lower() + text[1:]
    if rng.random() < 0.1:
        text = text.rstrip(".!") + "!!"
    return text


def make_feedback_data(n: int = 200, seed: int = 0) -> pd.DataFrame:
    """Generate synthetic customer feedback with known labels.

    Parameters
    ----------
    n : int, optional
        Number of pieces of feedback.
    seed : int, optional
        Random seed; the same seed always gives the same data.

    Returns
    -------
    pd.DataFrame
        Columns ``feedback_id``, ``text``, ``channel``, ``submitted`` and the
        true label for each field in `SCHEMA`, prefixed with ``true_``.
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    rng = random.Random(seed)
    start = date(2025, 1, 1)
    rows = []
    for i in range(n):
        scenario = rng.choice(_SCENARIOS)
        rows.append(
            {
                "feedback_id": f"FB-{i + 1:04d}",
                "text": _vary(_fill(rng.choice(scenario.templates), rng), rng),
                "channel": rng.choice(CHANNELS),
                "submitted": (
                    start + timedelta(days=rng.randrange(365))
                ).isoformat(),
                **{
                    TRUE_PREFIX + field: getattr(scenario, field)
                    for field in SCHEMA
                },
            }
        )
    return pd.DataFrame(rows)


def _options(field: str) -> tuple[Any, ...]:
    return get_args(SCHEMA[field])


def _simulated_value(
    field: str, truth: Any, error_rate: float, rng: random.Random
) -> Any:
    """Return the true value, or (sometimes) a plausible mistake."""
    if rng.random() >= error_rate:
        return truth
    if field == "urgency":
        # People disagree about degree rather than picking at random
        return min(5, max(1, truth + rng.choice((-1, 1))))
    return rng.choice([o for o in _options(field) if o != truth])


def simulate_labels(
    project: LabellingProject,
    data: pd.DataFrame,
    seed: int = 0,
    error_rates: Sequence[float] | None = None,
    completion: Sequence[float] | None = None,
) -> None:
    """Save labels as if made by the project's labellers.

    Each labeller copies the true labels in ``data`` but sometimes makes a
    mistake, so the labels don't always agree. A few items are skipped.

    Parameters
    ----------
    project : LabellingProject
        Demo project created from ``data``.
    data : pd.DataFrame
        Output of `make_feedback_data`.
    seed : int, optional
        Random seed.
    error_rates : Sequence[float], optional
        Chance of a mistake in each field, per labeller (in project order).
        By default 5%, 15%, 10% and so on.
    completion : Sequence[float], optional
        Share of their items each labeller has done. By default everyone has
        finished except the third labeller, who is 60% of the way through.
    """
    rng = random.Random(seed)
    truth = data.set_index("feedback_id")
    for i, labeller in enumerate(project.labellers):
        error_rate = (
            error_rates[i]
            if error_rates is not None
            else _ERROR_RATES[i % len(_ERROR_RATES)]
        )
        done = (
            completion[i]
            if completion is not None
            else _COMPLETION[i % len(_COMPLETION)]
        )
        items = project.items_for(labeller)
        for item_id in items["item_id"][: round(len(items) * done)]:
            if rng.random() < _SKIP_RATE:
                project.save_label(
                    labeller,
                    item_id,
                    skipped=True,
                    comment=rng.choice(_SKIP_COMMENTS),
                )
                continue
            values = {
                field: _simulated_value(
                    field,
                    _to_python(truth.loc[item_id, TRUE_PREFIX + field]),
                    error_rate,
                    rng,
                )
                for field in SCHEMA
            }
            project.save_label(labeller, item_id, values)


def _to_python(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else value


def create_demo_project(
    root: str | Path,
    n: int = 200,
    labellers: Sequence[str] = LABELLERS,
    overlap_fraction: float = 0.2,
    simulate: bool = True,
    seed: int = 0,
) -> LabellingProject:
    """Create a labelling project of synthetic customer feedback.

    Only the feedback text, its channel and date are shared with labellers;
    the true labels stay out of the project.

    Parameters
    ----------
    root : str or pathlib.Path
        Where to create the project: a local directory or ``s3://`` URI. It
        must not already contain a project.
    n : int, optional
        Number of pieces of feedback.
    labellers : Sequence[str], optional
        Labeller names.
    overlap_fraction : float, optional
        Share of items labelled by everyone.
    simulate : bool, optional
        If True (default), fill in labels with `simulate_labels`.
    seed : int, optional
        Random seed for the data, assignment and simulated labels.

    Returns
    -------
    LabellingProject
        The new project.
    """
    data = make_feedback_data(n, seed)
    project = LabellingProject.create(
        root=root,
        data=data,
        text_column="text",
        schema=SCHEMA,
        labellers=labellers,
        descriptions=DESCRIPTIONS,
        overlap_fraction=overlap_fraction,
        seed=seed,
        id_column="feedback_id",
        display_columns=["channel", "submitted"],
        instructions=INSTRUCTIONS,
    )
    if simulate:
        simulate_labels(project, data, seed)
    return project


def main(argv: Sequence[str] | None = None) -> int:
    """Create a demo project and print how to use it.

    Parameters
    ----------
    argv : Sequence[str], optional
        Command-line arguments; by default those given to the script.

    Returns
    -------
    int
        Exit code.
    """
    parser = argparse.ArgumentParser(
        prog="python -m laurium.labelling.demo",
        description="Create a labelling project of synthetic customer "
        "feedback, with simulated labels.",
    )
    parser.add_argument(
        "--root",
        default="labelling-demo",
        help="Directory or s3:// URI for the project (default: %(default)s)",
    )
    parser.add_argument(
        "--n", type=int, default=200, help="Number of items (%(default)s)"
    )
    parser.add_argument(
        "--labellers",
        nargs="+",
        default=list(LABELLERS),
        help="Labeller names (default: %(default)s)",
    )
    parser.add_argument(
        "--overlap",
        type=float,
        default=0.2,
        help="Share of items labelled by everyone (default: %(default)s)",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument(
        "--no-simulate",
        action="store_true",
        help="Don't fill in any labels",
    )
    args = parser.parse_args(argv)

    try:
        project = create_demo_project(
            args.root,
            n=args.n,
            labellers=args.labellers,
            overlap_fraction=args.overlap,
            simulate=not args.no_simulate,
            seed=args.seed,
        )
    except (FileExistsError, ValueError) as e:
        print(f"Error: {e}")
        return 1

    with pd.option_context("display.width", 120, "display.max_columns", 20):
        print(f"Created a demo labelling project at {project.root}\n")
        print("Progress:")
        print(project.progress().to_string(index=False))
        if not args.no_simulate:
            print("\nAgreement on items labelled by everyone:")
            print(project.agreement_report().round(2).to_string(index=False))
    print("\nOpen the app as one of the labellers, e.g.:")
    print(
        f"  laurium-label --project {project.root} "
        f"--labeller {project.labellers[-1]}"
    )
    print("\nThen look at the results in Python:")
    print(
        "  from laurium.labelling import LabellingProject\n"
        f"  project = LabellingProject.load({project.root!r})\n"
        "  project.export()"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
