import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import math

    import altair as alt
    import marimo as mo
    import pandas as pd

    from laurium.components.similarity import (
        DATA_TYPES,
        NOMINAL,
        ORDINAL,
        OTHER,
        TREE,
        nominal_similarity,
        ordinal_similarity,
        pairwise_similarity,
        parse_tree_text,
        tree_similarity,
    )
    from laurium.components.uncertainty import kernel_language_entropy

    return (
        DATA_TYPES,
        NOMINAL,
        ORDINAL,
        OTHER,
        TREE,
        alt,
        kernel_language_entropy,
        math,
        mo,
        nominal_similarity,
        ordinal_similarity,
        pairwise_similarity,
        parse_tree_text,
        pd,
        tree_similarity,
    )


@app.cell
def _(mo):
    mo.md(
        r"""
    # Telling Laurium how similar your classes are

    When an LLM is asked the same question several times it can give different
    answers. How much its answers vary is a measure of **uncertainty**. But
    "different" depends on what the classes mean:

    - On a 1 to 5 scale, answering 4 then 5 is a small disagreement; answering
      1 then 5 is a big one.
    - For topics such as *housing* and *benefits*, any two different answers
      are equally different.
    - For a relationship tree, *daughter* and *step-daughter* are closer to
      each other than to *son*.

    This notebook lets you **describe your classes** (nominal, ordinal, tree
    or other) and then shows how that changes the uncertainty, measured with
    **kernel language entropy**: 0 means every answer was the same, and larger
    numbers mean more varied answers, counting close answers as less varied.

    **All the data here is made up.** Each document has 10 invented model
    answers (as if you had asked the model 10 times at a high temperature).

    ### How to use it
    1. Pick an example field.
    2. Say what kind of classes it has (a sensible kind is pre-selected, but
       try the others to see what changes).
    3. Fill in what that kind needs. Pre-filled answers are provided, so you
       can also just scroll down.
    4. Read the similarity table and the uncertainty for each document.
    """
    )
    return


@app.cell
def _():
    # Made-up examples. Each document maps to how many of its 10 invented
    # model answers were each class.
    EXAMPLES = {
        "Urgency of a letter (1 to 5)": {
            "suggested_type": "ordinal",
            "classes": ["1", "2", "3", "4", "5"],
            "documents": {
                "Please update my address on our file.": {"1": 10},
                "My landlord has served notice and I must leave on Friday.": {
                    "4": 5,
                    "5": 5,
                },
                "Letter is partly unreadable, could be a minor query or a "
                "threat of eviction.": {"1": 5, "5": 5},
                "I have waited three months for a reply about my claim.": {
                    "2": 3,
                    "3": 4,
                    "4": 3,
                },
            },
            "ordinal_gaps": "",
            "tree": "",
            "differences": {},
        },
        "Topic of a letter": {
            "suggested_type": "nominal",
            "classes": ["housing", "benefits", "healthcare", "legal advice"],
            "documents": {
                "My boiler has been broken since October.": {"housing": 10},
                "I was told my payment stops but nobody explained why.": {
                    "benefits": 5,
                    "legal advice": 5,
                },
                "I cannot afford my rent or my prescription this month.": {
                    "housing": 4,
                    "benefits": 3,
                    "healthcare": 3,
                },
            },
            "ordinal_gaps": "",
            "tree": "",
            "differences": {},
        },
        "Relationship to the child": {
            "suggested_type": "tree",
            "classes": [
                "child",
                "daughter",
                "step-daughter",
                "son",
                "step-son",
            ],
            "documents": {
                "I look after my partner's girl at weekends.": {
                    "daughter": 5,
                    "step-daughter": 5,
                },
                "The youngster lives with me.": {
                    "child": 6,
                    "daughter": 2,
                    "son": 2,
                },
                "My kid is nine.": {"daughter": 5, "son": 5},
            },
            "ordinal_gaps": "",
            "tree": (
                "child\n"
                "    female\n"
                "        daughter\n"
                "        step-daughter\n"
                "    male\n"
                "        son\n"
                "        step-son"
            ),
            "differences": {},
        },
        "Sentence outcome": {
            "suggested_type": "other",
            "classes": ["discharge", "fine", "community order", "custody"],
            "documents": {
                "Guilty plea, first offence, minor damage.": {
                    "discharge": 5,
                    "fine": 5,
                },
                "Repeat offender, serious assault.": {
                    "community order": 5,
                    "custody": 5,
                },
                "Guilty plea, theft from a shop, some history.": {
                    "fine": 5,
                    "custody": 5,
                },
            },
            "ordinal_gaps": "",
            "tree": "",
            "differences": {
                ("discharge", "fine"): 1,
                ("discharge", "community order"): 2,
                ("discharge", "custody"): 10,
                ("fine", "community order"): 1,
                ("fine", "custody"): 9,
                ("community order", "custody"): 8,
            },
        },
    }
    return (EXAMPLES,)


@app.cell
def _(EXAMPLES, mo):
    field_picker = mo.ui.dropdown(
        options=list(EXAMPLES),
        value=next(iter(EXAMPLES)),
        label="**Step 1. Example field:**",
    )
    field_picker
    return (field_picker,)


@app.cell
def _(DATA_TYPES, EXAMPLES, field_picker, mo):
    example = EXAMPLES[field_picker.value]
    type_picker = mo.ui.dropdown(
        options=list(DATA_TYPES),
        value=example["suggested_type"],
        label="**Step 2. What kind of classes are these?**",
    )
    mo.vstack(
        [
            mo.md(
                f"The classes are: **{', '.join(example['classes'])}**.\n\n"
                "- **nominal**: no order, every pair equally different\n"
                "- **ordinal**: they have an order (like a 1 to 5 scale)\n"
                "- **tree**: they group into broader categories\n"
                "- **other**: you say how different each pair is"
            ),
            type_picker,
        ]
    )
    return example, type_picker


@app.cell
def _(NOMINAL, ORDINAL, OTHER, TREE, example, mo, type_picker):
    _classes = example["classes"]
    order_box = mo.ui.text_area(
        value="\n".join(_classes),
        rows=len(_classes),
        label="Classes from lowest to highest, one per line",
    )
    gaps_box = mo.ui.text(
        value=example["ordinal_gaps"],
        placeholder="e.g. 1, 1, 1, 4 (leave empty for equal steps)",
        label="Optional: size of each step between neighbours",
        full_width=True,
    )
    tree_box = mo.ui.text_area(
        value=example["tree"] or "\n".join(_classes),
        rows=max(len(_classes) + 2, 6),
        label=(
            "The tree, one name per line, narrower categories indented "
            "under broader ones. Every class must appear exactly once"
        ),
        full_width=True,
    )
    _pairs = [
        (a, b) for i, a in enumerate(_classes) for b in _classes[i + 1 :]
    ]
    difference_boxes = mo.ui.dictionary(
        {
            f"{a} vs {b}": mo.ui.number(
                value=example["differences"].get((a, b), 1), start=0, step=1
            )
            for a, b in _pairs
        }
    )

    _kind = type_picker.value
    if _kind == NOMINAL:
        _form = mo.md("Nothing more to ask: every pair is equally different.")
    elif _kind == ORDINAL:
        _form = mo.vstack([order_box, gaps_box])
    elif _kind == TREE:
        _form = tree_box
    elif _kind == OTHER:
        _form = mo.vstack(
            [
                mo.md(
                    "How different is each pair? 0 is identical; larger is "
                    "more different. **Any scale works**: `1, 2, 10` and "
                    "`10, 20, 100` give the same result."
                ),
                difference_boxes,
            ]
        )
    mo.vstack([mo.md("**Step 3. Describe the structure**"), _form])
    return difference_boxes, gaps_box, order_box, tree_box


@app.cell
def _(
    NOMINAL,
    ORDINAL,
    OTHER,
    difference_boxes,
    example,
    gaps_box,
    mo,
    nominal_similarity,
    order_box,
    ordinal_similarity,
    pairwise_similarity,
    parse_tree_text,
    tree_box,
    tree_similarity,
    type_picker,
):
    _classes = example["classes"]
    _kind = type_picker.value
    table = None
    _problem = None
    try:
        if _kind == NOMINAL:
            table = nominal_similarity(_classes)
        elif _kind == ORDINAL:
            _order = [
                line.strip()
                for line in order_box.value.splitlines()
                if line.strip()
            ]
            if sorted(_order) != sorted(_classes):
                raise ValueError(
                    "Use each class exactly once: " + ", ".join(_classes)
                )
            _gaps = [
                float(part)
                for part in gaps_box.value.split(",")
                if part.strip()
            ]
            if _gaps and len(_gaps) != len(_order) - 1:
                raise ValueError(
                    f"Give {len(_order) - 1} step sizes, or none for equal "
                    "steps."
                )
            table = ordinal_similarity(_order, _gaps or None)
        elif _kind == OTHER:
            _differences = {}
            for _label, _value in difference_boxes.value.items():
                _first, _second = _label.split(" vs ")
                _differences[(_first, _second)] = float(_value)
            table = pairwise_similarity(_classes, _differences)
        else:
            table = tree_similarity(_classes, parse_tree_text(tree_box.value))
    except ValueError as error:
        _problem = mo.callout(
            mo.md(f"**That can't be used yet:** {error}"), kind="danger"
        )
    mo.stop(table is None, _problem)
    return (table,)


@app.cell
def _(alt, mo, pd, table):
    _rows = [
        {"first": a, "second": b, "similarity": table.similarity(a, b)}
        for a in table.classes
        for b in table.classes
    ]
    _frame = pd.DataFrame(_rows)
    _order = list(table.classes)
    _base = alt.Chart(_frame).encode(
        x=alt.X("first:N", sort=_order, title=None),
        y=alt.Y("second:N", sort=_order, title=None),
    )
    _heat = _base.mark_rect().encode(
        color=alt.Color(
            "similarity:Q",
            scale=alt.Scale(domain=[0, 1], scheme="blues"),
            legend=alt.Legend(title="similarity"),
        )
    )
    _text = _base.mark_text().encode(
        text=alt.Text("similarity:Q", format=".2f"),
        color=alt.condition(
            alt.datum.similarity > 0.6, alt.value("white"), alt.value("black")
        ),
    )
    _note = ""
    if table.shrinkage > 0.005:
        _note = (
            f"\n\nThe values you gave could not all be true similarities, so "
            f"they were pulled {table.shrinkage:.0%} of the way towards "
            "'every pair equally different' to make a valid table. "
            "(A large number means your table is mostly nominal.)"
        )
    mo.vstack(
        [
            mo.md(
                "## The similarity table Laurium built\n\n"
                "1 = the same, 0 = completely different. You did not have to "
                f"pick a scale; Laurium rescaled it.{_note}"
            ),
            (_heat + _text).properties(width=320, height=320),
        ]
    )
    return


@app.cell
def _(
    alt,
    example,
    kernel_language_entropy,
    math,
    mo,
    nominal_similarity,
    pd,
    table,
):
    _everything_different = nominal_similarity(example["classes"])
    _rows = []
    for _i, (_text, _counts) in enumerate(example["documents"].items()):
        _answers = [name for name, n in _counts.items() for _ in range(n)]
        _label = chr(ord("A") + _i)
        _with = kernel_language_entropy(_answers, table)
        _without = kernel_language_entropy(_answers, _everything_different)
        _rows.append(
            {
                "document": _label,
                "text": _text,
                "answers (of 10)": ", ".join(
                    f"{name} x{n}" for name, n in _counts.items()
                ),
                "uncertainty (your table)": round(_with, 3),
                "uncertainty (all classes equally different)": round(
                    _without, 3
                ),
                "effective number of different answers": round(
                    math.exp(_with), 2
                ),
            }
        )
    results = pd.DataFrame(_rows)

    _long = results.melt(
        id_vars="document",
        value_vars=[
            "uncertainty (your table)",
            "uncertainty (all classes equally different)",
        ],
        var_name="measure",
        value_name="uncertainty",
    )
    _chart = (
        alt.Chart(_long)
        .mark_bar()
        .encode(
            x=alt.X(
                "document:N", title="document", axis=alt.Axis(labelAngle=0)
            ),
            y=alt.Y("uncertainty:Q", title="uncertainty (nats)"),
            xOffset="measure:N",
            color=alt.Color("measure:N", legend=alt.Legend(orient="bottom")),
        )
        .properties(width=420, height=260)
    )
    mo.vstack(
        [
            mo.md(
                "## Uncertainty for each document\n\n"
                "The same invented answers, scored two ways: with the "
                "structure you described, and as if every pair of classes "
                "were equally different (ordinary entropy). Where answers "
                "split between *similar* classes, your table gives a "
                "**lower** uncertainty; where they split between *far apart* "
                "classes it stays high. For a nominal field the two columns "
                "are identical.\n\n"
                "The effective number of different answers is the "
                "uncertainty turned into a count: 1 means all answers agree."
            ),
            mo.ui.table(results, selection=None, page_size=10),
            _chart,
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
    ## Things to try

    - **Urgency**: change the kind from *ordinal* to *nominal*. Documents B
      (4 vs 5) and C (1 vs 5) get the same uncertainty as nominal, but B is
      much lower than C as ordinal.
    - **Urgency**: stay on *ordinal* and enter step sizes `1, 1, 1, 6`, saying
      that 4 to 5 is a much bigger jump than the others. B's uncertainty rises.
    - **Relationship**: in the tree, move `step-daughter` under `male` and
      watch document A change.
    - **Sentence outcome**: multiply every number by 100. Nothing changes,
      because Laurium rescales.
    - **Sentence outcome**: give every pair 1 except *community order vs
      custody*, which you set to 10. Those values cannot all be true
      similarities, so Laurium adjusts them and says how much above the
      heatmap.

    ## What is not decided yet

    - This gives **one uncertainty number per field**. Whether to also give
      one per document across several fields is for the user researcher to
      decide.
    - Here the answers are invented. In a real run they would come from
      calling the model several times per document and collecting each
      field's answers.
    """
    )
    return


if __name__ == "__main__":
    app.run()
